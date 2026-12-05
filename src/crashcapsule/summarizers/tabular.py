"""Zero-import tabular summarizers for pandas and polars DataFrames/Series."""

from __future__ import annotations

import contextlib
from typing import Any

from crashcapsule.summarizers import SummarizeContext, has_mro_match

_PANDAS_DF = frozenset({"DataFrame"})
_PANDAS_SERIES = frozenset({"Series"})
_POLARS_DF = frozenset({"DataFrame"})
_POLARS_SERIES = frozenset({"Series"})


def _redact_sample_rows(
    rows: list[dict[str, Any]],
    ctx: SummarizeContext,
) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for row in rows:
        clean_row: dict[str, Any] = {}
        for col, val in row.items():
            col_str = str(col)
            if ctx.config.redact_secrets and ctx.redactor.is_secret_key(col_str):
                clean_row[col_str] = ctx.redactor.redact_key_value(col_str)
            elif isinstance(val, str):
                short, _ = ctx.truncate_str(val, max_len=60)
                clean_row[col_str] = short
            else:
                clean_row[col_str] = val
        sanitized.append(clean_row)
    return sanitized


def _summarize_pandas_df(obj: Any, ctx: SummarizeContext) -> tuple[str, dict[str, Any], bool]:
    rows, cols = (int(obj.shape[0]), int(obj.shape[1]))
    max_cols = min(ctx.config.max_items, 10)
    col_names = [str(c) for c in list(obj.columns)[:max_cols]]
    dtypes_map = {str(c): str(obj.dtypes[c]) for c in list(obj.columns)[:max_cols]}

    nulls: dict[str, int] = {}
    try:
        null_series = obj.isna().sum()
        for col_name in list(obj.columns)[:max_cols]:
            cnt = int(null_series[col_name])
            if cnt > 0:
                nulls[str(col_name)] = cnt
    except Exception:
        pass

    sample_rows: list[dict[str, Any]] = []
    if rows > 0:
        try:
            head_df = obj.iloc[:3, :max_cols]
            raw_rows = head_df.to_dict(orient="records")
            sample_rows = _redact_sample_rows(raw_rows, ctx)
        except Exception:
            pass

    details: dict[str, Any] = {
        "shape": [rows, cols],
        "dtypes": dtypes_map,
    }
    if nulls:
        details["null_counts"] = nulls
    if sample_rows:
        details["head"] = sample_rows

    col_desc = ", ".join(f"{c}:{dtypes_map[c]}" for c in col_names)
    if cols > max_cols:
        col_desc += f", ...+{cols - max_cols} cols"
    null_part = f", nulls={nulls}" if nulls else ""
    summary = f"pandas.DataFrame(shape=({rows}, {cols}), cols=[{col_desc}]{null_part})"
    return summary, details, rows > 3 or cols > max_cols


def _summarize_pandas_series(obj: Any, ctx: SummarizeContext) -> tuple[str, dict[str, Any], bool]:
    length = len(obj)
    dtype = str(getattr(obj, "dtype", "unknown"))
    name = getattr(obj, "name", None)
    null_count = 0
    with contextlib.suppress(Exception):
        null_count = int(obj.isna().sum())

    details: dict[str, Any] = {
        "length": length,
        "dtype": dtype,
        "null_count": null_count,
    }
    if name is not None:
        details["name"] = str(name)
    if name is not None and ctx.config.redact_secrets and ctx.redactor.is_secret_key(str(name)):
        summary = f"pandas.Series(name={name!r}, len={length}, dtype={dtype}, values=[REDACTED])"
        ctx.redactor.report.record("secret_key")
        return summary, details, True

    null_part = f", nulls={null_count}" if null_count > 0 else ""
    name_part = f"name={name!r}, " if name is not None else ""
    return f"pandas.Series({name_part}len={length}, dtype={dtype}{null_part})", details, length > 5


def _summarize_polars_df(obj: Any, ctx: SummarizeContext) -> tuple[str, dict[str, Any], bool]:
    rows, cols = (int(obj.height), int(obj.width))
    max_cols = min(ctx.config.max_items, 10)
    schema = getattr(obj, "schema", {})
    schema_items = list(schema.items())[:max_cols]
    dtypes_map = {str(k): str(v) for k, v in schema_items}

    nulls: dict[str, int] = {}
    try:
        for col_name, _ in schema_items:
            cnt = int(obj[col_name].null_count())
            if cnt > 0:
                nulls[str(col_name)] = cnt
    except Exception:
        pass

    sample_rows: list[dict[str, Any]] = []
    if rows > 0:
        try:
            head_cols = [k for k, _ in schema_items]
            raw_rows = obj.select(head_cols).head(3).to_dicts()
            sample_rows = _redact_sample_rows(raw_rows, ctx)
        except Exception:
            pass

    details: dict[str, Any] = {"shape": [rows, cols], "dtypes": dtypes_map}
    if nulls:
        details["null_counts"] = nulls
    if sample_rows:
        details["head"] = sample_rows

    col_desc = ", ".join(f"{k}:{v}" for k, v in dtypes_map.items())
    if cols > max_cols:
        col_desc += f", ...+{cols - max_cols} cols"
    null_part = f", nulls={nulls}" if nulls else ""
    summary = f"polars.DataFrame(shape=({rows}, {cols}), cols=[{col_desc}]{null_part})"
    return summary, details, rows > 3 or cols > max_cols


def _summarize_polars_series(obj: Any, ctx: SummarizeContext) -> tuple[str, dict[str, Any], bool]:
    length = len(obj)
    dtype = str(getattr(obj, "dtype", "unknown"))
    name = getattr(obj, "name", "")
    null_count = 0
    with contextlib.suppress(Exception):
        null_count = int(obj.null_count())

    details: dict[str, Any] = {
        "name": str(name),
        "length": length,
        "dtype": dtype,
        "null_count": null_count,
    }
    if name and ctx.config.redact_secrets and ctx.redactor.is_secret_key(str(name)):
        ctx.redactor.report.record("secret_key")
        return (
            f"polars.Series(name={name!r}, len={length}, dtype={dtype}, values=[REDACTED])",
            details,
            True,
        )

    null_part = f", nulls={null_count}" if null_count > 0 else ""
    return (
        f"polars.Series(name={name!r}, len={length}, dtype={dtype}{null_part})",
        details,
        length > 5,
    )


def try_summarize_tabular(
    obj: Any,
    ctx: SummarizeContext,
) -> tuple[str, dict[str, Any], bool] | None:
    """Summarize pandas/polars DataFrame or Series without importing those libraries."""
    if has_mro_match(obj, "pandas", _PANDAS_DF):
        return _summarize_pandas_df(obj, ctx)
    if has_mro_match(obj, "pandas", _PANDAS_SERIES):
        return _summarize_pandas_series(obj, ctx)
    if has_mro_match(obj, "polars", _POLARS_DF):
        return _summarize_polars_df(obj, ctx)
    if has_mro_match(obj, "polars", _POLARS_SERIES):
        return _summarize_polars_series(obj, ctx)
    return None
