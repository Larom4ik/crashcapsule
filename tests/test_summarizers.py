"""Tests for built-in, custom, hostile, numeric, tabular, and web/data summarizers."""

from __future__ import annotations

import dataclasses
import datetime
import enum
import pathlib
import re
from typing import Any, NamedTuple

import crashcapsule
from crashcapsule.config import CapsuleConfig
from crashcapsule.redaction import SecretRedactor
from crashcapsule.summarizers import SummarizeContext, summarize_variable


class _Color(enum.Enum):
    RED = "red"


class _Point(NamedTuple):
    x: int
    y: int
    api_key: str


@dataclasses.dataclass
class _Order:
    order_id: int
    total: float
    secret_note: str


class _HostileObject:
    """Adversarial object whose dunders all blow up."""

    def __repr__(self) -> str:
        raise RuntimeError("boom in repr")

    def __len__(self) -> int:
        raise RuntimeError("boom in len")


class _SlottedHostile:
    __slots__ = ()

    def __repr__(self) -> str:
        raise ValueError("slotted repr failure")


def _make_ctx() -> SummarizeContext:
    cfg = CapsuleConfig(max_items=4, max_depth=3, max_string_length=60)
    return SummarizeContext(config=cfg, redactor=SecretRedactor(cfg))


def test_builtin_scalars_collections_cycles_and_generators() -> None:
    ctx = _make_ctx()

    # Scalars & special floats
    assert summarize_variable("x", float("nan"), ctx).summary == "float('nan')"
    assert summarize_variable("x", float("inf"), ctx).summary == "float('inf')"
    assert "hex=" in summarize_variable("raw", b"\xde\xad\xbe\xef" * 8, ctx).summary
    assert "_Color.RED" in summarize_variable("c", _Color.RED, ctx).summary
    assert "2026-12-05" in summarize_variable("d", datetime.date(2026, 12, 5), ctx).summary
    assert "re.Pattern" in summarize_variable("p", re.compile(r"\d+"), ctx).summary
    assert "Path" in summarize_variable("fp", pathlib.Path("a/b.py"), ctx).summary

    # Truncated long list & cyclic list
    big = list(range(20))
    big_var = summarize_variable("big", big, ctx)
    assert big_var.truncated is True
    assert "+16 more" in big_var.summary

    cyclic: list[Any] = [1]
    cyclic.append(cyclic)
    cyc_var = summarize_variable("cyc", cyclic, ctx)
    assert "<circular list>" in cyc_var.summary

    # Generator MUST NOT be consumed!
    consumed = False

    def _gen() -> Any:
        nonlocal consumed
        consumed = True
        yield 1

    g = _gen()
    g_var = summarize_variable("g", g, ctx)
    assert "not consumed" in g_var.summary
    assert consumed is False


def test_dataclass_namedtuple_and_secret_field_redaction() -> None:
    ctx = _make_ctx()

    order = _Order(order_id=7, total=99.5, secret_note="top-secret-value")
    order_var = summarize_variable("order", order, ctx)
    assert "order_id=7" in order_var.summary
    assert "top-secret-value" not in order_var.summary
    assert "[REDACTED:key=secret_note]" in order_var.summary

    pt = _Point(1, 2, "my-key")
    pt_var = summarize_variable("pt", pt, ctx)
    assert "my-key" not in pt_var.summary
    assert "[REDACTED:key=api_key]" in pt_var.summary


def test_hostile_objects_never_crash_summarizer() -> None:
    ctx = _make_ctx()

    h1 = _HostileObject()
    h1_var = summarize_variable("h1", h1, ctx)
    assert "Uninspectable" in h1_var.summary or "_HostileObject" in h1_var.summary

    h2 = _SlottedHostile()
    h2_var = summarize_variable("h2", h2, ctx)
    assert "Uninspectable" in h2_var.summary
    assert "ValueError" in h2_var.summary


def test_duck_typed_torch_tensor_and_pandas_and_http_without_imports() -> None:
    """Verify MRO-based zero-import summarizers using faithful lightweight stand-ins."""
    ctx = _make_ctx()

    # Fake torch.Tensor class with __module__ = 'torch'
    class _Scalar:
        def __init__(self, v: float) -> None:
            self._v = v

        def item(self) -> float:
            return self._v

    class _FakeBoolTensor:
        def __init__(self, vals: list[bool]) -> None:
            self._vals = vals

        def sum(self) -> _Scalar:
            return _Scalar(sum(1 for v in self._vals if v))

        def any(self) -> _Scalar:
            return _Scalar(1 if any(self._vals) else 0)

    class _FakeTorchTensor:
        __module__ = "torch"

        def __init__(self) -> None:
            self.shape = (2, 3)
            self.dtype = "torch.float32"
            self.device = "cuda:0"
            self.requires_grad = True
            self.is_meta = False
            self.is_sparse = False
            self._data = [1.0, 2.0, float("nan"), 4.0, 5.0, 6.0]

        def numel(self) -> int:
            return len(self._data)

        def detach(self) -> _FakeTorchTensor:
            return self

        def is_floating_point(self) -> bool:
            return True

        def is_complex(self) -> bool:
            return False

        def isnan(self) -> _FakeBoolTensor:
            return _FakeBoolTensor([v != v for v in self._data])

        def isinf(self) -> _FakeBoolTensor:
            return _FakeBoolTensor([False for _ in self._data])

        def isfinite(self) -> _FakeBoolTensor:
            return _FakeBoolTensor([v == v for v in self._data])

        def __getitem__(self, mask: Any) -> _FakeTorchTensor:
            t = _FakeTorchTensor()
            t._data = [v for v in self._data if v == v]
            return t

        def float(self) -> _FakeTorchTensor:
            return self

        def min(self) -> _Scalar:
            return _Scalar(min(self._data))

        def max(self) -> _Scalar:
            return _Scalar(max(self._data))

        def mean(self) -> _Scalar:
            return _Scalar(sum(self._data) / len(self._data))

    _FakeTorchTensor.__name__ = "Tensor"
    t_var = summarize_variable("logits", _FakeTorchTensor(), ctx)
    assert "torch.Tensor(" in t_var.summary
    assert "shape=(2, 3)" in t_var.summary
    assert "nan=1" in t_var.summary
    assert "device=cuda:0" in t_var.summary

    # Fake httpx.Response with secret Authorization header and query secret
    class _FakeResponse:
        __module__ = "httpx._models"

        def __init__(self) -> None:
            self.status_code = 502
            self.url = "https://api.example.com/v1/chat?api_key=super_secret_123&model=fast"
            self.headers = {
                "Content-Type": "application/json",
                "Authorization": "Bearer secret_abc_99999",
            }
            self._content = b'{"error": "upstream timeout"}'
            self.text = '{"error": "upstream timeout"}'

    _FakeResponse.__name__ = "Response"
    r_var = summarize_variable("resp", _FakeResponse(), ctx)
    assert "status=502" in r_var.summary
    assert "super_secret_123" not in r_var.summary
    assert "secret_abc_99999" not in str(r_var.details)
    assert "[REDACTED" in r_var.details["headers"]["Authorization"]

    # Fake httpx.Request
    class _FakeRequest:
        __module__ = "httpx._models"

        def __init__(self) -> None:
            self.method = "POST"
            self.url = "https://api.example.com/submit?token=hidden_tok_123"
            self.headers = {"X-Api-Key": "secret_hdr"}

    _FakeRequest.__name__ = "Request"
    req_var = summarize_variable("req", _FakeRequest(), ctx)
    assert "HTTPRequest(POST" in req_var.summary
    assert "hidden_tok_123" not in req_var.summary


def test_tabular_and_numeric_edge_cases_and_real_pydantic() -> None:
    import pytest

    ctx = _make_ctx()

    # Fake pandas.DataFrame + Series with secret column
    class _Iloc:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def __getitem__(self, _key: Any) -> Any:
            rows = self._rows

            class _Head:
                def to_dict(self, orient: str = "records") -> list[dict[str, Any]]:
                    _ = orient
                    return rows

            return _Head()

    class _Isna:
        def sum(self) -> dict[str, int]:
            return {"price": 2, "api_key": 0}

    class _FakePandasDF:
        __module__ = "pandas.core.frame"

        def __init__(self) -> None:
            self.shape = (10, 2)
            self.columns = ["price", "api_key"]
            self.dtypes = {"price": "float64", "api_key": "object"}
            self.iloc = _Iloc([{"price": 12.5, "api_key": "raw_secret_val"}])

        def isna(self) -> _Isna:
            return _Isna()

    _FakePandasDF.__name__ = "DataFrame"
    df_var = summarize_variable("df", _FakePandasDF(), ctx)
    assert "pandas.DataFrame(shape=(10, 2)" in df_var.summary
    assert "nulls={'price': 2}" in df_var.summary
    assert "raw_secret_val" not in str(df_var.details)
    assert "[REDACTED:key=api_key]" in str(df_var.details)

    class _FakePandasSeries:
        __module__ = "pandas.core.series"

        def __init__(self, name: str) -> None:
            self.name = name
            self.dtype = "int64"

        def __len__(self) -> int:
            return 42

        def isna(self) -> Any:
            class _S:
                def sum(self) -> int:
                    return 3

            return _S()

    _FakePandasSeries.__name__ = "Series"
    s_var = summarize_variable("s", _FakePandasSeries("revenue"), ctx)
    assert "pandas.Series(name='revenue', len=42" in s_var.summary
    s_sec = summarize_variable("s2", _FakePandasSeries("password"), ctx)
    assert "[REDACTED]" in s_sec.summary

    # Fake polars.DataFrame + Series
    class _FakePolarsCol:
        def __init__(self, nulls: int) -> None:
            self._nulls = nulls

        def null_count(self) -> int:
            return self._nulls

    class _FakePolarsDF:
        __module__ = "polars.dataframe.frame"

        def __init__(self) -> None:
            self.height = 5
            self.width = 2
            self.schema = {"score": "Float64", "secret_token": "Utf8"}

        def __getitem__(self, key: str) -> _FakePolarsCol:
            return _FakePolarsCol(1 if key == "score" else 0)

        def select(self, _cols: list[str]) -> _FakePolarsDF:
            return self

        def head(self, _n: int) -> _FakePolarsDF:
            return self

        def to_dicts(self) -> list[dict[str, Any]]:
            return [{"score": 0.9, "secret_token": "dont_leak_me"}]

    _FakePolarsDF.__name__ = "DataFrame"
    pl_var = summarize_variable("pl_df", _FakePolarsDF(), ctx)
    assert "polars.DataFrame(shape=(5, 2)" in pl_var.summary
    assert "dont_leak_me" not in str(pl_var.details)

    class _FakePolarsSeries:
        __module__ = "polars.series.series"

        def __init__(self) -> None:
            self.name = "clicks"
            self.dtype = "Int64"

        def __len__(self) -> int:
            return 100

        def null_count(self) -> int:
            return 4

    _FakePolarsSeries.__name__ = "Series"
    pls_var = summarize_variable("pls", _FakePolarsSeries(), ctx)
    assert "polars.Series(name='clicks', len=100" in pls_var.summary

    # Fake numpy.ndarray (int + empty)
    class _FakeDtype:
        def __init__(self, name: str, kind: str) -> None:
            self._name = name
            self.kind = kind

        def __str__(self) -> str:
            return self._name

    class _FakeScalar:
        def __init__(self, v: int) -> None:
            self._v = v

        def item(self) -> int:
            return self._v

    class _FakeNdarray:
        __module__ = "numpy"

        def __init__(self, size: int = 6) -> None:
            self.shape = (2, 3) if size else (0,)
            self.dtype = _FakeDtype("int64", "i")
            self.size = size

        def min(self) -> _FakeScalar:
            return _FakeScalar(-5)

        def max(self) -> _FakeScalar:
            return _FakeScalar(99)

    _FakeNdarray.__name__ = "ndarray"
    np_var = summarize_variable("arr", _FakeNdarray(), ctx)
    assert "ndarray(shape=(2, 3), dtype=int64, range=[-5, 99])" in np_var.summary
    np_empty = summarize_variable("empty_arr", _FakeNdarray(0), ctx)
    assert "empty" in np_empty.summary

    # Real Pydantic BaseModel + ValidationError
    pydantic = pytest.importorskip("pydantic")

    class _Cfg(pydantic.BaseModel):
        host: str
        port: int
        api_key: str

    model_obj = _Cfg(host="localhost", port=8080, api_key="never_leak_this")
    m_var = summarize_variable("cfg", model_obj, ctx)
    assert "host='localhost'" in m_var.summary
    assert "never_leak_this" not in m_var.summary

    try:
        _Cfg(host="localhost", port="bad", api_key="secret_input_123")  # type: ignore[arg-type]
    except Exception as exc:
        ve_var = summarize_variable("ve", exc, ctx)
        assert "ValidationError(1 errors:" in ve_var.summary
        assert "port" in ve_var.summary


def test_torch_meta_sparse_empty_bool_and_int_tensors() -> None:
    ctx = _make_ctx()

    class _Scalar:
        def __init__(self, v: int) -> None:
            self._v = v

        def item(self) -> int:
            return self._v

    class _EdgeTensor:
        __module__ = "torch"

        def __init__(
            self,
            *,
            dtype: str = "torch.int64",
            device: str = "cpu",
            is_meta: bool = False,
            is_sparse: bool = False,
            numel: int = 4,
        ) -> None:
            self.shape = (numel,) if numel else (0,)
            self.dtype = dtype
            self.device = device
            self.requires_grad = False
            self.is_meta = is_meta
            self.is_sparse = is_sparse
            self._numel = numel

        def numel(self) -> int:
            return self._numel

        def detach(self) -> _EdgeTensor:
            return self

        def is_floating_point(self) -> bool:
            return False

        def is_complex(self) -> bool:
            return False

        def min(self) -> _Scalar:
            return _Scalar(0)

        def max(self) -> _Scalar:
            return _Scalar(10)

        def sum(self) -> _Scalar:
            return _Scalar(3)

    _EdgeTensor.__name__ = "Tensor"

    assert "meta=True" in summarize_variable("t1", _EdgeTensor(is_meta=True), ctx).summary
    assert "sparse=True" in summarize_variable("t2", _EdgeTensor(is_sparse=True), ctx).summary
    assert "empty" in summarize_variable("t3", _EdgeTensor(numel=0), ctx).summary
    assert (
        "range=[0, 10]" in summarize_variable("t4", _EdgeTensor(dtype="torch.int64"), ctx).summary
    )
    assert "true=3/4" in summarize_variable("t5", _EdgeTensor(dtype="torch.bool"), ctx).summary


def test_custom_summarizer_decorator() -> None:
    class CustomMetric:
        def __init__(self, name: str, val: float) -> None:
            self.name = name
            self.val = val

    @crashcapsule.summarizer(CustomMetric)
    def _summarize(obj: CustomMetric, ctx: SummarizeContext) -> dict[str, Any]:
        _ = ctx
        return {"metric": obj.name, "val": obj.val}

    ctx = _make_ctx()
    res = summarize_variable("m", CustomMetric("acc", 0.99), ctx)
    assert res.details == {"metric": "acc", "val": 0.99}
    assert "acc" in res.summary
