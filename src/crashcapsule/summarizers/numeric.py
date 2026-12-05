"""Zero-import numeric summarizers for PyTorch Tensors and NumPy ndarrays."""

from __future__ import annotations

import math
from typing import Any

from crashcapsule.summarizers import SummarizeContext, has_mro_match

_TORCH_TENSOR_CLASSES: frozenset[str] = frozenset({"Tensor", "Parameter"})
_NUMPY_ARRAY_CLASSES: frozenset[str] = frozenset({"ndarray", "memmap"})
_MAX_EXACT_STATS_ELEMENTS = 10_000_000


def _format_float(val: Any) -> str:
    try:
        f = float(val)
        if math.isnan(f):
            return "nan"
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f"{f:.4g}"
    except Exception:
        return str(val)


def _summarize_torch_tensor(obj: Any) -> tuple[str, dict[str, Any], bool]:
    shape = tuple(int(d) for d in obj.shape)
    dtype = str(obj.dtype).replace("torch.", "")
    device = str(obj.device)
    requires_grad = bool(getattr(obj, "requires_grad", False))
    is_meta = bool(getattr(obj, "is_meta", False)) or device == "meta"
    is_sparse = bool(getattr(obj, "is_sparse", False))
    numel = int(obj.numel())

    details: dict[str, Any] = {
        "shape": list(shape),
        "dtype": dtype,
        "device": device,
        "numel": numel,
        "requires_grad": requires_grad,
    }

    parts = [f"shape={shape}", f"dtype={dtype}", f"device={device}"]
    if requires_grad:
        parts.append("requires_grad=True")
    if is_meta:
        parts.append("meta=True")
        details["is_meta"] = True
        return f"torch.Tensor({', '.join(parts)})", details, False
    if is_sparse:
        parts.append("sparse=True")
        details["is_sparse"] = True
        return f"torch.Tensor({', '.join(parts)})", details, False
    if numel == 0:
        parts.append("empty")
        return f"torch.Tensor({', '.join(parts)})", details, False

    # Compute numerical health stats safely without autograd or complex-dtype crashes
    try:
        detached = obj.detach()
        if numel > _MAX_EXACT_STATS_ELEMENTS:
            detached = detached.reshape(-1)[:_MAX_EXACT_STATS_ELEMENTS]
            details["stats_sampled"] = True

        is_floating = bool(getattr(detached, "is_floating_point", lambda: False)())
        is_complex = bool(getattr(detached, "is_complex", lambda: False)())

        if is_floating:
            nan_count = int(detached.isnan().sum().item())
            inf_count = int(detached.isinf().sum().item())
            details["nan_count"] = nan_count
            details["inf_count"] = inf_count
            if nan_count > 0:
                parts.append(f"nan={nan_count}")
            if inf_count > 0:
                parts.append(f"inf={inf_count}")
            finite_mask = detached.isfinite()
            if bool(finite_mask.any().item()):
                finite_vals = detached[finite_mask]
                min_v = finite_vals.min().item()
                max_v = finite_vals.max().item()
                mean_v = finite_vals.float().mean().item()
                details["min"] = float(min_v)
                details["max"] = float(max_v)
                details["mean"] = float(mean_v)
                parts.append(
                    f"range=[{_format_float(min_v)}, {_format_float(max_v)}] "
                    f"mean={_format_float(mean_v)}"
                )
        elif not is_complex and dtype != "bool":
            min_v = detached.min().item()
            max_v = detached.max().item()
            details["min"] = min_v
            details["max"] = max_v
            parts.append(f"range=[{min_v}, {max_v}]")
        elif dtype == "bool":
            true_count = int(detached.sum().item())
            details["true_count"] = true_count
            parts.append(f"true={true_count}/{numel}")
    except Exception:
        # Never fail capsule capture because of exotic backend/device ops
        parts.append("stats=unavailable")

    return f"torch.Tensor({', '.join(parts)})", details, numel > 16


def _summarize_numpy_array(obj: Any) -> tuple[str, dict[str, Any], bool]:
    shape = tuple(int(d) for d in obj.shape)
    dtype_obj = obj.dtype
    dtype = str(dtype_obj)
    size = int(obj.size)
    kind = getattr(dtype_obj, "kind", "")

    details: dict[str, Any] = {
        "shape": list(shape),
        "dtype": dtype,
        "size": size,
    }
    parts = [f"shape={shape}", f"dtype={dtype}"]

    if size == 0:
        parts.append("empty")
        return f"ndarray({', '.join(parts)})", details, False

    try:
        view = obj.ravel()[:_MAX_EXACT_STATS_ELEMENTS] if size > _MAX_EXACT_STATS_ELEMENTS else obj
        if size > _MAX_EXACT_STATS_ELEMENTS:
            details["stats_sampled"] = True

        if kind == "f":
            # Avoid importing numpy directly: rely on ufunc/array methods or sys.modules
            import sys

            np_mod = sys.modules.get("numpy")
            if np_mod is not None:
                nan_count = int(np_mod.isnan(view).sum())
                inf_count = int(np_mod.isinf(view).sum())
                details["nan_count"] = nan_count
                details["inf_count"] = inf_count
                if nan_count > 0:
                    parts.append(f"nan={nan_count}")
                if inf_count > 0:
                    parts.append(f"inf={inf_count}")
                finite = view[np_mod.isfinite(view)]
                if finite.size > 0:
                    min_v = float(finite.min())
                    max_v = float(finite.max())
                    mean_v = float(finite.mean())
                    details["min"] = min_v
                    details["max"] = max_v
                    details["mean"] = mean_v
                    parts.append(
                        f"range=[{_format_float(min_v)}, {_format_float(max_v)}] "
                        f"mean={_format_float(mean_v)}"
                    )
        elif kind in {"i", "u"}:
            min_v = view.min().item()
            max_v = view.max().item()
            details["min"] = min_v
            details["max"] = max_v
            parts.append(f"range=[{min_v}, {max_v}]")
        elif kind == "b":
            true_count = int(view.sum())
            details["true_count"] = true_count
            parts.append(f"true={true_count}/{size}")
    except Exception:
        parts.append("stats=unavailable")

    return f"ndarray({', '.join(parts)})", details, size > 16


def try_summarize_numeric(
    obj: Any,
    ctx: SummarizeContext,
) -> tuple[str, dict[str, Any], bool] | None:
    """Summarize PyTorch tensors or NumPy ndarrays without importing torch/numpy."""
    _ = ctx
    if has_mro_match(obj, "torch", _TORCH_TENSOR_CLASSES):
        return _summarize_torch_tensor(obj)
    if has_mro_match(obj, "numpy", _NUMPY_ARRAY_CLASSES):
        return _summarize_numpy_array(obj)
    return None
