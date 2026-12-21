"""Bound the allocation and check the potential table."""

import math
import os
import numpy as np
from .constants import (
    DEFAULT_MAX_DENSE_UG_GIB,
    DENSE_UG_BUILD_BYTES_PER_VOXEL,
    DENSE_UG_CACHE_LOAD_BYTES_PER_VOXEL,
)


def dense_ug_memory_plan(h_lim: int, k_lim: int, l_lim: int) -> dict[str, int | list[int]]:
    """Estimate dense U_g grid storage and peak working memory before allocation."""

    limits = tuple(int(value) for value in (h_lim, k_lim, l_lim))
    if any(value < 0 for value in limits):
        raise ValueError(f"dense U_g limits must be nonnegative, got {limits}")
    shape = tuple(2 * value + 1 for value in limits)
    voxels = math.prod(shape)
    return {
        "shape": list(shape),
        "voxels": int(voxels),
        "cube_bytes": int(voxels * np.dtype(np.complex128).itemsize),
        "estimated_cache_load_peak_bytes": int(voxels * DENSE_UG_CACHE_LOAD_BYTES_PER_VOXEL),
        "estimated_build_peak_bytes": int(voxels * DENSE_UG_BUILD_BYTES_PER_VOXEL),
    }


def dense_ug_memory_limit_bytes() -> int:
    """Return the dense U_g working-memory ceiling, with an explicit env override."""

    raw = os.environ.get("GROND_MAX_DENSE_UG_GIB", str(DEFAULT_MAX_DENSE_UG_GIB)).strip()
    try:
        gib = float(raw)
    except ValueError as exc:
        raise ValueError("GROND_MAX_DENSE_UG_GIB must be a positive finite number") from exc
    if not math.isfinite(gib) or gib <= 0.0:
        raise ValueError("GROND_MAX_DENSE_UG_GIB must be a positive finite number")
    return int(gib * (1024**3))


def enforce_dense_ug_memory_limit(
    plan: dict[str, int | list[int]], *, operation: str
) -> dict[str, int | str | list[int]]:
    """Fail before a dense U_g allocation whose estimated peak exceeds the limit."""

    estimate_key = {
        "build": "estimated_build_peak_bytes",
        "cache load": "estimated_cache_load_peak_bytes",
    }.get(operation)
    if estimate_key is None:
        raise ValueError(f"unknown dense U_g memory operation {operation!r}")
    estimated = int(plan[estimate_key])
    limit = dense_ug_memory_limit_bytes()
    status: dict[str, int | str | list[int]] = {
        **plan,
        "operation": operation,
        "estimated_peak_bytes": estimated,
        "limit_bytes": limit,
    }
    if estimated > limit:
        shape = " x ".join(str(value) for value in plan["shape"])
        gib = 1024**3
        raise MemoryError(
            f"Dense U_g {operation} refused before allocation: grid {shape} "
            f"({int(plan['voxels']):,} voxels, {int(plan['cube_bytes']) / gib:.2f} GiB stored) "
            f"has an estimated {estimated / gib:.2f} GiB peak, above the {limit / gib:.2f} GiB "
            "safety limit. Increase ug_d_min to reduce the reciprocal grid, or set "
            "GROND_MAX_DENSE_UG_GIB to a larger value only after confirming available memory."
        )
    return status


def validate_ug_cube(cube: np.ndarray, expected_shape: tuple[int, int, int]) -> np.ndarray:
    """Return a finite complex128 U_g cube of exactly the expected shape."""

    cube = np.asarray(cube)
    if cube.shape != expected_shape:
        raise ValueError(f"U_g cache shape {cube.shape} does not match expected {expected_shape}")
    if cube.dtype != np.dtype(np.complex128):
        raise ValueError(f"U_g cache dtype {cube.dtype} is not complex128")
    flat = cube.reshape(-1)
    for start in range(0, len(flat), 1_000_000):
        if not np.isfinite(flat[start : start + 1_000_000]).all():
            raise ValueError("U_g cache contains non-finite values")
    return cube
