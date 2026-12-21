"""CPU coordinate annealing with a checked native score and fixed schedule."""

import ctypes as ct
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from .build import library
from .response import initial


@lru_cache(None)
def native():
    lib = library("harmonics")
    fn = lib.optimize
    fn.restype = ct.c_double
    p = ct.c_void_p
    fn.argtypes = [ct.c_int, ct.c_int] + [p] * 6 + [ct.c_int, p, ct.c_ulonglong, p, p, ct.c_int]
    return fn


def score(t, phi):
    """Q = Re sum W exp(i sum sign * phi), evaluated without the native kernel."""
    return np.sum((t["c"] * np.exp(1j * (phi[t["h"]] * t["p"]).sum(1))).real)


def solve(t, start, temps, seed, hold=False):
    """A single anneal or (hold=True) a frozen sweep to read off local fields."""
    phi = np.ascontiguousarray(start, dtype=np.float64).copy()
    temps = np.ascontiguousarray(temps, np.float64)
    trace = np.zeros(len(temps) + 1)
    spectrum = np.zeros((len(phi), 6))

    def ptr(x):
        return x.ctypes.data

    result = native()(
        len(phi),
        len(t["h"]),
        *[ptr(t[k]) for k in ("h", "p", "c", "cen", "base")],
        ptr(phi),
        len(temps),
        ptr(temps),
        int(seed),
        ptr(trace),
        ptr(spectrum) if hold else None,
        int(hold),
    )
    if not abs(trace[-1] - result) < 2e-7 * (1 + abs(result)):
        raise ArithmeticError("Local score did not sum to the total")
    return phi, trace, spectrum


def field_scale(t):
    # Estimated RMS of a conditional field under random phases, on better-supported variables.
    power = np.bincount(t["h"].ravel(), np.repeat(abs(t["c"]) ** 2, 3), len(t["base"]))
    u = np.quantile(power[power > 0], 0.75) ** 0.5
    return u


def stages(a, t):
    """First the quarter with strong internal coupling, then half, then all."""
    n = len(a["fe"])
    levels = []
    for fraction in (0.25, 0.50, 1.0):
        active = np.zeros(n, bool)
        active[a["order"][: round(n * fraction)]] = True
        take = active[t["h"]].all(1)
        if not np.any(take):
            continue
        if levels and np.array_equal(levels[-1][2], active):
            continue
        u = {k: np.ascontiguousarray(t[k][take]) for k in ("c", "h", "p")}
        u.update(base=t["base"], cen=t["cen"].copy())
        rate = field_scale(u)
        path = np.geomspace(0.37, 0.055, 95) if levels else np.geomspace(1.12, 0.115, 1200)
        levels.append((u, np.r_[rate * path, np.zeros(10)], active))
    if not levels or not levels[-1][-1].all():
        raise ValueError("No usable unseeded terms")
    return levels


def search(a, t, ss, nworkers):
    """Independent random starts in seed order. Parallelism does not change the winner."""
    native()
    steps = stages(a, t)

    def run(r):
        phase = initial(a, int(r))
        for i, (u, temp, _) in enumerate(steps):
            phase, tr, _ = solve(u, phase, temp, int(r) + 534297 + 9973 * i)
            if not np.all(np.isfinite(tr)) or min(np.diff(tr[-11:])) < -2.0e-7:
                raise ArithmeticError("Score check failed at zero temperature")
        return phase, tr[-1]

    tick = time.monotonic()
    print(
        "starts",
        len(ss),
        "stages",
        [(int(m.sum()), len(q["c"]), len(temp)) for q, temp, m in steps],
        time.ctime(),
        flush=True,
    )
    with ThreadPoolExecutor(nworkers) as pool:
        x, vals = map(np.stack, zip(*pool.map(run, ss)))
    print("searched", round(time.monotonic() - tick, 2), "s", time.ctime(), flush=True)
    return dict(trials=x, Q=vals, seeds=np.array(ss), core=steps[0][2])


def field(t, p):
    _, tr, v = solve(t, p, [0.0], 11, True)
    if not np.isclose(score(t, p), tr[0], rtol=1.0e-10, atol=1e-7):
        raise ArithmeticError("Independent score mismatch")
    a, b, c = np.ascontiguousarray(v).view("complex128").T
    # Both signs give the same second harmonic. Only the allowed axis discriminates.
    strength = abs(a)
    cent = t["cen"].astype(bool)
    # Cubic-only acentric fields select three equivalent angles, not a unique phase.
    u = np.exp(1j * t["base"][cent])
    strength[cent] = abs((a[cent] * u + c[cent] * u**3).real)
    return dict(first=a, second=b, third=c, confidence=strength)
