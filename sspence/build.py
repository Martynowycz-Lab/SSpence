"""Build just the required CPU kernel, once per process, outside the source tree."""

import ctypes
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path


@lru_cache(None)
def library(name):
    src = Path(__file__).with_name(name + ".cpp")
    mode = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    with tempfile.TemporaryDirectory(prefix="sspence-") as tmp:
        target = Path(tmp) / (name + ".so")
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-ffp-contract=off",
                "-fno-math-errno",
                mode,
                str(src),
                "-o",
                str(target),
            ],
            check=True,
        )
        return ctypes.CDLL(str(target))
