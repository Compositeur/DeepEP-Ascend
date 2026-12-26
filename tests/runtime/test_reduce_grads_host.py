"""Exercise the production LB schedule without installing Torch or CANN."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_reduce_grads_schedule(tmp_path):
    root = Path(__file__).resolve().parents[2]
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("cl")
    if not compiler:
        pytest.skip("a C++17 host compiler is required")
    source = Path(__file__).with_name("reduce_grads_host.cpp")
    includes = root / "csrc/direct"
    binary = tmp_path / ("reduce_grads.exe" if os.name == "nt" else "reduce_grads")
    if Path(compiler).stem.lower() == "cl":
        args = ["/nologo", "/std:c++17", "/EHsc", "/W4", "/WX", f"/I{includes}", str(source), f"/Fe:{binary}"]
    else:
        args = ["-std=c++17", "-pthread", "-I", str(includes), str(source), "-o", str(binary)]
    subprocess.run([compiler, *args], check=True, cwd=tmp_path, timeout=90)
    subprocess.run([binary], check=True, cwd=tmp_path, timeout=30)
