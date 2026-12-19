"""Lazy, content-addressed nvcc build of the adjacent persistent CUDA mega-kernel."""
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

_DIR = Path(__file__).resolve().parent
_SOURCES = [_DIR / "mega.cu", *sorted(_DIR.glob("*.cuh"))]
_BUILT: dict[str, Path] = {}


def _nvcc_version(nvcc: str) -> str:
    try:
        out = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Failed to run nvcc ({nvcc}): {exc}. Check your CUDA toolkit installation.") from exc
    return out.stdout


def build_kernel(device: torch.device) -> Path:
    """Compile mega.cu + adjacent *.cuh for `device` and return the cached shared library."""
    if platform.system() != "Linux":
        raise RuntimeError("mega kernel build is supported only on Linux.")
    device = torch.device(device)
    if device.type != "cuda":
        raise RuntimeError(f"mega kernel requires a CUDA device, got {device}.")
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) < (8, 0):
        raise RuntimeError(f"mega kernel requires sm_80+ (Ampere or newer) with native BF16; {device} is sm_{major}{minor}.")
    arch = f"sm_{major}{minor}"
    flags = [f"-arch={arch}", "-O3", "-std=c++17", "-Xcompiler", "-fPIC", "--shared", "-DNATIVE_MUON"]
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc not found on PATH. Install the CUDA toolkit matching your PyTorch build and add nvcc to PATH.")
    version = _nvcc_version(nvcc)
    h = hashlib.sha256(version.encode())
    for part in [*(f.encode() for f in flags), *(s.name.encode() + b"\0" + s.read_bytes() for s in _SOURCES)]:
        h.update(part + b"\0")
    digest = h.hexdigest()
    if digest in _BUILT:
        return _BUILT[digest]
    lib = Path(torch.hub.get_dir()) / "twinlitenetng-mega" / digest[:16] / "libmega.so"
    if lib.exists():
        _BUILT[digest] = lib
        return lib
    lib.parent.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{digest[:16]}-", dir=lib.parent.parent))
    cmd = [nvcc, *flags, str(_DIR / "mega.cu"), "-o", str(tmp / "libmega.so")]
    try:
        res = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
        if res.returncode != 0 or not (tmp / "libmega.so").exists():
            msg = (res.stderr or res.stdout).strip()
            raise RuntimeError(f"nvcc build failed (exit {res.returncode}).\nCommand: {' '.join(cmd)}\n{msg}")
        try:
            os.rename(tmp, lib.parent)
        except OSError:
            if not lib.exists():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _BUILT[digest] = lib
    return lib
