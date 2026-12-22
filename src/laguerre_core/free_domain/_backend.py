from __future__ import annotations
import importlib.util
import subprocess
import sys
import threading
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_SOURCE = _DIR / "clip_kernel.cpp"
_MODULE = "free_domain_clip"
_LOCK = threading.Lock()


def _target() -> Path:
    import sysconfig

    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    return _DIR / f"{_MODULE}{suffix}"


def _so_path() -> Path:
    target = _target()
    if target.exists():
        return target
    cands = sorted(_DIR.glob(f"{_MODULE}*.so"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else _DIR / f"{_MODULE}.so"


def _build(so: Path, logger=None) -> None:
    import sysconfig

    include = sysconfig.get_paths()["include"]
    try:
        import pybind11

        pybind_inc = pybind11.get_include()
    except ImportError as exc:
        raise RuntimeError("pybind11 is required to build the obstacle kernel") from exc
    cmd = [
        "g++",
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-fopenmp",
        f"-I{include}",
        f"-I{pybind_inc}",
        str(_SOURCE),
        "-o",
        str(_target()),
    ]
    if logger is not None:
        logger.info("Building obstacle clip kernel: %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"obstacle clip kernel build failed:\n{proc.stderr[-4000:]}")


def load_kernel(logger=None):
    cached = sys.modules.get(_MODULE)
    if cached is not None and hasattr(cached, "clip_cells"):
        return cached
    with _LOCK:
        cached = sys.modules.get(_MODULE)
        if cached is not None and hasattr(cached, "clip_cells"):
            return cached
        so = _so_path()
        if not so.exists() or (
            _SOURCE.exists() and so.stat().st_mtime < _SOURCE.stat().st_mtime
        ):
            _build(so, logger)
            so = _target() if _target().exists() else _so_path()
        if not so.exists():
            raise ModuleNotFoundError(f"obstacle clip kernel not found at {so}")
        spec = importlib.util.spec_from_file_location(_MODULE, so)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {so}")
        module = importlib.util.module_from_spec(spec)
        sys.modules.setdefault(_MODULE, module)
        spec.loader.exec_module(module)
        return module


__all__ = ["load_kernel"]
