from __future__ import annotations
import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import threading
from functools import lru_cache
from pathlib import Path
import numpy as np
from laguerre_core.tessellation.errors import VoroExecutionError
from laguerre_core.tessellation.types import VoronoiCell

_CORE_DIR = Path(__file__).resolve().parent.parent
_SOURCE_DIR = _CORE_DIR / "CGAL"
_SOURCE_PATH = _SOURCE_DIR / "cgal_tessellate.cpp"
_BIN_DIR = _SOURCE_DIR / "bin"
_BIN_PATH = _BIN_DIR / "cgal_tessellate"


@lru_cache(maxsize=1)
def _load_pybind_compute_cells():
    try:
        module = importlib.import_module("power_tessellate")
        compute_cells = getattr(module, "compute_cells", None)
        if compute_cells is not None:
            return compute_cells
    except ImportError:
        pass
    candidates = sorted(_SOURCE_DIR.glob("power_tessellate*.so"))
    if not candidates:
        raise ModuleNotFoundError("power_tessellate extension not found")
    module_path = candidates[0]
    spec = importlib.util.spec_from_file_location("power_tessellate", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load pybind backend spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("power_tessellate", module)
    spec.loader.exec_module(module)
    compute_cells = getattr(module, "compute_cells", None)
    if compute_cells is None:
        raise AttributeError(f"{module_path} does not export compute_cells")
    return compute_cells


def _ensure_cgal_binary(logger) -> str:
    _BIN_DIR.mkdir(parents=True, exist_ok=True)
    needs_build = not _BIN_PATH.exists()
    if not needs_build:
        needs_build = _BIN_PATH.stat().st_mtime < _SOURCE_PATH.stat().st_mtime
    if needs_build:
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            str(_SOURCE_PATH),
            "-o",
            str(_BIN_PATH),
            "-lmpfr",
            "-lgmp",
        ]
        logger.info("Building CGAL tessellation fallback binary: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            raise VoroExecutionError(
                f"Failed to build CGAL tessellation fallback: {exc.stderr or exc.stdout}"
            ) from exc
    return str(_BIN_PATH)


def _write_domain_header(fh, domain_spec: dict[str, object]) -> None:
    domain_type = str(domain_spec.get("type", "box"))
    if domain_type == "box":
        limits = np.asarray(domain_spec["limits"], dtype=float)
        fh.write(
            f"domain box {limits[0, 0]} {limits[0, 1]} {limits[1, 0]} {limits[1, 1]} {limits[2, 0]} {limits[2, 1]}\n"
        )
        return
    if domain_type == "cylinder":
        center_xy = np.asarray(domain_spec["center_xy"], dtype=float)
        fh.write(
            f"domain cylinder {center_xy[0]} {center_xy[1]} {float(domain_spec['radius'])} {float(domain_spec['zmin'])} {float(domain_spec['zmax'])} {int(domain_spec.get('n_sides', 64))}\n"
        )
        return
    raise VoroExecutionError(f"Unsupported domain type: {domain_type}")


def _parse_tessellation_output(stdout: str) -> list[VoronoiCell]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        return []
    if not lines[0].startswith("cells "):
        raise VoroExecutionError(
            f"Unexpected tessellation backend output header: {lines[0]}"
        )
    idx = 1
    cells: list[VoronoiCell] = []
    while idx < len(lines):
        parts = lines[idx].split()
        if parts[0] != "cell" or len(parts) != 6:
            raise VoroExecutionError(f"Unexpected cell header: {lines[idx]}")
        cell_id = int(parts[1])
        volume = float(parts[2])
        centroid = np.array(
            [float(parts[3]), float(parts[4]), float(parts[5])], dtype=float
        )
        idx += 1
        v_parts = lines[idx].split()
        if v_parts[0] != "verts" or len(v_parts) != 2:
            raise VoroExecutionError(f"Unexpected verts header: {lines[idx]}")
        n_verts = int(v_parts[1])
        idx += 1
        vertices: list[list[float]] = []
        for _ in range(n_verts):
            x, y, z = map(float, lines[idx].split())
            vertices.append([x, y, z])
            idx += 1
        f_parts = lines[idx].split()
        if f_parts[0] != "faces" or len(f_parts) != 2:
            raise VoroExecutionError(f"Unexpected faces header: {lines[idx]}")
        n_faces = int(f_parts[1])
        idx += 1
        faces: list[dict[str, object]] = []
        for _ in range(n_faces):
            face_parts = lines[idx].split()
            adjacent = int(face_parts[0])
            n_face_vertices = int(face_parts[1])
            fidx = [int(v) for v in face_parts[2 : 2 + n_face_vertices]]
            faces.append({"vertices": fidx, "adjacent_cell": adjacent})
            idx += 1
        if lines[idx] != "endcell":
            raise VoroExecutionError(f"Missing endcell marker: {lines[idx]}")
        idx += 1
        cells.append(
            VoronoiCell(
                id=cell_id,
                volume=volume,
                centroid=centroid,
                vertices=vertices,
                faces=faces,
            )
        )
    return cells


def _arrays_convert(arr: dict) -> list:
    n = int(arr["n_cells"])
    cell_ids = arr["cell_ids"].tolist()
    volumes = arr["volumes"].tolist()
    centroids = arr["centroids"].tolist()
    vert_ptrs = arr["vert_ptrs"].tolist()
    verts = arr["verts"].tolist()
    vol_grads = arr["vol_grads"].tolist()
    vif_ptrs = arr["vif_ptrs"].tolist()
    vif = arr["vif"].tolist()
    face_ptrs = arr["face_ptrs"].tolist()
    face_adjacent = arr["face_adjacent"].tolist()
    face_dpi = arr["face_domain_plane_index"].tolist()
    face_normals = arr["face_normals"].tolist()
    face_rhs = arr["face_rhs"].tolist()
    face_areas = arr["face_areas"].tolist()
    face_vert_ptrs = arr["face_vert_ptrs"].tolist()
    face_verts = arr["face_verts"].tolist()
    face_area_grads = arr["face_area_grads"].tolist()
    cells: list = []
    for ci in range(n):
        v0 = int(vert_ptrs[ci])
        v1 = int(vert_ptrs[ci + 1])
        f0 = int(face_ptrs[ci])
        f1 = int(face_ptrs[ci + 1])
        faces = []
        for fi in range(f0, f1):
            fv0 = int(face_vert_ptrs[fi])
            fv1 = int(face_vert_ptrs[fi + 1])
            faces.append(
                {
                    "adjacent_cell": int(face_adjacent[fi]),
                    "vertices": face_verts[fv0:fv1],
                    "normal": face_normals[fi],
                    "rhs": float(face_rhs[fi]),
                    "domain_plane_index": int(face_dpi[fi]),
                    "area": float(face_areas[fi]),
                    "area_gradient_vertices": face_area_grads[fv0:fv1],
                }
            )
        vc = VoronoiCell(
            id=int(cell_ids[ci]),
            volume=float(volumes[ci]),
            centroid=centroids[ci],
            vertices=verts[v0:v1],
            faces=faces,
        )
        vc.volume_gradient_vertices = vol_grads[v0:v1]
        vc.vertex_incident_faces = [
            vif[int(vif_ptrs[vi]) : int(vif_ptrs[vi + 1])] for vi in range(v0, v1)
        ]
        cells.append(vc)
    return cells


def _pybind_convert(pybind_cells: list) -> list:
    cells = []
    for c in pybind_cells:
        vertices = [[float(v[0]), float(v[1]), float(v[2])] for v in c["vertices"]]
        faces = []
        for f in c["faces"]:
            adjacent = f.get("adjacent_cell", f.get("adjacent", -1))
            face_dict = {
                "adjacent_cell": int(adjacent),
                "vertices": list(f["vertices"]),
            }
            for _key in (
                "normal",
                "rhs",
                "domain_plane_index",
                "area",
                "area_gradient_vertices",
            ):
                if _key in f:
                    face_dict[_key] = f[_key]
            faces.append(face_dict)
        vc = VoronoiCell(
            id=c["id"],
            volume=c["volume"],
            centroid=[
                float(c["centroid"][0]),
                float(c["centroid"][1]),
                float(c["centroid"][2]),
            ],
            vertices=vertices,
            faces=faces,
        )
        for _key in ("vertex_incident_faces", "volume_gradient_vertices"):
            if _key in c:
                setattr(vc, _key, c[_key])
        cells.append(vc)
    return cells


_GEOGRAM_LOAD_LOCK = threading.Lock()


def _load_geogram_module():
    import ctypes as _ct
    import importlib.util as _iu

    _cached = sys.modules.get("geogram_tessellate")
    if _cached is not None:
        return _cached
    with _GEOGRAM_LOAD_LOCK:
        _cached = sys.modules.get("geogram_tessellate")
        if _cached is not None:
            return _cached
        _lib_dir = _CORE_DIR / "geogram" / "build" / "lib"
        for _lib_path in sorted(_lib_dir.glob("libgeogram.so*")):
            if _lib_path.is_symlink():
                continue
            try:
                _ct.CDLL(str(_lib_path), mode=_ct.RTLD_GLOBAL)
            except OSError:
                continue
            break
        _candidates = sorted((_CORE_DIR / "geogram").glob("geogram_tessellate*.so"))
        if not _candidates:
            raise ModuleNotFoundError("geogram_tessellate extension not found")
        _module_path = _candidates[0]
        _spec = _iu.spec_from_file_location("geogram_tessellate", _module_path)
        if _spec is None or _spec.loader is None:
            raise ImportError(f"Failed to load geogram spec from {_module_path}")
        _module = _iu.module_from_spec(_spec)
        sys.modules.setdefault("geogram_tessellate", _module)
        _spec.loader.exec_module(_module)
        return _module


def _load_geogram_compute_cells():
    _module = _load_geogram_module()
    _fn = getattr(_module, "compute_cells", None)
    if _fn is None:
        raise AttributeError("geogram_tessellate does not export compute_cells")
    return _fn


def _load_geogram_compute_cells_arrays():
    _module = _load_geogram_module()
    _fn = getattr(_module, "compute_cells_arrays", None)
    if _fn is None:
        raise AttributeError("geogram_tessellate does not export compute_cells_arrays")
    return _fn


def run_geogram_tessellation(
    *, points: np.ndarray, weights: np.ndarray, domain_spec: dict[str, object], logger
) -> list[VoronoiCell]:
    points_arr = np.asarray(points, dtype=float)
    weights_arr = np.asarray(weights, dtype=float)
    _ds = dict(domain_spec)
    if _ds.get("type", "box") == "box" and "size" not in _ds:
        _limits = np.asarray(_ds["limits"], dtype=float)
        _ds["size"] = float(np.max(_limits[:, 1] - _limits[:, 0]))
    domain_spec = _ds
    if (
        os.environ.get("GEOGRAM_TESSELLATE", "1").strip() not in ("0", "false", "no")
        and len(points_arr) >= 4
    ):
        try:
            _arr_fn = None
            try:
                _arr_fn = _load_geogram_compute_cells_arrays()
            except AttributeError:
                pass
            if _arr_fn is not None:
                try:
                    cells = _arrays_convert(
                        _arr_fn(points_arr, weights_arr, domain_spec)
                    )
                    if len(cells) > 0:
                        return cells
                except Exception:
                    logger.warning(
                        "P3e arrays backend failed — falling back to dict path",
                        exc_info=True,
                    )
            _geogram_fn = _load_geogram_compute_cells()
            cells = _pybind_convert(_geogram_fn(points_arr, weights_arr, domain_spec))
            if len(cells) > 0:
                return cells
        except Exception:
            pass
    if os.environ.get("CGAL_USE_PYBIND", "1").strip() not in ("0", "false", "no"):
        try:
            _pybind_tessellate = _load_pybind_compute_cells()
            cells = _pybind_convert(
                _pybind_tessellate(points_arr, weights_arr, domain_spec)
            )
            if len(cells) > 0 or len(points_arr) == 0:
                return cells
        except Exception:
            pass
    binary_path = _ensure_cgal_binary(logger)
    if points_arr.ndim != 2 or points_arr.shape[1] != 3:
        raise VoroExecutionError(
            f"Tessellation expects points with shape (N, 3), got {points_arr.shape}"
        )
    if weights_arr.ndim != 1:
        raise VoroExecutionError(
            f"Tessellation expects 1D weights, got {weights_arr.shape}"
        )
    if len(points_arr) != len(weights_arr):
        raise VoroExecutionError(
            f"Tessellation points/weights length mismatch: points={len(points_arr)}, weights={len(weights_arr)}"
        )
    if not np.isfinite(points_arr).all() or not np.isfinite(weights_arr).all():
        raise VoroExecutionError(
            "Tessellation received non-finite point or weight values"
        )
    with tempfile.NamedTemporaryFile(
        suffix=".txt", delete=False, mode="w", encoding="utf-8"
    ) as tf:
        input_path = tf.name
        _write_domain_header(tf, domain_spec)
        tf.write(f"n {len(points_arr)}\n")
        for idx, (p, w) in enumerate(zip(points_arr, weights_arr, strict=True)):
            tf.write(f"{idx} {p[0]} {p[1]} {p[2]} {float(w)}\n")
    try:
        proc = subprocess.run(
            [binary_path, input_path], check=True, capture_output=True, text=True
        )
        return _parse_tessellation_output(proc.stdout)
    except FileNotFoundError as exc:
        raise VoroExecutionError(
            f"Tessellation binary not found: {binary_path}"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise VoroExecutionError(
            f"Tessellation failed with return code {exc.returncode}: {exc.stderr or exc.stdout}"
        ) from exc
    finally:
        if os.path.exists(input_path):
            os.unlink(input_path)


def run_geogram_tessellation_raw(
    *, points: np.ndarray, weights: np.ndarray, domain_spec: dict[str, object], logger
) -> dict | None:
    points_arr = np.asarray(points, dtype=float)
    weights_arr = np.asarray(weights, dtype=float)
    _ds = dict(domain_spec)
    if _ds.get("type", "box") == "box" and "size" not in _ds:
        _limits = np.asarray(_ds["limits"], dtype=float)
        _ds["size"] = float(np.max(_limits[:, 1] - _limits[:, 0]))
    domain_spec = _ds
    if os.environ.get("GEOGRAM_TESSELLATE", "1").strip() in ("0", "false", "no"):
        return None
    if len(points_arr) < 4:
        return None
    try:
        _arr_fn = _load_geogram_compute_cells_arrays()
    except AttributeError:
        return None
    try:
        arr = _arr_fn(points_arr, weights_arr, domain_spec)
    except Exception:
        logger.warning(
            "P3e arrays raw backend failed — caller falls back to the object path",
            exc_info=True,
        )
        return None
    if int(arr.get("n_cells", 0)) > 0:
        return arr
    return None


__all__ = ["run_geogram_tessellation", "run_geogram_tessellation_raw"]
