"""Load a CSS code (Hx, Hz) from matrix files or from a Python callable.

File formats (auto-detected by extension):
  .npy            -> numpy.load
  .npz            -> first array, or keys 'hx'/'hz' handled by load_css
  .txt/.csv/.alist/other text -> 0/1 matrix; accepts whitespace- or
                    comma-separated rows, or rows of bare '0101...' digits.

Python callable:
  spec = "module.path:func"   or   "C:/path/to/file.py:func"
  The function is called with optional keyword args and must return
  (Hx, Hz) or an object exposing .hx/.hz (or .Hx/.Hz).
"""
from __future__ import annotations

import importlib
import importlib.util
import os

import numpy as np

from .gf2 import as_gf2


def load_matrix(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        return as_gf2(np.load(path))
    if ext == ".npz":
        z = np.load(path)
        return as_gf2(z[z.files[0]])
    # text
    rows = []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "," in line:
                toks = [t for t in line.split(",") if t != ""]
            elif " " in line or "\t" in line:
                toks = line.split()
            else:
                toks = list(line)  # bare digit string '0101'
            rows.append([int(t) for t in toks])
    return as_gf2(np.array(rows, dtype=np.uint8))


def load_css_from_files(hx_path: str, hz_path: str):
    return load_matrix(hx_path), load_matrix(hz_path)


def _import_target(spec: str):
    if ":" not in spec:
        raise ValueError("callable spec must be 'module:func' or 'file.py:func'")
    mod_part, func = spec.rsplit(":", 1)
    if mod_part.endswith(".py") or os.path.sep in mod_part or "/" in mod_part:
        import sys
        modname = os.path.splitext(os.path.basename(mod_part))[0]
        pkg_dir = os.path.dirname(os.path.abspath(mod_part))
        if pkg_dir not in sys.path:        # let the file import sibling modules
            sys.path.insert(0, pkg_dir)
        s = importlib.util.spec_from_file_location(modname, mod_part)
        module = importlib.util.module_from_spec(s)
        s.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_part)
    return getattr(module, func)


def _coerce_kwargs(pairs):
    """Turn ['n=1000','foo=bar'] into {'n':1000,'foo':'bar'} with int/float coercion."""
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise ValueError(f"bad --kw '{p}', expected key=value")
        k, v = p.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                continue
        out[k.strip()] = v
    return out


def load_css_from_callable(spec: str, kw_pairs=None):
    func = _import_target(spec)
    kwargs = _coerce_kwargs(kw_pairs)
    obj = func(**kwargs)
    if isinstance(obj, (tuple, list)) and len(obj) == 2:
        Hx, Hz = obj
    elif hasattr(obj, "hx") and hasattr(obj, "hz"):
        Hx, Hz = obj.hx, obj.hz
    elif hasattr(obj, "Hx") and hasattr(obj, "Hz"):
        Hx, Hz = obj.Hx, obj.Hz
    else:
        raise TypeError("callable must return (Hx, Hz) or expose .hx/.hz")
    return as_gf2(Hx), as_gf2(Hz)
