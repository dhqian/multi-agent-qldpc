"""Copy the code matrices of the data repository into dist_tool/codes/.

    python scripts/import_data_package.py <unpacked data repository>

Copies 01_code_instances/<code_id>/matrices.npz (the 36 reported codes) and
05_decoding_data/reference_matrices/<code_id>/matrices.npz (literature references) to
dist_tool/codes/<code_id>.npz, where the distance, code-capacity and circuit-level tools
look for them. Existing files are kept unless they differ, in which case the script stops.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "dist_tool" / "codes"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    package = Path(sys.argv[1]).resolve()
    sources = sorted((package / "01_code_instances").glob("*/matrices.npz"))
    sources += sorted((package / "05_decoding_data" / "reference_matrices").glob("*/matrices.npz"))
    if not sources:
        print(f"no matrices.npz found under {package}")
        return 2
    DEST.mkdir(parents=True, exist_ok=True)
    copied = kept = 0
    for src in sources:
        dst = DEST / f"{src.parent.name}.npz"
        if dst.exists():
            if _sha256(dst) != _sha256(src):
                print(f"refusing to overwrite a different file: {dst}")
                return 1
            kept += 1
            continue
        shutil.copy2(src, dst)
        copied += 1
    print(f"{copied} codes copied, {kept} already present, in {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
