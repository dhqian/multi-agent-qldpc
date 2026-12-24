"""Download the offline reference papers that the agents may read (refs/).

The papers are not redistributed with this repository. This script downloads the
arXiv versions listed below into refs/; the journal-only items are listed with their
DOIs and have to be placed here manually if wanted. Then run extract_pdfs.py
(PyMuPDF) to create refs/extracted_text/.

    python refs/fetch_refs.py
    python refs/extract_pdfs.py
"""
from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

REFS_DIR = Path(__file__).resolve().parent

ARXIV = [
    "0804.4316v1", "1207.0732v1", "1904.02703v3", "2012.09271v3", "2111.03654v2",
    "2206.07750v1", "2308.07915", "2401.06874v3", "2501.09622v3", "2502.17052v4",
    "2503.03827v3", "2503.04699v2", "2510.20728v3", "2601.18562v1", "2601.18879v2",
    "2602.08990v1", "2603.22532v1", "2603.28627v1", "2605.01942v1", "2605.23894v1",
    "2606.02418v1", "2606.05044v1", "2606.17268v1", "2606.24808v1", "2606.25330v1",
    "2606.25870v1", "2607.25865v1", "2607.27644v1", "2607.28795v1",
]

JOURNAL_ONLY = [
    "Su et al., Discovery of optimal quantum codes via reinforcement learning, "
    "Phys. Rev. Applied 23, 034048 (2025), doi:10.1103/PhysRevApplied.23.034048",
    "Elkelesh et al., Decoder-in-the-loop: genetic optimization-based LDPC code design, "
    "IEEE Access (2019), doi:10.1109/ACCESS.2019.2942999",
    "Bravyi et al., High-threshold and low-overhead fault-tolerant quantum memory, "
    "Nature 627, 778 (2024), doi:10.1038/s41586-024-07107-7 (article and Supplementary "
    "Information; arXiv:2308.07915 is downloaded above)",
]


def main() -> int:
    failed = []
    for arxiv_id in ARXIV:
        out = REFS_DIR / f"{arxiv_id}.pdf"
        if out.exists():
            print("skip (exists):", out.name)
            continue
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "refs-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                out.write_bytes(resp.read())
            print("downloaded:", out.name)
        except Exception as exc:  # network errors are reported, not fatal
            failed.append(arxiv_id)
            print("failed:", arxiv_id, exc)
        time.sleep(3)   # arXiv asks for at most one request every 3 s
    print("\nJournal-only items (place the PDFs in refs/ manually if wanted):")
    for item in JOURNAL_ONLY:
        print("  -", item)
    if failed:
        print("\nFailed downloads:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
