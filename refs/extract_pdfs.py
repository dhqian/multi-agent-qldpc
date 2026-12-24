"""Extract text from PDFs in this folder into extracted_text/.

Idempotent: skips any PDF that already has a matching .txt.
Output format: each page is preceded by

    \n\n===== PAGE N =====\n

Usage:
    python extract_pdfs.py            # extract all not-yet-extracted PDFs
    python extract_pdfs.py --force    # re-extract everything
"""
import sys
from pathlib import Path

import fitz  # PyMuPDF

REFS_DIR = Path(__file__).resolve().parent
OUT_DIR = REFS_DIR / "extracted_text"


def extract(pdf_path: Path) -> str:
    doc = fitz.open(pdf_path)
    return "".join(
        "\n\n===== PAGE %d =====\n%s" % (i, page.get_text())
        for i, page in enumerate(doc, 1)
    )


def main() -> None:
    force = "--force" in sys.argv
    OUT_DIR.mkdir(exist_ok=True)

    pdfs = sorted(REFS_DIR.glob("*.pdf"))
    if not pdfs:
        print("No PDFs found in", REFS_DIR)
        return

    for pdf in pdfs:
        out = OUT_DIR / (pdf.stem + ".txt")
        if out.exists() and not force:
            print("skip (exists):", pdf.name)
            continue
        text = extract(pdf)
        out.write_text(text, encoding="utf-8")
        print("extracted:", pdf.name, "->", out.name, "(%d chars)" % len(text))


if __name__ == "__main__":
    main()
