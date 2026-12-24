# Offline reference papers

During a search the curator and the researchers may read the PDFs in this folder and their text in
`extracted_text/` with their built-in file tools (the agents' prompts mention this folder). The papers are not
redistributed here. `fetch_refs.py` downloads the arXiv versions of the papers that were present during the
searches; the three journal-only items it lists can be added by hand. `extract_pdfs.py` (PyMuPDF) then writes
the plain-text versions.

```bash
python refs/fetch_refs.py
python refs/extract_pdfs.py
```

A search runs without these files; the agents then rely on their own knowledge and, in the discovery
configuration, on web and arXiv access.
