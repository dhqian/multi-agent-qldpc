#!/usr/bin/env python
"""Exact CSS-code deduplication via BLISS canonical labeling.

Standalone tool. Given a new code x and an archive A
of codes, decide whether x is an exact (Tanner-graph isomorphic) duplicate of
some code in A. Requires python-igraph (search environment; `pip install igraph`).

Examples
--------
  # built-in demonstration (gross code + relabeled copy + variants)
  python run_dedup.py --demo

  # is x a duplicate of anything in the archive? (codes given as module:func)
  python run_dedup.py --x qec_score.examples:bb_144 \
                      --archive qec_score.examples:bb_72 qec_score.examples:bb_144_variant

  # deduplicate a whole batch, print unique representatives and groups
  python run_dedup.py --batch qec_score.examples:bb_144 qec_score.examples:bb_144_variant \
                              qec_score.examples:bb_144_alt_lattice
"""
from __future__ import annotations

import argparse
import sys

from qec_score import codes_io, dedup


def _load(spec):
    """Load (Hx, Hz) from a 'module:func' / 'file.py:func' spec."""
    return codes_io.load_css_from_callable(spec)


def demo():
    import numpy as np
    from qec_score.examples import bb_144, bb_144_variant, bb_144_alt_lattice, bb_72

    # an isomorphic copy of the gross code: random qubit + check relabeling
    Hx, Hz = bb_144()
    rng = np.random.default_rng(0)
    pcol = rng.permutation(Hx.shape[1])
    Hx_rl = Hx[rng.permutation(Hx.shape[0])][:, pcol]
    Hz_rl = Hz[rng.permutation(Hz.shape[0])][:, pcol]

    ds = dedup.DedupSet()
    ds.add(*bb_144(), name="gross[[144,12,12]]")
    print("Exact BLISS deduplication\n")
    print("Archive A = { gross[[144,12,12]] }\n")

    tests = [
        ("gross itself",                  bb_144()),
        ("gross relabeled (perm copy)",   (Hx_rl, Hz_rl)),
        ("(12,6) variant, diff polynom",  bb_144_variant()),
        ("(24,3) different lattice",      bb_144_alt_lattice()),
        ("bb_72 (different n)",           bb_72()),
    ]
    print(f"{'new code x':32s} {'n':>4}   duplicate of A?   matched")
    print("-" * 72)
    for nm, (hx, hz) in tests:
        match = ds.find(hx, hz)
        verdict = "DUPLICATE" if match else "unique"
        print(f"{nm:32s} {hx.shape[1]:>4}   {verdict:>13}    {match or '-'}")

    print("\nContrast with the gamma novelty fingerprint (qec_score.novelty):")
    print("  '(12,6) variant': gamma calls it a DUPLICATE (gamma=0, local stats match),")
    print("                    BLISS calls it UNIQUE (the codes are not isomorphic).")
    print("  'gross relabeled': BLISS correctly detects the relabeling as a DUPLICATE.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="run the built-in demonstration")
    ap.add_argument("--x", help="new code as 'module:func' (or file.py:func) returning (Hx,Hz)")
    ap.add_argument("--archive", nargs="*", default=[],
                    help="archive codes, each 'module:func'")
    ap.add_argument("--batch", nargs="*", default=[],
                    help="deduplicate this whole list of 'module:func' codes")
    args = ap.parse_args(argv)

    if args.demo:
        return demo()

    if args.batch:
        codes = [(spec, *_load(spec)) for spec in args.batch]
        uniques, groups = dedup.unique_representatives(codes)
        print(f"{len(codes)} codes -> {len(uniques)} unique up to Tanner isomorphism\n")
        for rep in uniques:
            dups = [d for d in groups[rep] if d != rep]
            extra = f"   (duplicates: {', '.join(dups)})" if dups else ""
            print(f"  representative: {rep}{extra}")
        return 0

    if not args.x:
        ap.error("provide --x SPEC (with optional --archive ...), or --batch ..., or --demo")

    x = _load(args.x)
    archive = [(spec, *_load(spec)) for spec in args.archive]
    match = dedup.find_duplicate(x, archive)
    if match:
        print(f"DUPLICATE: x ('{args.x}') is Tanner-isomorphic to archived code '{match}'")
    else:
        print(f"UNIQUE: x ('{args.x}') is not isomorphic to any of the "
              f"{len(archive)} archived codes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
