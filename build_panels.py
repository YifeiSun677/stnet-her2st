#!/usr/bin/env python3
"""
Build the common gene panels for the ST benchmark.

Outputs (one gene symbol per line, sorted, deterministic):
    panels/panel_train.txt    785-HVG  UNION  PAM50   -> training targets
    panels/panel_hvg.txt      the 785 HVG list        -> evaluation subset
    panels/panel_marker.txt   PAM50 genes expressed in >= MIN_SPOTS spots
    panels/panel_provenance.json   counts, sources, dropped/missing symbols

Sources
-------
785 HVG : data/her_hvg_cut_1000.npy from biomed-AI/Hist2ST (Zeng et al. 2022).
          Reused unmodified by Wang et al. 2025, GHIST and HGGEP.
PAM50   : Parker et al., J Clin Oncol 2009;27(8):1160-1167.

Usage
-----
    python build_panels.py \
        --hvg  /path/to/Hist2ST/data/her_hvg_cut_1000.npy \
        --cnts /Users/yifei/Documents/science/her2st/data/ST-cnts \
        --out  panels
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

# Parker et al. 2009, current HGNC symbols.
PAM50 = [
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1",
    "CDC20", "CDC6", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2",
    "ESR1", "EXO1", "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7", "KIF2C",
    "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK", "MIA", "MKI67",
    "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "NDC80", "NUF2", "ORC6",
    "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B",
    "TYMS", "UBE2C", "UBE2T",
]

# her2st was annotated against an older build; a few PAM50 genes may appear
# under legacy symbols. Modern symbol -> legacy symbols to try, in order.
ALIASES = {
    "NDC80": ["KNTC2"],
    "NUF2": ["CDCA1"],
    "ORC6": ["ORC6L"],
    "UBE2T": ["HSPC150"],
    "CEP55": ["C10orf3", "FLJ10540"],
    "TMEM45B": ["FLJ20035"],
    "ACTR3B": ["ARPM1"],
    "GPR160": ["GPCR1"],
    "MELK": ["KIAA0175"],
    "ANLN": ["Scraps"],
    "BLVRA": ["BLVR"],
    "SLC39A6": ["LIV1", "LIV-1"],
    "PHGDH": ["PGDH3", "3PGDH"],
    "MIA": ["MIA1"],
}

MIN_SPOTS = 1000  # Wang et al. 2025 threshold for marker-gene evaluability


def load_counts(cnts_dir):
    """Return (spots_expressing: Series indexed by gene, n_spots_total, n_sections)."""
    paths = sorted(
        glob.glob(os.path.join(cnts_dir, "*.tsv"))
        + glob.glob(os.path.join(cnts_dir, "*.tsv.gz"))
    )
    if not paths:
        sys.exit(f"No count files found in {cnts_dir}")

    nonzero = None
    n_spots = 0
    for p in paths:
        df = pd.read_csv(p, sep="\t", index_col=0)
        n_spots += df.shape[0]
        hits = (df > 0).sum(axis=0)
        nonzero = hits if nonzero is None else nonzero.add(hits, fill_value=0)
    return nonzero.astype(int), n_spots, len(paths)


def resolve(symbol, available):
    """Map a PAM50 symbol onto her2st's gene space, trying legacy aliases."""
    if symbol in available:
        return symbol, None
    for alt in ALIASES.get(symbol, []):
        if alt in available:
            return alt, alt
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hvg", required=True, help="her_hvg_cut_1000.npy from Hist2ST")
    ap.add_argument("--cnts", required=True, help="her2st data/ST-cnts directory")
    ap.add_argument("--out", default="panels")
    ap.add_argument("--min-spots", type=int, default=MIN_SPOTS)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    hvg = [str(g) for g in np.load(args.hvg, allow_pickle=True)]
    print(f"HVG list: {len(hvg)} genes from {args.hvg}")

    spots_expressing, n_spots, n_sections = load_counts(args.cnts)
    available = set(spots_expressing.index)
    print(f"her2st: {n_sections} sections, {n_spots} spots, {len(available)} genes")

    # --- HVG genes actually present in the count matrix ---
    hvg_present = [g for g in hvg if g in available]
    hvg_missing = [g for g in hvg if g not in available]

    # --- PAM50 resolved onto her2st's symbol space ---
    pam50_resolved, pam50_renamed, pam50_missing = [], {}, []
    for g in PAM50:
        hit, alias = resolve(g, available)
        if hit is None:
            pam50_missing.append(g)
        else:
            pam50_resolved.append(hit)
            if alias:
                pam50_renamed[g] = alias

    # --- training panel: union, sorted so column order is fixed everywhere ---
    panel_train = sorted(set(hvg_present) | set(pam50_resolved))

    # --- marker panel: PAM50 genes dense enough to evaluate ---
    panel_marker = sorted(
        g for g in pam50_resolved if spots_expressing[g] >= args.min_spots
    )
    marker_dropped = {
        g: int(spots_expressing[g])
        for g in sorted(pam50_resolved)
        if spots_expressing[g] < args.min_spots
    }

    def write(name, genes):
        path = os.path.join(args.out, name)
        with open(path, "w") as fh:
            fh.write("\n".join(genes) + "\n")
        print(f"  {path}: {len(genes)} genes")

    print("Writing panels:")
    write("panel_train.txt", panel_train)
    write("panel_hvg.txt", hvg_present)
    write("panel_marker.txt", panel_marker)

    provenance = {
        "hvg_source": os.path.basename(args.hvg),
        "hvg_reference": "Zeng et al. 2022 (Hist2ST); reused by Wang et al. 2025, GHIST, HGGEP",
        "pam50_reference": "Parker et al., J Clin Oncol 2009;27(8):1160-1167",
        "her2st_sections": n_sections,
        "her2st_spots": n_spots,
        "n_train": len(panel_train),
        "n_hvg": len(hvg_present),
        "n_marker": len(panel_marker),
        "min_spots_threshold": args.min_spots,
        "hvg_missing_from_counts": hvg_missing,
        "pam50_missing_from_counts": pam50_missing,
        "pam50_alias_substitutions": pam50_renamed,
        "pam50_overlap_with_hvg": sorted(set(hvg_present) & set(pam50_resolved)),
        "pam50_dropped_below_threshold": marker_dropped,
        "pam50_spot_coverage": {
            g: int(spots_expressing[g]) for g in sorted(pam50_resolved)
        },
    }
    with open(os.path.join(args.out, "panel_provenance.json"), "w") as fh:
        json.dump(provenance, fh, indent=2)

    print(
        f"\nTrain {len(panel_train)} = HVG {len(hvg_present)} "
        f"+ PAM50 {len(pam50_resolved)} - overlap "
        f"{len(set(hvg_present) & set(pam50_resolved))}"
    )
    if pam50_missing:
        print(f"PAM50 absent from her2st: {', '.join(pam50_missing)}")


if __name__ == "__main__":
    main()
