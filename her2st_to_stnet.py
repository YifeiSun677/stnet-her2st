#!/usr/bin/env python3
"""
Convert the her2st (Andersson et al. 2021) dataset into the raw layout that
bryanhe/ST-Net's `stnet prepare spatial` expects.

her2st layout                          ST-Net layout
-------------                          -------------
data/ST-cnts/A1.tsv.gz                 RAW/<subtype>/A/A_1.tsv.gz
data/ST-imgs/A/A1/HE_*.jpg             RAW/<subtype>/A/A_1.jpg
data/ST-spotfiles/A1_selection.tsv     RAW/<subtype>/A/A_1.spots.txt
data/ST-pat/lbl/A1_labeled_*.tsv       RAW/<subtype>/A/A_1_Coords.tsv

Usage:
    python her2st_to_stnet.py \
        --her2st /Users/yifei/Documents/science/her2st/data \
        --dest   /Users/yifei/Documents/science/stnet-data/raw \
        --link                      # symlink images instead of copying
"""
import argparse
import glob
import gzip
import os
import pathlib
import re
import shutil
import sys

import numpy as np
import pandas as pd

# Pathologist annotations counted as tumour. ST-Net stores a single boolean per
# spot, so everything else (immune infiltrate, connective tissue, adipose
# tissue, breast glands, undetermined) becomes False.
TUMOR_LABELS = {"invasive cancer", "cancer in situ"}

SECTION_RE = re.compile(r"^([A-Z])(\d+)$")


def find_sections(her2st):
    """Sections that have BOTH a count matrix and a spot-selection file."""
    cnts, spots = {}, {}
    for p in glob.glob(os.path.join(her2st, "ST-cnts", "*.tsv*")):
        base = os.path.basename(p).split(".")[0]
        if SECTION_RE.match(base):
            cnts[base] = p
    for p in glob.glob(os.path.join(her2st, "ST-spotfiles", "*_selection.tsv")):
        base = os.path.basename(p).split("_")[0]
        if SECTION_RE.match(base):
            spots[base] = p
    both = sorted(set(cnts) & set(spots))
    for s in sorted(set(cnts) ^ set(spots)):
        print(f"  [skip] {s}: has counts={s in cnts}, has spotfile={s in spots}")
    return [(s, cnts[s], spots[s]) for s in both]


def find_image(her2st, section):
    """her2st nests images as ST-imgs/<patient letter>/<section>/<file>.jpg"""
    patient = SECTION_RE.match(section).group(1)
    hits = sorted(glob.glob(os.path.join(her2st, "ST-imgs", patient, section, "*.jpg")))
    if not hits:
        hits = sorted(glob.glob(os.path.join(her2st, "ST-imgs", patient, section + "*.jpg")))
    return hits[0] if hits else None


def load_counts(path):
    """Return a spot x gene DataFrame indexed by 'XxY' spot ids."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        df = pd.read_csv(f, sep="\t", index_col=0)

    spot_like = re.compile(r"^\d+x\d+$")

    def frac_spot_like(values):
        values = [str(v) for v in values]
        return np.mean([bool(spot_like.match(v)) for v in values]) if values else 0.0

    # Guard against a gene x spot orientation.
    if frac_spot_like(df.columns) > 0.9 and frac_spot_like(df.index) < 0.5:
        df = df.T
    if frac_spot_like(df.index) < 0.9:
        raise ValueError(f"{path}: index does not look like 'XxY' spot ids "
                         f"(first few: {list(df.index[:3])})")
    df.index = df.index.astype(str)
    return df


def load_labels(her2st, section):
    """Map (x, y) -> 'tumor'/'non'. Returns None if the section is unannotated."""
    path = os.path.join(her2st, "ST-pat", "lbl", f"{section}_labeled_coordinates.tsv")
    if not os.path.isfile(path):
        return None
    lbl = pd.read_csv(path, sep="\t")
    lbl = lbl.dropna(subset=["x", "y", "label"])
    out = {}
    for _, row in lbl.iterrows():
        key = (int(round(float(row["x"]))), int(round(float(row["y"]))))
        out[key] = "tumor" if str(row["label"]).strip().lower() in TUMOR_LABELS else "non"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--her2st", required=True, help="her2st 'data' directory")
    ap.add_argument("--dest", required=True, help="ST-Net SPATIAL_RAW_ROOT")
    ap.add_argument("--subtype", default="her2", help="single subtype folder name")
    ap.add_argument("--link", action="store_true",
                    help="symlink the JPEGs instead of copying (saves ~10 GB)")
    args = ap.parse_args()

    sections = find_sections(args.her2st)
    if not sections:
        sys.exit(f"No sections found under {args.her2st}. "
                 "Expected ST-cnts/ and ST-spotfiles/ subdirectories.")

    unannotated, summary = [], []

    for section_id, cnt_path, spot_path in sections:
        patient, section = SECTION_RE.match(section_id).groups()
        out_dir = pathlib.Path(args.dest) / args.subtype / patient
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = out_dir / f"{patient}_{section}"

        counts = load_counts(cnt_path)

        spots = pd.read_csv(spot_path, sep="\t")
        if "selected" in spots.columns:
            spots = spots[spots["selected"] == 1]
        spots = spots.dropna(subset=["x", "y", "pixel_x", "pixel_y"])
        spots["x"] = spots["x"].round().astype(int)
        spots["y"] = spots["y"].round().astype(int)
        spots["key"] = spots["x"].astype(str) + "x" + spots["y"].astype(str)

        # ST-Net looks up every selected spot in the count table and in the
        # tumour table, and crashes / drops the spot if either is missing.
        # Intersect up front so the three files are exactly consistent.
        keep = spots["key"].isin(counts.index)
        n_dropped = int((~keep).sum())
        spots = spots[keep]
        counts = counts.loc[spots["key"].values]

        labels = load_labels(args.her2st, section_id)
        if labels is None:
            unannotated.append(section_id)

        coords = pd.DataFrame({
            "spot": spots["key"].values,
            "x": spots["x"].values,
            "y": spots["y"].values,
            "unused": 0,
            "label": [
                (labels.get((x, y), "non") if labels is not None else "unannotated")
                for x, y in zip(spots["x"], spots["y"])
            ],
        })

        counts.index.name = "spot"
        counts.to_csv(str(stem) + ".tsv.gz", sep="\t", index=True, compression="gzip")
        spots.drop(columns=["key"]).to_csv(str(stem) + ".spots.txt", sep="\t", index=False)
        coords.to_csv(str(stem) + "_Coords.tsv", sep="\t", index=False)

        img = find_image(args.her2st, section_id)
        if img is None:
            print(f"  [warn] {section_id}: no JPEG found; "
                  "prepare will not see this section")
        else:
            target = str(stem) + ".jpg"
            if not os.path.exists(target):
                if args.link:
                    os.symlink(os.path.abspath(img), target)
                else:
                    shutil.copy2(img, target)

        n_tumor = int((coords["label"] == "tumor").sum())
        summary.append((section_id, len(spots), counts.shape[1], n_tumor, n_dropped))
        print(f"  {section_id} -> {patient}_{section}: {len(spots):5d} spots, "
              f"{counts.shape[1]:6d} genes, {n_tumor:5d} tumour, "
              f"{n_dropped} dropped (no counts)")

    total_spots = sum(s[1] for s in summary)
    print(f"\n{len(summary)} sections, {total_spots} spots -> {args.dest}")
    if unannotated:
        print(f"\n[!] {len(unannotated)} sections have no pathologist annotation and "
              f"were written with tumour=False for every spot:\n    "
              + " ".join(unannotated)
              + "\n    Gene-expression training is unaffected, but do NOT use "
                "--tumor / gene_filter='tumor' on these.")


if __name__ == "__main__":
    main()
