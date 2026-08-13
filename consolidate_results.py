#!/usr/bin/env python3
"""
Merge the per-patient LOPO prediction files into one analysis-ready result
file, with gene names attached.

    python consolidate_results.py \
        --pred  /workspace/ST-Net/output/densenet121_224/top_250 \
        --patch /workspace/stnet-data/patch \
        --out   /workspace/results/stnet_top250/pooled.npz

Everything downstream -- CCC, R^2, Moran's I, gene-gene correlation, tumour vs
non-tumour classification -- can be computed from this one file, so you never
have to re-derive the column-to-gene mapping again.

Keys written:
    predictions  (n_spots, n_genes)  model output, in the training space
    counts       (n_spots, n_genes)  ground truth, same space
    genes        (n_genes,)          gene symbols, aligned to the columns
    patient      (n_spots,)          held-out patient each spot came from
    section      (n_spots,)          section id
    coord        (n_spots, 2)        array coordinates -- use for Moran's I
    pixel        (n_spots, 2)        pixel coordinates in the slide
    tumor        (n_spots,)          pathologist label, boolean

Caveat carried by `tumor`: only 8 of the 36 her2st sections are annotated
(A1 B1 C1 D1 E1 F1 G2 H1). Spots in the other 28 are written False by the
converter so ST-Net would not discard them, NOT because they are normal.
Filter on `section` before using this field.
"""
import argparse
import glob
import os
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="directory holding *_cv.npz")
    ap.add_argument("--patch", required=True, help="SPATIAL_PROCESSED_ROOT")
    ap.add_argument("--out", required=True, help="output .npz path")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.pred, "*_cv.npz")))
    if not files:
        raise SystemExit("no *_cv.npz under %s" % args.pred)

    fields = ["predictions", "counts", "coord", "pixel", "tumor",
              "patient", "section"]
    stack = {k: [] for k in fields}

    for f in files:
        d = np.load(f, allow_pickle=True)
        n = d["counts"].shape[0]
        for k in fields:
            if k not in d:
                print("  [warn] %s missing from %s" % (k, os.path.basename(f)))
                stack[k].append(np.full(n, np.nan))
                continue
            v = d[k]
            # patient/section may be stored as a scalar or a length-1 array
            if v.ndim == 0 or (v.ndim == 1 and v.shape[0] != n):
                v = np.repeat(np.asarray(v).ravel()[0], n)
            stack[k].append(v)
        print("  %-12s %5d spots" % (os.path.basename(f), n))

    merged = {k: np.concatenate(v) for k, v in stack.items()}
    n_spots, n_genes = merged["predictions"].shape

    # --- recover gene names -------------------------------------------------
    genes = [str(g) for g in pickle.load(
        open(os.path.join(args.patch, "gene.pkl"), "rb"))]
    mean = np.load(os.path.join(args.patch, "mean_expression.npy"))
    if n_genes == len(genes):
        names = genes
    else:
        # gene_filter is applied as a boolean mask, which preserves the
        # original alphabetical order -- so sort the selected indices
        keep = sorted(np.argsort(mean)[::-1][:n_genes])
        names = [genes[i] for i in keep]
    if len(names) != n_genes:
        raise SystemExit("could not map %d columns to gene names" % n_genes)
    merged["genes"] = np.array(names)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **merged)

    size = os.path.getsize(args.out) / 1e6
    print("\nwrote %s  (%.1f MB)" % (args.out, size))
    print("  %d spots x %d genes, %d patients, %d sections"
          % (n_spots, n_genes,
             len(np.unique(merged["patient"])),
             len(np.unique(merged["section"]))))

    tum = merged["tumor"]
    if tum.dtype != object and not np.isnan(np.asarray(tum, float)).all():
        t = np.asarray(tum).astype(bool)
        print("  tumour-labelled spots: %d of %d (annotated sections only)"
              % (t.sum(), t.size))

    print("\nload it with:")
    print("    d = np.load('%s', allow_pickle=True)" % args.out)
    print("    P, C, genes = d['predictions'], d['counts'], d['genes']")


if __name__ == "__main__":
    main()
