#!/usr/bin/env python3
"""
Compute correlations from a finished ST-Net LOPO run.

    python compute_pcc.py \
        --pred  /workspace/ST-Net/output/densenet121_224/top_250 \
        --patch /workspace/stnet-data/patch \
        --panels /workspace/panels \
        --out   /workspace/results/stnet_top250

Predictions are pooled across all held-out patients into one matrix, so every
spot is scored by a model that never saw its patient. Two correlation
definitions are reported, because the literature uses both and they are not
interchangeable:

  per-gene  one r per gene, across all spots  -- "is this gene's spatial
            pattern predicted?"  This is what most papers headline.
  per-spot  one r per spot, across all genes  -- "is this location's
            expression profile predicted?"

Whichever you headline, use the same one for every model in the benchmark.
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def load_panel(path):
    if not os.path.isfile(path):
        return None
    return {l.strip() for l in open(path) if l.strip()}


def safe_corr(x, y, fn):
    """Correlation is undefined when either side is constant."""
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    try:
        return fn(x, y)[0]
    except Exception:
        return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="directory holding *_cv.npz")
    ap.add_argument("--patch", required=True, help="SPATIAL_PROCESSED_ROOT")
    ap.add_argument("--panels", default=None, help="directory of panel .txt files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-heg", type=int, default=50)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.pred, "*_cv.npz")))
    if not files:
        raise SystemExit("no *_cv.npz under %s" % args.pred)

    P, C, pat = [], [], []
    for f in files:
        d = np.load(f)
        P.append(d["predictions"])
        C.append(d["counts"])
        p = str(d["patient"]) if d["patient"].shape == () else str(d["patient"][0])
        pat.append(np.repeat(p, d["counts"].shape[0]))
    P = np.concatenate(P)
    C = np.concatenate(C)
    pat = np.concatenate(pat)
    print("pooled %d files -> %d spots x %d genes" % (len(files), *P.shape))

    # --- recover which genes those columns are ------------------------------
    genes = [str(g) for g in pickle.load(
        open(os.path.join(args.patch, "gene.pkl"), "rb"))]
    mean = np.load(os.path.join(args.patch, "mean_expression.npy"))

    if P.shape[1] == len(genes):
        names = genes
    else:
        # the dataset applies gene_filter as a boolean mask, which preserves
        # the original (alphabetical) order -- so re-derive the same mask
        keep = sorted(np.argsort(mean)[::-1][:P.shape[1]])
        names = [genes[i] for i in keep]
        mean = mean[keep]
    if len(names) != P.shape[1]:
        raise SystemExit("cannot match %d columns to gene names (got %d)"
                         % (P.shape[1], len(names)))

    # --- per-gene and per-spot correlations ---------------------------------
    per_gene = np.array([safe_corr(P[:, j], C[:, j], pearsonr)
                         for j in range(P.shape[1])])
    per_gene_s = np.array([safe_corr(P[:, j], C[:, j], spearmanr)
                           for j in range(P.shape[1])])
    per_spot = np.array([safe_corr(P[i], C[i], pearsonr)
                         for i in range(P.shape[0])])

    # --- panel membership ---------------------------------------------------
    membership = {}
    if args.panels:
        for key, fn in (("hvg785", "hvg785.txt"),
                        ("marker", "markers_pam50_tierA.txt"),
                        ("pam50", "pam50.txt")):
            s = load_panel(os.path.join(args.panels, fn))
            if s:
                membership[key] = s
    heg = set(np.array(names)[np.argsort(mean)[::-1][:args.n_heg]])
    membership["heg"] = heg

    gdf = pd.DataFrame({
        "gene": names,
        "pearson": per_gene,
        "spearman": per_gene_s,
        "mean_expression": mean,
    })
    for key, s in membership.items():
        gdf["in_" + key] = gdf["gene"].isin(s)
    gdf = gdf.sort_values("pearson", ascending=False)
    gdf.to_csv(os.path.join(args.out, "per_gene.tsv"), sep="\t", index=False)

    pd.DataFrame({"patient": pat, "pearson": per_spot}).to_csv(
        os.path.join(args.out, "per_spot.tsv"), sep="\t", index=False)

    # --- summary ------------------------------------------------------------
    def describe(v):
        v = v[~np.isnan(v)]
        return {"n": int(v.size),
                "median": round(float(np.median(v)), 4),
                "mean": round(float(np.mean(v)), 4),
                "q1": round(float(np.percentile(v, 25)), 4),
                "q3": round(float(np.percentile(v, 75)), 4)}

    summary = {
        "prediction_dir": args.pred,
        "n_spots": int(P.shape[0]),
        "n_genes_trained": int(P.shape[1]),
        "patients": sorted(set(pat.tolist())),
        "per_gene_all": describe(per_gene),
        "per_spot_all": describe(per_spot),
        "panels": {},
    }
    for key, s in membership.items():
        m = gdf["gene"].isin(s).values
        summary["panels"][key] = {
            "n_in_trained_panel": int(m.sum()),
            **({"per_gene": describe(gdf["pearson"].values[m])} if m.sum() else {})
        }

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nper-gene  median %.3f  mean %.3f  (n=%d)"
          % (summary["per_gene_all"]["median"],
             summary["per_gene_all"]["mean"],
             summary["per_gene_all"]["n"]))
    print("per-spot  median %.3f  mean %.3f"
          % (summary["per_spot_all"]["median"], summary["per_spot_all"]["mean"]))
    print("\npanel breakdown (per-gene Pearson):")
    for key, d in summary["panels"].items():
        if "per_gene" in d:
            print("  %-8s n=%-4d median %.3f" %
                  (key, d["n_in_trained_panel"], d["per_gene"]["median"]))
        else:
            print("  %-8s n=0  (no overlap with the trained panel)" % key)

    print("\ntop 15 genes:")
    for _, r in gdf.head(15).iterrows():
        print("  %-12s %.3f" % (r["gene"], r["pearson"]))
    print("\nwrote per_gene.tsv, per_spot.tsv, summary.json to", args.out)


if __name__ == "__main__":
    main()
