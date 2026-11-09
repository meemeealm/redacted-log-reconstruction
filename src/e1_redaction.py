#!/usr/bin/env python
"""E1: what fraction of true parent-child links has no surviving shared indexed token?

Claim 1 only: "no surviving shared indexed token". This does not say a link cannot be recovered by
other means. The CSV also splits the reasons: child has no tokens, parent has no tokens, or both have
tokens but they are disjoint. The plot shows the 8 token classes that most often carry a shared token.
"""
from __future__ import annotations

import argparse
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import (CHILD_KINDS, DEFAULT_HUB_THRESHOLD, KIND_NAMES, add_common_args, child_rows,
                    load_data, print_resources, seed_everything)

TOP_CLASSES_IN_PLOT = 8


def plot(by_class: pd.DataFrame, summary: pd.DataFrame, out) -> None:
    allk = by_class[by_class["child_kind"] == "all"]
    classes = list(allk.nlargest(TOP_CLASSES_IN_PLOT, "frac_links_class_shared")["token_class"])
    kinds = [KIND_NAMES[k] for k in CHILD_KINDS]
    cats = classes + ["(no shared token)"]
    x = np.arange(len(cats))
    w = 0.8 / len(kinds)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, kn in enumerate(kinds):
        sub = by_class[by_class["child_kind"] == kn].set_index("token_class")
        vals = [float(sub.loc[c, "frac_links_class_shared"]) if c in sub.index else 0.0 for c in classes]
        vals.append(float(summary.loc[summary["child_kind"] == kn, "frac_no_shared_token"].iloc[0]))
        ax.bar(x + (i - (len(kinds) - 1) / 2) * w, vals, w, label=kn)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=25, ha="right")
    ax.set_ylabel("fraction of true links")
    ax.set_title(f"E1: top {TOP_CLASSES_IN_PLOT} token classes carrying a shared parent-child token")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hub-threshold", type=int, default=DEFAULT_HUB_THRESHOLD)
    ap.add_argument("--chunk", type=int, default=20000, help="pairs per sparse chunk")
    add_common_args(ap)
    args = ap.parse_args()
    t0 = time.time()
    seed_everything(args.seed)
    data = load_data(args.sample)
    paths = data.paths
    paths.make_dirs()
    rows, X, tokens = data.rows, data.X, data.tokens
    kind = rows["kind"].to_numpy()
    parent = rows["parent"].to_numpy()
    kids = child_rows(rows)
    if kids.size == 0:
        sys.exit("ERROR: no parent-child pairs found (check audit.csv).")

    classes = sorted(tokens["cls"].unique())
    cls_code = pd.Categorical(tokens["cls"], categories=classes).codes.astype(np.int32)
    n_tok, n_cls = len(tokens), len(classes)
    C = sp.csr_matrix((np.ones(n_tok, np.float32), (np.arange(n_tok), cls_code)), shape=(n_tok, n_cls))
    nonhub = (tokens["df"].to_numpy() <= args.hub_threshold).astype(np.float32)
    C_nh = (sp.diags(nonhub, format="csr") @ C).tocsr()

    n_pairs = kids.size
    by_cls = np.zeros((n_pairs, n_cls), np.int32)
    by_cls_nh = np.zeros((n_pairs, n_cls), np.int32)
    for s in range(0, n_pairs, args.chunk):
        e = min(s + args.chunk, n_pairs)
        c = kids[s:e]
        P = X[c].multiply(X[parent[c]]).tocsr()          # shared tokens, pairs x tokens
        by_cls[s:e] = np.asarray((P @ C).todense(), dtype=np.int32)
        by_cls_nh[s:e] = np.asarray((P @ C_nh).todense(), dtype=np.int32)
        del P

    total = by_cls.sum(1)
    total_nh = by_cls_nh.sum(1)
    nnz_row = np.diff(X.indptr)
    n_child_tok = nnz_row[kids]
    n_par_tok = nnz_row[parent[kids]]
    ckind = kind[kids]
    groups = [(KIND_NAMES[k], ckind == k) for k in CHILD_KINDS] + [("all", np.ones(n_pairs, bool))]

    summary, per_class = [], []
    for name, m in groups:
        n = int(m.sum())
        if n == 0:
            continue
        no_sh = m & (total == 0)
        summary.append({
            "child_kind": name, "n_links": n,
            "n_no_shared_token": int(no_sh.sum()),
            "frac_no_shared_token": no_sh.sum() / n,
            "n_no_shared_nonhub_token": int((m & (total_nh == 0)).sum()),
            "frac_no_shared_nonhub_token": (m & (total_nh == 0)).sum() / n,
            "frac_shared_hub_only": (m & (total > 0) & (total_nh == 0)).sum() / n,
            "frac_child_no_tokens": (m & (n_child_tok == 0)).sum() / n,
            "frac_parent_no_tokens": (m & (n_par_tok == 0)).sum() / n,
            "frac_both_have_tokens_but_disjoint": (m & (n_child_tok > 0) & (n_par_tok > 0) & (total == 0)).sum() / n,
            "mean_shared_tokens": float(total[m].mean()),
        })
        n_classes_shared = (by_cls[m] > 0).sum(1)
        tot_inst = max(int(total[m].sum()), 1)
        for j, cls in enumerate(classes):
            has = by_cls[m, j] > 0
            per_class.append({
                "child_kind": name, "token_class": cls, "n_links": n,
                "n_links_class_shared": int(has.sum()),
                "frac_links_class_shared": has.sum() / n,
                "frac_links_class_shared_nonhub": (by_cls_nh[m, j] > 0).sum() / n,
                "frac_links_sole_carrier": (has & (n_classes_shared == 1)).sum() / n,
                "share_of_shared_token_instances": int(by_cls[m, j].sum()) / tot_inst,
            })

    sdf, cdf = pd.DataFrame(summary), pd.DataFrame(per_class)
    sdf.to_csv(paths.tables / "e1_summary.csv", index=False)
    cdf.to_csv(paths.tables / "e1_by_class.csv", index=False)
    plot(cdf, sdf, paths.figures / "e1_by_class.png")

    print("E1 headline: fraction of true links with NO surviving shared indexed token")
    for _, r in sdf.iterrows():
        print(f"  {r['child_kind']:>15}: {100 * r['frac_no_shared_token']:.1f}% of {int(r['n_links']):,} links "
              f"({100 * r['frac_child_no_tokens']:.1f}% child has no tokens; "
              f"{100 * r['frac_both_have_tokens_but_disjoint']:.1f}% both have tokens but disjoint)")
    print_resources(t0, "e1_redaction")


if __name__ == "__main__":
    main()