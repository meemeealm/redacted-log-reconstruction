#!/usr/bin/env python
"""E5: fan-out audit of the parent-child graph.

1. Static fan-out per parent, k_i = number of children of payload i (true graph, all links).
   Anomaly flags: percentile rule (k > the q-th percentile of k) and z-score rule (z > z_thr).
2. Global distribution of fan-out (log-log frequency and CCDF) for tail risks.
3. Homogeneity of each group, structurally: kind mix (recovered_text vs response) and the mix of token
   classes across its children (number of distinct classes, Shannon entropy), by fan-out bucket and for
   flagged vs unflagged parents. No tag or text content is used.
4. Does the fan-out picture survive redaction? Compares fan-out in the true graph with the reconstructed
   graph (from e4_edges.csv, test families only): rank correlation, top-10 overlap, and how well flags
   transfer, for all edges and for token-based edges only. Order-only guesses can create false hubs.

Run e4_graph.py first. Outputs contain row IDs, kinds, token class counts and counts only.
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
from scipy.stats import spearmanr

from common import (KIND_NAMES, add_common_args, child_rows, load_data, print_resources, require_file,
                    seed_everything)

BINS = [0, 1, 2, 5, 10, 50, np.inf]
BIN_LABELS = ["1", "2", "3-5", "6-10", "11-50", ">50"]


def ccdf(values: np.ndarray):
    """(sorted unique values, P(K >= value))."""
    v = np.sort(values)
    uniq = np.unique(v)
    return uniq, 1.0 - np.searchsorted(v, uniq, side="left") / v.size


def rule_thresholds(k: np.ndarray, pct_q: float, z_thr: float) -> tuple[float, float]:
    """Absolute fan-out thresholds from a reference graph: percentile rule and z-score rule."""
    sd = float(k.std())
    return float(np.percentile(k, pct_q)), (float(k.mean()) + z_thr * sd) if sd > 0 else float("inf")


def group_stats(mask: np.ndarray, name: str, k, n_classes, entropy, mixed, no_tok, total_children) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"group": name, "n_parents": 0}
    return {"group": name, "n_parents": n, "share_of_children": float(k[mask].sum() / total_children),
            "mean_fan_out": float(k[mask].mean()), "mean_distinct_token_classes": float(n_classes[mask].mean()),
            "mean_class_entropy_bits": float(entropy[mask].mean()), "share_mixed_kinds": float(mixed[mask].mean()),
            "share_no_tokens": float(no_tok[mask].mean())}


def survival_table(edges: pd.DataFrame, pct_q: float, z_thr: float) -> pd.DataFrame:
    """True vs reconstructed fan-out on the test families.

    Rules: `percentile` and `z_score` use thresholds from the TRUE test graph; `percentile_relative` flags the
    top percentile of each graph by its own fan-out, so no true-graph threshold is applied to a differently
    shaped reconstruction. Edge sets: all edges, token-based edges only, and (if present) confident edges only.
    """
    t = edges.groupby("true_parent_id").size()
    thr = dict(zip(("percentile", "z_score"), rule_thresholds(t.to_numpy().astype(float), pct_q, z_thr)))
    variants = {"all_edges": edges, "token_based_only": edges[edges["edge_type_name"] != "order_only"]}
    if "confident" in edges.columns:
        variants["confident_only"] = edges[edges["confident"].astype(bool)]
    recs = []
    for vname, e in variants.items():
        p = e.groupby("pred_parent_id").size()
        universe = t.index.union(p.index)
        tt = t.reindex(universe).fillna(0).to_numpy()
        pp = p.reindex(universe).fillna(0).to_numpy()
        has = tt > 0
        rho = np.nan
        if has.sum() > 2 and len(np.unique(tt[has])) > 1 and len(np.unique(pp[has])) > 1:
            rho = float(spearmanr(tt[has], pp[has]).correlation)
        n_top = min(10, len(t))
        top_t = set(t.sort_values(ascending=False, kind="stable").index[:n_top])
        top_p = set(p.sort_values(ascending=False, kind="stable").index[:n_top]) if len(p) else set()
        pos = pp[pp > 0]
        rules = [(rule, th, th) for rule, th in thr.items()]
        rules.append(("percentile_relative", thr["percentile"],
                      float(np.percentile(pos, pct_q)) if pos.size else float("inf")))
        for rule, th_t, th_p in rules:
            ft, fp = tt > th_t, pp > th_p
            both = int((ft & fp).sum())
            recs.append({"edge_set": vname, "rule": rule, "threshold_fan_out": th_t, "threshold_pred": th_p,
                         "n_true_flagged": int(ft.sum()), "n_pred_flagged": int(fp.sum()),
                         "flag_precision": both / fp.sum() if fp.sum() else np.nan,
                         "flag_recall": both / ft.sum() if ft.sum() else np.nan,
                         "n_false_hubs": int((fp & ~ft).sum()),
                         "spearman_true_vs_pred": rho,
                         "top10_overlap": len(top_t & top_p) / n_top if n_top else np.nan,
                         "max_true": int(tt.max()), "max_pred": int(pp.max()),
                         "n_children_in_edge_set": len(e)})
    return pd.DataFrame(recs)


def plot(k, thr_pct, thr_z, edges, by_bucket, out) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    # (a) global frequency distribution of fan-out, log-log
    ax = axes[0, 0]
    vals, cnts = np.unique(k, return_counts=True)
    ax.scatter(vals, cnts, s=18)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axvline(thr_pct, color="tab:red", ls="--", label=f"percentile flag (> {thr_pct:.0f})")
    if np.isfinite(thr_z):
        ax.axvline(thr_z, color="tab:purple", ls=":", label=f"z-score flag (> {thr_z:.1f})")
    ax.set_xlabel("fan-out k (children per parent)"); ax.set_ylabel("number of parents")
    ax.set_title("(a) Global fan-out distribution (true graph)"); ax.legend(fontsize=8)
    # (b) CCDF: true all, true test, reconstructed
    ax = axes[0, 1]
    v, c = ccdf(k.astype(float)); ax.step(v, c, where="post", label="true graph, all families")
    if edges is not None:
        t = edges.groupby("true_parent_id").size().to_numpy().astype(float)
        v, c = ccdf(t); ax.step(v, c, where="post", label="true, test families")
        for lab, e in (("reconstructed, all edges", edges),
                       ("reconstructed, token-based only", edges[edges["edge_type_name"] != "order_only"])):
            p = e.groupby("pred_parent_id").size().to_numpy().astype(float)
            if p.size:
                v, c = ccdf(p); ax.step(v, c, where="post", label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("fan-out k"); ax.set_ylabel("P(K >= k)")
    ax.set_title("(b) Tail (CCDF): does the tail survive reconstruction?"); ax.legend(fontsize=8)
    # (c) true vs reconstructed fan-out per true parent
    ax = axes[1, 0]
    if edges is not None:
        t = edges.groupby("true_parent_id").size()
        p = edges.groupby("pred_parent_id").size().reindex(t.index).fillna(0)
        rng = np.random.default_rng(0)
        ax.scatter(t.to_numpy() * np.exp(rng.normal(0, 0.04, t.size)), p.to_numpy() + 0.5, s=10, alpha=0.4)
        top = max(t.max(), p.max() + 0.5)
        ax.plot([0.8, top], [0.8, top], color="grey", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("true fan-out (test families)"); ax.set_ylabel("reconstructed fan-out + 0.5")
        ax.set_title("(c) True vs reconstructed fan-out (all edges)")
    else:
        ax.set_axis_off()
    # (d) homogeneity by fan-out bucket
    ax = axes[1, 1]
    b = by_bucket[by_bucket["group"].isin(BIN_LABELS)]
    ax.bar(b["group"], b["mean_distinct_token_classes"], color="tab:blue")
    ax.set_xlabel("fan-out bucket"); ax.set_ylabel("mean distinct token classes in group", color="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(b["group"], b["share_mixed_kinds"], color="tab:orange", marker="o")
    ax2.set_ylabel("share of groups mixing both child kinds", color="tab:orange"); ax2.set_ylim(0, 1)
    ax.set_title("(d) Group homogeneity vs fan-out (structural)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pct", type=float, default=99.0, help="percentile flag: fan-out above this percentile")
    ap.add_argument("--z", type=float, default=3.0, help="z-score flag: z above this value")
    ap.add_argument("--top-n", type=int, default=25, help="flagged parents written to the console")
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
    id_str = rows["id_str"].to_numpy()

    kids = child_rows(rows)
    if kids.size == 0:
        sys.exit("ERROR: no parent-child links found (check audit.csv).")
    par_rows, inv = np.unique(parent[kids], return_inverse=True)
    inv = inv.ravel()
    P = par_rows.size
    k = np.bincount(inv).astype(np.int64)                        # fan-out per parent with >= 1 child
    n_rt = np.bincount(inv, weights=(kind[kids] == 1).astype(float), minlength=P)
    n_rs = np.bincount(inv, weights=(kind[kids] == 2).astype(float), minlength=P)
    mixed = (n_rt > 0) & (n_rs > 0)

    thr_pct, thr_z = rule_thresholds(k.astype(float), args.pct, args.z)
    z = (k - k.mean()) / max(float(k.std()), 1e-12)
    pctile = np.searchsorted(np.sort(k), k, side="right") / P * 100
    flag_pct, flag_z = k > thr_pct, z > args.z

    # structural homogeneity: token-class mix across each parent's children
    classes = sorted(tokens["cls"].unique())
    code = pd.Categorical(tokens["cls"], categories=classes).codes.astype(np.int32)
    C = sp.csr_matrix((np.ones(len(tokens), np.float32), (np.arange(len(tokens)), code)),
                      shape=(len(tokens), len(classes)))
    XC = (X[kids] @ C).tocsr()
    M = sp.csr_matrix((np.ones(kids.size, np.float32), (inv, np.arange(kids.size))), shape=(P, kids.size))
    G = (M @ XC).toarray()
    tot = G.sum(axis=1)
    n_classes = (G > 0).sum(axis=1)
    prob = G / np.where(tot > 0, tot, 1)[:, None]
    plogp = np.zeros_like(prob)
    pos = prob > 0
    plogp[pos] = prob[pos] * np.log2(prob[pos])
    entropy = -plogp.sum(axis=1) + 0.0                      # + 0.0 avoids printing -0.00
    no_tok = tot == 0

    by_parent = pd.DataFrame({"parent_id": id_str[par_rows], "fan_out": k, "n_recovered_text": n_rt.astype(int),
                              "n_response": n_rs.astype(int), "z_score": z, "percentile": pctile,
                              "flag_percentile": flag_pct, "flag_z": flag_z, "n_token_classes": n_classes,
                              "class_entropy_bits": entropy, "mixed_kinds": mixed})
    by_parent.sort_values("fan_out", ascending=False).to_csv(paths.tables / "e5_fanout_by_parent.csv", index=False)

    n_payload = int((kind == 0).sum())
    order = np.sort(k)[::-1]
    top1 = order[:max(1, int(np.ceil(0.01 * P)))].sum() / k.sum()
    summary = [("n_payloads", n_payload), ("n_parents_with_children", P),
               ("share_payloads_without_children", 1 - P / n_payload if n_payload else np.nan),
               ("mean_fan_out", float(k.mean())), ("median_fan_out", float(np.median(k))),
               ("p90_fan_out", float(np.percentile(k, 90))), ("p99_fan_out", float(np.percentile(k, 99))),
               ("max_fan_out", int(k.max())), ("share_of_children_under_top_1pct_parents", float(top1)),
               (f"threshold_percentile_{args.pct:g}", thr_pct), (f"threshold_z_{args.z:g}_in_children", thr_z),
               ("n_flagged_percentile", int(flag_pct.sum())), ("n_flagged_z", int(flag_z.sum())),
               ("share_of_children_under_flagged_percentile", float(k[flag_pct].sum() / k.sum()))]
    pd.DataFrame(summary, columns=["metric", "value"]).to_csv(paths.tables / "e5_fanout_summary.csv", index=False)

    bucket = pd.cut(k, bins=BINS, labels=BIN_LABELS).astype(str)
    recs = [group_stats(bucket == b, b, k, n_classes, entropy, mixed, no_tok, k.sum()) for b in BIN_LABELS]
    recs.append(group_stats(flag_pct, "flagged (percentile)", k, n_classes, entropy, mixed, no_tok, k.sum()))
    recs.append(group_stats(~flag_pct, "not flagged", k, n_classes, entropy, mixed, no_tok, k.sum()))
    by_bucket = pd.DataFrame(recs)
    by_bucket.to_csv(paths.tables / "e5_fanout_homogeneity.csv", index=False)

    # does the picture survive redaction? (needs e4_graph.py)
    surv_all = {}
    for suffix, fname in (("", "e4_edges.csv"), ("_v2", "e4_edges_v2.csv")):   # baseline, then improved linker
        f = paths.tables / fname
        if suffix == "":
            require_file(f, "python src/e4_graph.py" + (f" --sample {args.sample}" if args.sample else ""))
        elif not f.exists():
            continue
        edges = pd.read_csv(f)
        s_tab = survival_table(edges, args.pct, args.z)
        s_tab.to_csv(paths.tables / f"e5_fanout_survival{suffix}.csv", index=False)
        plot(k, thr_pct, thr_z, edges, by_bucket, paths.figures / f"e5_fanout{suffix}.png")
        surv_all[suffix] = s_tab
    surv = surv_all[""]

    print(f"Fan-out over {P:,} parents ({100 * (1 - P / n_payload):.1f}% of payloads have no children): "
          f"mean {k.mean():.2f}, median {np.median(k):.0f}, p99 {np.percentile(k, 99):.0f}, max {k.max()}; "
          f"top 1% of parents hold {100 * top1:.1f}% of children")
    print(f"Flags: percentile rule (k > {thr_pct:.0f}) flags {int(flag_pct.sum()):,} parents; "
          f"z-score rule (z > {args.z:g}) flags {int(flag_z.sum()):,}")
    top = by_parent.sort_values("fan_out", ascending=False).head(args.top_n)
    print(top[["parent_id", "fan_out", "n_recovered_text", "n_response", "z_score", "n_token_classes",
               "class_entropy_bits"]].round(2).to_string(index=False))
    print("\nFan-out survival, baseline linker (flags thresholded on the true test graph unless rule is relative):")
    print(surv.round(3).to_string(index=False))
    if "_v2" in surv_all:
        print("\nFan-out survival, improved linker (v2):")
        print(surv_all["_v2"].round(3).to_string(index=False))
    print_resources(t0, "e5_fanout")


if __name__ == "__main__":
    main()