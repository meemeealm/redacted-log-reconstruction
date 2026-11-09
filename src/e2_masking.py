#!/usr/bin/env python
"""E2 masking (simplified): which redactions matter? Reruns methods A, B, C with tokens or order removed.

Conditions
  baseline              full token information (hubs excluded, as in e2_recovery.py)
  drop_<class>          remove one token class (default: the top-k classes by share of usable child tokens)
  drop_all_tokens       remove every token: only ID order is left
  shuffle_child_ids     child ID numbers shuffled: tokens only, order withheld
  random_remove_<pct>   each usable child token removed with probability 25/50/75% (several seeds)
  matched_random_<cls>  each usable child token removed with probability equal to the share class <cls>
                        accounts for (per child kind). Compare with drop_<cls>: if dropping the class costs
                        more than the matched random removal, the class matters beyond sheer quantity.

Removal is Bernoulli per token (children carry only ~1-2 tokens, so rounding a fraction would be biased).
Masks are applied on the fly; no sparse matrix is copied. Same train/test split as e2_recovery.py when
--n-eval and --seed match. Does not need e2_recovery.py to have run.
"""
from __future__ import annotations

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CHILD_KINDS, DEFAULT_HUB_THRESHOLD, KIND_NAMES, add_common_args, build_postings,
                    idf_weights, load_data, make_split, print_resources, release, seed_everything,
                    token_ok_mask)
from e2_recovery import (METHOD_A, METHOD_B, METHOD_C, evaluate_children, fit_isotonic, harmonic_table,
                         make_pool)

METHODS3 = (METHOD_A, METHOD_B, METHOD_C)


def usable_class_fractions(X, row_idx: np.ndarray, usable: np.ndarray, cls_arr: np.ndarray,
                           classes: list[str]) -> dict[str, float]:
    """Share of usable (non-hub) token occurrences in the given rows that belongs to each class."""
    if row_idx.size == 0:
        return {c: 0.0 for c in classes}
    idx = np.concatenate([X.indices[X.indptr[r]:X.indptr[r + 1]] for r in row_idx])
    idx = idx[usable[idx]]
    tot = max(int(idx.size), 1)
    cnt = pd.Series(cls_arr[idx]).value_counts()
    return {c: float(cnt.get(c, 0)) / tot for c in classes}


def plot(summary: pd.DataFrame, out) -> None:
    kinds = [KIND_NAMES[k] for k in CHILD_KINDS]
    conds = list(summary["condition"].unique())
    fig, axes = plt.subplots(len(kinds), 1, figsize=(14, 4.4 * len(kinds)), sharex=True)
    x = np.arange(len(conds))
    w = 0.26
    for ax, kn in zip(np.atleast_1d(axes), kinds):
        for i, mth in enumerate(METHODS3):
            sub = summary[(summary["kind"] == kn) & (summary["method"] == mth)].set_index("condition")
            v = np.array([sub.loc[c, "mrr_mean"] if c in sub.index else np.nan for c in conds])
            e = np.array([sub.loc[c, "mrr_std"] if c in sub.index else np.nan for c in conds])
            ax.bar(x + (i - 1) * w, np.nan_to_num(v), w, yerr=np.nan_to_num(e), capsize=2, label=mth)
        ax.set_ylabel("MRR")
        ax.set_title(f"{kn}: MRR under masking (bars = mean, whiskers = SD over seeds)")
    np.atleast_1d(axes)[-1].set_xticks(x)
    np.atleast_1d(axes)[-1].set_xticklabels(conds, rotation=40, ha="right")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def matched_comparison(summ: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Drop-class vs matched random removal of the same fraction of tokens."""
    recs = []
    base = summ[summ["condition"] == "baseline"].set_index(["kind", "method"])["mrr_mean"]
    for cl in classes:
        d = summ[summ["condition"] == f"drop_{cl}"].set_index(["kind", "method"])
        m = summ[summ["condition"] == f"matched_random_{cl}"].set_index(["kind", "method"])
        for key in d.index:
            if key not in m.index or key not in base.index:
                continue
            b, dm, mm = float(base[key]), float(d.loc[key, "mrr_mean"]), float(m.loc[key, "mrr_mean"])
            loss_d, loss_m = b - dm, b - mm
            recs.append({"kind": key[0], "method": key[1], "token_class": cl,
                         "removed_frac": float(d.loc[key, "removed_frac"]),
                         "mrr_baseline": b, "mrr_drop_class": dm, "mrr_matched_random": mm,
                         "mrr_matched_random_std": float(m.loc[key, "mrr_std"]),
                         "loss_drop_class": loss_d, "loss_matched_random": loss_m,
                         "excess_loss": loss_d - loss_m})
    return pd.DataFrame(recs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-eval", type=int, default=5000, help="test children per kind (match e2_recovery.py)")
    ap.add_argument("--hub-threshold", type=int, default=DEFAULT_HUB_THRESHOLD)
    ap.add_argument("--n-seeds", type=int, default=3, help="seeds for random removal conditions")
    ap.add_argument("--top-classes", type=int, default=6, help="test the k classes with the most usable tokens")
    ap.add_argument("--classes", nargs="+", default=None, help="explicit class list (overrides --top-classes)")
    add_common_args(ap)
    args = ap.parse_args()
    t0 = time.time()
    seed_everything(args.seed)
    data = load_data(args.sample)
    paths = data.paths
    paths.make_dirs()
    rows, X, tokens = data.rows, data.X, data.tokens

    id_num = rows["id_num"].to_numpy().astype(np.float64)
    split = make_split(rows, args.n_eval, args.seed)
    pool = make_pool(rows)
    df = tokens["df"].to_numpy()
    cls_arr = tokens["cls"].to_numpy()
    idf = idf_weights(df, len(rows))
    post = build_postings(X, pool.rows)
    H = harmonic_table(len(rows))
    iso = {k: fit_isotonic(rows, split.fit[k], KIND_NAMES[k]) for k in CHILD_KINDS}
    base_ok = token_ok_mask(df, args.hub_threshold)

    # which classes to test: given explicitly, or the most frequent among usable child tokens
    all_classes = sorted(set(cls_arr.tolist()))
    frac_all = {k: usable_class_fractions(X, split.test[k], base_ok, cls_arr, all_classes) for k in CHILD_KINDS}
    if args.classes:
        classes = [c for c in args.classes if c in all_classes]
    else:
        mean_frac = {c: np.mean([frac_all[k][c] for k in CHILD_KINDS]) for c in all_classes}
        classes = sorted(mean_frac, key=mean_frac.get, reverse=True)[:args.top_classes]
    for k in CHILD_KINDS:
        print(f"[{KIND_NAMES[k]}] share of usable child tokens: "
              + ", ".join(f"{c}={100 * frac_all[k][c]:.1f}%" for c in classes))

    conds: list[dict] = [dict(name="baseline", family="baseline", param="", seed=0, ok=base_ok,
                              frac=0.0, rep=0.0, shuffle=False)]
    for cl in classes:
        conds.append(dict(name=f"drop_{cl}", family="drop_class", param=cl, seed=0, ok=base_ok & (cls_arr != cl),
                          frac=0.0, rep={k: frac_all[k][cl] for k in CHILD_KINDS}, shuffle=False))
    conds.append(dict(name="drop_all_tokens", family="drop_all_tokens", param="all", seed=0,
                      ok=np.zeros_like(base_ok), frac=0.0, rep=1.0, shuffle=False))
    conds.append(dict(name="shuffle_child_ids", family="shuffle_ids", param="", seed=args.seed,
                      ok=base_ok, frac=0.0, rep=0.0, shuffle=True))
    for pct in (25, 50, 75):
        for s in range(args.n_seeds):
            conds.append(dict(name=f"random_remove_{pct}", family="random_remove", param=f"{pct}%",
                              seed=args.seed + s, ok=base_ok, frac=pct / 100.0, rep=pct / 100.0, shuffle=False))
    for cl in classes:
        fr = {k: frac_all[k][cl] for k in CHILD_KINDS}
        for s in range(args.n_seeds):
            conds.append(dict(name=f"matched_random_{cl}", family="matched_random", param=cl,
                              seed=args.seed + 100 + s, ok=base_ok, frac=fr, rep=fr, shuffle=False))

    def per_kind(v, k):
        return v[k] if isinstance(v, dict) else v

    recs = []
    for ci, cond in enumerate(conds):
        print(f"[{ci + 1}/{len(conds)}] {cond['name']} seed={cond['seed']}")
        for k in CHILD_KINDS:
            ch = split.test[k]
            if ch.size == 0:
                continue
            ids = id_num[ch]
            if cond["shuffle"]:
                ids = np.random.default_rng(cond["seed"] + 7 + k).permutation(ids)
            rng = np.random.default_rng(cond["seed"] + 1000 * k)
            res = evaluate_children(rows, X, ch, ids, iso[k], pool, post, idf, cond["ok"], H,
                                    per_kind(cond["frac"], k), rng)
            for mth, key in zip(METHODS3, ("A", "B", "C")):
                m = res[key]
                recs.append({"condition": cond["name"], "family": cond["family"], "param": cond["param"],
                             "seed": cond["seed"], "kind": KIND_NAMES[k], "method": mth, "n": int(ch.size),
                             "removed_frac": float(per_kind(cond["rep"], k)),
                             "top1": float(m[:, 0].mean()), "recall10": float(m[:, 1].mean()),
                             "mrr": float(m[:, 2].mean())})
            del res
        release()

    raw = pd.DataFrame(recs)
    raw.to_csv(paths.tables / "e2_masking.csv", index=False)
    summ = (raw.groupby(["condition", "family", "param", "kind", "method"], sort=False)
            .agg(n_runs=("seed", "count"), removed_frac=("removed_frac", "mean"),
                 top1_mean=("top1", "mean"), recall10_mean=("recall10", "mean"),
                 mrr_mean=("mrr", "mean"), mrr_std=("mrr", "std"))
            .reset_index())
    summ.to_csv(paths.tables / "e2_masking_summary.csv", index=False)
    matched = matched_comparison(summ, classes)
    matched.to_csv(paths.tables / "e2_masking_matched.csv", index=False)
    plot(summ, paths.figures / "e2_masking.png")

    print("\nMRR by condition (mean over seeds):")
    piv = summ.pivot_table(index=["kind", "condition"], columns="method", values="mrr_mean", sort=False)
    print(piv.round(4).to_string())
    if len(matched):
        print("\nDrop-class vs matched random removal, method B (excess_loss > 0: class matters beyond quantity):")
        mb = matched[matched["method"] == METHOD_B][["kind", "token_class", "removed_frac", "loss_drop_class",
                                                    "loss_matched_random", "excess_loss"]]
        print(mb.round(4).to_string(index=False))
    del post
    release()
    print_resources(t0, "e2_masking")


if __name__ == "__main__":
    main()