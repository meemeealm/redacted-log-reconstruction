#!/usr/bin/env python
"""E2 (simplified): rank candidate parent payloads for each child.

Methods (candidates = all payloads)
  A_id_order           isotonic regression of parent id number on child id number (fit on TRAIN
                       families); rank payloads by ID distance to the prediction.
  B_token_idf          rank payloads by summed IDF of shared non-hub tokens (inverted index).
                       Ties are scored as the exact expectation under random tie-breaking.
  C_tokens_then_order  B's ranking first; payloads sharing no token follow, ordered by ID distance (A).
  R_random             uniform random ranking of all payloads (exact expectation).

Metrics: top-1, recall@10, MRR with 95% bootstrap CIs, for all children and split by whether the true
parent shares an indexed token with the child (a reporting split only; never used for prediction).
Precision/coverage: B "answers" only when its top-scoring payload is unique. We report coverage
(share of children answered), precision (answers that are right), recall and F1. No tuned thresholds.

Evaluation is family-disjoint: the ID-order model is fit on training families, metrics come from
test families. IDF and the inverted index are label-free. Only structural features are used.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from common import (CHILD_KINDS, DEFAULT_HUB_THRESHOLD, KIND_NAMES, add_common_args, build_postings,
                    idf_weights, load_data, make_split, payload_rows, print_resources, release,
                    seed_everything, token_ok_mask)

EPS = 1e-6
METRICS = ("top1", "recall10", "mrr")
METHOD_R, METHOD_A, METHOD_B, METHOD_C = "R_random", "A_id_order", "B_token_idf", "C_tokens_then_order"
METHODS = (METHOD_R, METHOD_A, METHOD_B, METHOD_C)
_EMPTY_I = np.zeros(0, np.int32)
_EMPTY_F = np.zeros(0, np.float64)


# --------------------------------------------------------------------------- candidate pool
@dataclass
class Pool:
    rows: np.ndarray        # payload row indices sorted by id number
    ids: np.ndarray         # float64 id numbers, ascending, aligned with rows
    pos_of_row: np.ndarray  # int32, length n_rows: position in pool or -1


def make_pool(rows: pd.DataFrame) -> Pool:
    id_num = rows["id_num"].to_numpy()
    pr = payload_rows(rows)
    r = pr[np.argsort(id_num[pr], kind="stable")]
    pos = np.full(len(rows), -1, dtype=np.int32)
    pos[r] = np.arange(r.size, dtype=np.int32)
    return Pool(r, id_num[r].astype(np.float64), pos)


# --------------------------------------------------------------------------- metrics helpers
def harmonic_table(n: int) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, n + 2))])


def tie_metrics(n_greater: np.ndarray, n_equal: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Expected top1/recall@10/MRR when the true item ties with n_equal-1 others (random order)."""
    ng = np.asarray(n_greater, dtype=np.int64)
    ne = np.maximum(np.asarray(n_equal, dtype=np.int64), 1)
    out = np.zeros((ng.size, 3))
    out[:, 0] = (ng == 0) / ne
    out[:, 1] = np.clip((10 - ng) / ne, 0, 1)
    out[:, 2] = (H[ng + ne] - H[ng]) / ne
    return out


def rank_by_id_distance(pool_ids: np.ndarray, pred: np.ndarray, true_ids: np.ndarray):
    """(#payloads strictly closer to pred than the true parent, #payloads tied with it)."""
    d = np.abs(true_ids - pred)
    lc = np.searchsorted(pool_ids, pred - d + EPS, "right")
    rc = np.searchsorted(pool_ids, pred + d - EPS, "left")
    n_closer = np.maximum(rc - lc, 0)
    lw = np.searchsorted(pool_ids, pred - d - EPS, "left")
    rw = np.searchsorted(pool_ids, pred + d + EPS, "right")
    return n_closer.astype(np.int64), np.maximum(rw - lw - n_closer, 1).astype(np.int64)


def bootstrap_ci(m: np.ndarray, n_boot: int, rng: np.random.Generator):
    """Mean and 95% percentile bootstrap CI over children for each of the 3 metrics."""
    n = m.shape[0]
    if n == 0:
        nan3 = np.full(3, np.nan)
        return nan3, nan3, nan3
    means = np.empty((n_boot, 3))
    step = max(1, min(n_boot, 1_000_000 // n))
    for s in range(0, n_boot, step):
        b = min(step, n_boot - s)
        idx = rng.integers(0, n, size=(b, n))
        means[s:s + b] = m[idx].mean(axis=1)
    return m.mean(axis=0), np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)


def metric_row(info: dict, m: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict:
    mean, lo, hi = bootstrap_ci(m, n_boot, rng)
    row = dict(info)
    row["n"] = int(m.shape[0])
    for j, name in enumerate(METRICS):
        row[name], row[name + "_lo"], row[name + "_hi"] = mean[j], lo[j], hi[j]
    return row


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval for a proportion."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


# --------------------------------------------------------------------------- scoring
def fit_isotonic(rows: pd.DataFrame, fit_idx: np.ndarray, kind_name: str) -> IsotonicRegression:
    if fit_idx.size < 2:
        sys.exit(f"ERROR: fewer than 2 training children for {kind_name}; use more rows.")
    id_num = rows["id_num"].to_numpy().astype(np.float64)
    parent = rows["parent"].to_numpy()
    ir = IsotonicRegression(increasing=True, out_of_bounds="clip")
    ir.fit(id_num[fit_idx], id_num[parent[fit_idx]])
    return ir


def score_tokens(toks: np.ndarray, idf: np.ndarray, p_indptr: np.ndarray, p_indices: np.ndarray):
    """Sum IDF over shared tokens for every payload sharing >=1 of `toks`.
    Returns (sorted candidate rows, rounded scores)."""
    if toks.size == 0:
        return _EMPTY_I, _EMPTY_F
    starts, ends = p_indptr[toks], p_indptr[toks + 1]
    lens = ends - starts
    nz = lens > 0
    if not nz.any():
        return _EMPTY_I, _EMPTY_F
    toks, starts, ends, lens = toks[nz], starts[nz], ends[nz], lens[nz]
    post = np.concatenate([p_indices[s:e] for s, e in zip(starts, ends)])
    w = np.repeat(idf[toks], lens)
    cand, inv = np.unique(post, return_inverse=True)
    sc = np.bincount(inv.ravel(), weights=w, minlength=cand.size)
    return cand, np.round(sc, 6)


def evaluate_children(rows: pd.DataFrame, X, children: np.ndarray, child_ids: np.ndarray,
                      iso: IsotonicRegression, pool: Pool, post, idf: np.ndarray,
                      token_ok: np.ndarray, H: np.ndarray, remove_frac: float = 0.0,
                      rng: np.random.Generator | None = None) -> dict:
    """Score every child once; return per-child metrics for A, B, C and B's unambiguous answers.

    child_ids:   id numbers fed to the ID-order model (shuffle them to withhold order).
    token_ok:    bool mask of tokens usable by the scorer (hubs / dropped classes are False).
    remove_frac: each usable child token is removed independently with this probability.
    Nothing is copied from the sparse matrix: masking happens on the child's token slice.
    Returns {"A","B","C": (n,3) [top1, recall@10, MRR], "overlap","answered","hit": (n,) bool}.
    """
    n = len(children)
    parent = rows["parent"].to_numpy()
    id_num = rows["id_num"].to_numpy().astype(np.float64)
    true_par = parent[children]
    true_ids = id_num[true_par]
    preds = iso.predict(np.asarray(child_ids, dtype=np.float64)) if n else np.zeros(0)
    ng_a, ne_a = rank_by_id_distance(pool.ids, preds, true_ids)
    npool = pool.rows.size

    ng_b = np.zeros(n, np.int64)
    ne_b = np.ones(n, np.int64)
    det_rank = np.zeros(n, np.int64)           # C's rank when the true parent shares no scored token
    overlap = np.zeros(n, bool)                # child shares a usable token with at least one payload
    answered = np.zeros(n, bool)               # B has a unique top-scoring payload
    hit = np.zeros(n, bool)                    # ... and it is the true parent
    indptr, indices = X.indptr, X.indices
    p_indptr, p_indices = post
    for i in range(n):
        c, p = children[i], true_par[i]
        toks = indices[indptr[c]:indptr[c + 1]]
        toks = toks[token_ok[toks]]
        if remove_frac > 0.0 and toks.size:
            toks = toks[rng.random(toks.size) >= remove_frac]
        cand, sc = score_tokens(toks, idf, p_indptr, p_indices)
        s_p = 0.0
        if cand.size:
            j = int(np.searchsorted(cand, p))
            if j < cand.size and cand[j] == p:
                s_p = float(sc[j])
            overlap[i] = True
            top = float(sc.max())
            if int((sc == top).sum()) == 1:
                answered[i] = True
                hit[i] = s_p > 0 and s_p == top
        if s_p > 0:                            # B: rank among scored payloads, ties at random
            ng_b[i] = int((sc > s_p).sum())
            ne_b[i] = max(int((sc == s_p).sum()), 1)
        else:                                  # B: tied with every zero-score payload
            ng_b[i] = sc.size
            ne_b[i] = max(npool - sc.size, 1)
            # C: all scored payloads first, then zero-score payloads by ID distance to the prediction
            d_p = abs(true_ids[i] - preds[i])
            scored_closer = 0
            if cand.size:
                scored_closer = int((np.abs(pool.ids[pool.pos_of_row[cand]] - preds[i]) < d_p - EPS).sum())
            det_rank[i] = 1 + sc.size + max(int(ng_a[i]) - scored_closer, 0)

    mB = tie_metrics(ng_b, ne_b, H)
    mC = mB.copy()
    z = det_rank > 0
    if z.any():
        r = det_rank[z].astype(float)
        mC[z] = np.column_stack([r == 1, r <= 10, 1.0 / r])
    return {"A": tie_metrics(ng_a, ne_a, H), "B": mB, "C": mC,
            "overlap": overlap, "answered": answered, "hit": hit}


def shares_any_token(X, children: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """True where child and its true parent share >=1 indexed token (hubs included).
    Uses ground truth: only for stratifying REPORTED results, never for prediction."""
    out = np.zeros(len(children), dtype=bool)
    for s in range(0, len(children), 20000):
        sl = slice(s, s + 20000)
        P = X[children[sl]].multiply(X[parents[sl]])
        out[sl] = np.asarray(P.sum(axis=1)).ravel() > 0
    return out


# --------------------------------------------------------------------------- plotting
def plot_results(df: pd.DataFrame, out) -> None:
    kinds = [KIND_NAMES[k] for k in CHILD_KINDS]
    strata = ["all", "shares_token", "no_shared_token"]
    fig, axes = plt.subplots(1, len(kinds), figsize=(12, 4.2), sharey=True)
    x = np.arange(len(strata))
    w = 0.2
    for ax, kn in zip(np.atleast_1d(axes), kinds):
        for i, mth in enumerate(METHODS):
            v, lo, hi = [], [], []
            for s in strata:
                r = df[(df["kind"] == kn) & (df["method"] == mth) & (df["stratum"] == s)]
                if r.empty:
                    v.append(np.nan); lo.append(np.nan); hi.append(np.nan)
                else:
                    v.append(float(r["mrr"].iloc[0])); lo.append(float(r["mrr_lo"].iloc[0])); hi.append(float(r["mrr_hi"].iloc[0]))
            v, lo, hi = np.array(v), np.array(lo), np.array(hi)
            err = np.nan_to_num(np.vstack([v - lo, hi - v]))
            ax.bar(x + (i - 1.5) * w, np.nan_to_num(v), w, yerr=err, capsize=2, label=mth)
        ax.set_xticks(x)
        ax.set_xticklabels(strata, rotation=15)
        ax.set_title(kn)
        ax.set_ylabel("MRR (95% bootstrap CI)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-eval", type=int, default=5000, help="test children per kind (default 5000)")
    ap.add_argument("--hub-threshold", type=int, default=DEFAULT_HUB_THRESHOLD)
    ap.add_argument("--n-boot", type=int, default=1000)
    add_common_args(ap)
    args = ap.parse_args()
    t0 = time.time()
    seed_everything(args.seed)
    data = load_data(args.sample)
    paths = data.paths
    paths.make_dirs()
    rows, X, tokens = data.rows, data.X, data.tokens
    parent = rows["parent"].to_numpy()
    id_num = rows["id_num"].to_numpy().astype(np.float64)

    split = make_split(rows, args.n_eval, args.seed)
    pool = make_pool(rows)
    npool = pool.rows.size
    if npool == 0:
        sys.exit("ERROR: no payload rows found.")
    df = tokens["df"].to_numpy()
    idf = idf_weights(df, len(rows))              # label-free
    token_ok = token_ok_mask(df, args.hub_threshold)
    post = build_postings(X, pool.rows)           # token -> payload rows, label-free
    H = harmonic_table(len(rows))
    brng = np.random.default_rng(args.seed + 1)

    results, unamb, claims = [], [], []
    for k in CHILD_KINDS:
        kn = KIND_NAMES[k]
        ch = split.test[k]
        print(f"[{kn}] fit={split.fit[k].size:,} test={ch.size:,}")
        if ch.size == 0:
            continue
        iso = fit_isotonic(rows, split.fit[k], kn)
        res = evaluate_children(rows, X, ch, id_num[ch], iso, pool, post, idf, token_ok, H)
        shares = shares_any_token(X, ch, parent[ch])
        strata = {"all": np.ones(ch.size, bool), "shares_token": shares, "no_shared_token": ~shares}
        rand = np.tile([1.0 / npool, min(10, npool) / npool, H[npool] / npool], (ch.size, 1))
        for method, arr in ((METHOD_R, rand), (METHOD_A, res["A"]), (METHOD_B, res["B"]), (METHOD_C, res["C"])):
            for sname, m in strata.items():
                results.append(metric_row({"kind": kn, "method": method, "stratum": sname},
                                          arr[m], args.n_boot, brng))
        # B's unambiguous answers: coverage / precision / recall / F1 (no tuned threshold)
        for sname, m in strata.items():
            n, na, nh = int(m.sum()), int(res["answered"][m].sum()), int(res["hit"][m].sum())
            lo, hi = wilson(nh, na)
            prec = nh / na if na else np.nan
            rec = nh / n if n else np.nan
            f1 = 2 * prec * rec / (prec + rec) if na and (prec + rec) > 0 else 0.0
            unamb.append({"kind": kn, "stratum": sname, "n": n,
                          "coverage_any_overlap": float(res["overlap"][m].mean()) if n else np.nan,
                          "coverage_unambiguous": na / n if n else np.nan, "precision": prec,
                          "precision_lo": lo, "precision_hi": hi, "recall": rec, "f1": f1})
        # three different "not recovered" claims (expected top-1 probability >= 0.5 counts as recovered)
        pA, pB, pC = res["A"][:, 0], res["B"][:, 0], res["C"][:, 0]
        rec_any = (pA >= 0.5) | (pB >= 0.5) | (pC >= 0.5)
        n = int(ch.size)
        for name, text, m in (
            ("1_no_shared_surviving_token", "child and true parent share no indexed token (hubs included)", ~shares),
            ("2_order_does_not_single_out_parent", "ID order (A) gives the true parent expected top-1 probability < 0.5", pA < 0.5),
            ("3_not_recovered_by_tested_methods", "none of A, B, C has expected top-1 probability >= 0.5", ~rec_any),
            ("1_but_recovered_by_tested_method", "no shared token, yet A, B or C finds the parent", ~shares & rec_any),
        ):
            cnt = int(m.sum())
            lo, hi = wilson(cnt, n)
            claims.append({"kind": kn, "claim": name, "definition": text, "n_children": n, "count": cnt,
                           "fraction": cnt / n, "ci95_lo": lo, "ci95_hi": hi})
        release()

    rdf = pd.DataFrame(results)
    rdf.to_csv(paths.tables / "e2_results.csv", index=False)
    pd.DataFrame(unamb).to_csv(paths.tables / "e2_unambiguous.csv", index=False)
    pd.DataFrame(claims).to_csv(paths.tables / "e2_claims.csv", index=False)
    plot_results(rdf, paths.figures / "e2_recovery.png")

    print("\nTest metrics (stratum=all): top1 / recall@10 / MRR")
    for kn in rdf["kind"].unique():
        for mth in METHODS:
            r = rdf[(rdf["kind"] == kn) & (rdf["method"] == mth) & (rdf["stratum"] == "all")]
            if len(r):
                r = r.iloc[0]
                print(f"  {kn:>15} {mth:<20} n={int(r['n']):>5} {r['top1']:.4f} / {r['recall10']:.4f} / {r['mrr']:.4f}")
    print("\nB unambiguous answers (stratum=all): coverage / precision / recall / F1")
    for r in unamb:
        if r["stratum"] == "all":
            print(f"  {r['kind']:>15} {r['coverage_unambiguous']:.3f} / {r['precision']:.3f} / {r['recall']:.3f} / {r['f1']:.3f}")
    del post
    release()
    print_resources(t0, "e2_recovery")


if __name__ == "__main__":
    main()