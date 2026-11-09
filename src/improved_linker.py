"""Improved version (v2) for the reconstructed network. Used by e4_graph.py.

What changes compared with the baseline predictor (unique top token, else nearest ID):
  1. A parent must come BEFORE its child in ID order (the data guarantees parent id < child id), so only
     earlier payloads are candidates.
  2. A learned "gap" model replaces the raw isotonic ID guess. The gap is the number of payloads between a
     child and its parent in ID order; its density is estimated on training families only.
  3. Tokens and order are combined in one learned score: a logistic model over IDF sums split by token class
     group (destination, opaque_fragment, other), match flags, and the gap density. One model per child kind,
     fit on a sample of TRAINING children. Candidates = payloads sharing a token plus the K nearest earlier
     payloads. The per-child softmax of the model scores gives a confidence.
  4. A confidence threshold tau is chosen on held-out TRAINING children to reach a target precision.
     Edges with confidence >= tau are the "confident" edges.
  5. A fan-out cap (a high percentile of fan-out in training families) moves the least confident children off
     overloaded payloads onto their next-best candidate, which stops giant false hubs.

Test children and test labels are never used for fitting, for tau or for the cap. Only structural features
(token ids, row ids, kinds) are used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import CHILD_KINDS, KIND_NAMES
from e2_recovery import score_tokens

TOP_N = 5
EDGE_TYPES_V2 = {0: "unique_token_top", 1: "other_token_link", 2: "order_only"}


# --------------------------------------------------------------------------- token groups and gap model
def token_groups(tokens: pd.DataFrame) -> np.ndarray:
    """0 = destination, 1 = opaque_fragment, 2 = everything else (the two classes that carry linkage)."""
    cls = tokens["cls"].to_numpy()
    g = np.full(len(cls), 2, np.int8)
    g[cls == "destination"] = 0
    g[cls == "opaque_fragment"] = 1
    return g


class GapModel:
    """Log density per candidate payload of the gap (payloads between parent and child in ID order)."""

    def __init__(self, gaps: np.ndarray, alpha: float = 0.5) -> None:
        geo = np.round(np.geomspace(10, 1e6, 50)).astype(np.int64)
        self.edges = np.unique(np.concatenate([np.arange(0, 9), geo]).astype(np.int64))
        nb = self.edges.size
        counts = np.bincount(self._bin(gaps), minlength=nb).astype(float)
        widths = np.diff(np.concatenate([self.edges, [self.edges[-1] * 10]])).astype(float)
        p = (counts + alpha) / (counts.sum() + alpha * nb)
        self.logdens = np.log(p / widths)

    def _bin(self, gaps: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.edges, gaps, side="right") - 1, 0, self.edges.size - 1)

    def __call__(self, gaps: np.ndarray) -> np.ndarray:
        return self.logdens[self._bin(np.asarray(gaps))]


def child_gaps(rows: pd.DataFrame, pool, children: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """Gap = number of payloads strictly between the parent and the child in ID order (0 = nearest earlier)."""
    id_num = rows["id_num"].to_numpy().astype(np.float64)
    pos_c = np.searchsorted(pool.ids, id_num[children], side="left")
    return pos_c - 1 - pool.pos_of_row[parents].astype(np.int64)


# --------------------------------------------------------------------------- candidates and features
@dataclass
class Ctx:
    X: object
    id_num: np.ndarray
    pool: object
    post: tuple
    idf: np.ndarray
    token_ok: np.ndarray
    tok_group: np.ndarray
    gap_model: GapModel
    k_order: int


def _lookup(cand: np.ndarray, sc: np.ndarray, rows_sel: np.ndarray) -> np.ndarray:
    if cand.size == 0:
        return np.zeros(rows_sel.size)
    p = np.minimum(np.searchsorted(cand, rows_sel), cand.size - 1)
    return np.where(cand[p] == rows_sel, sc[p], 0.0)


def featurize(ctx: Ctx, child_row: int):
    """Candidates and features for one child. Returns (payload rows, features, has_token, unique_top)."""
    X = ctx.X
    toks = X.indices[X.indptr[child_row]:X.indptr[child_row + 1]]
    toks = toks[ctx.token_ok[toks]]
    cid = ctx.id_num[child_row]
    pos_c = int(np.searchsorted(ctx.pool.ids, cid, side="left"))        # payloads with id < child id
    per_group = []
    for g in range(3):
        per_group.append(score_tokens(toks[ctx.tok_group[toks] == g], ctx.idf, ctx.post[0], ctx.post[1]))
    cands = [c for c, _ in per_group if c.size]
    tok_c = np.unique(np.concatenate(cands)) if cands else np.zeros(0, np.int64)
    q_tok = ctx.pool.pos_of_row[tok_c].astype(np.int64) if tok_c.size else np.zeros(0, np.int64)
    q_tok = q_tok[q_tok < pos_c]                                         # parent must be earlier
    q_ord = np.arange(max(0, pos_c - ctx.k_order), pos_c, dtype=np.int64)
    Q = np.union1d(q_tok, q_ord).astype(np.int64)
    if Q.size == 0:
        return np.zeros(0, np.int64), np.zeros((0, 8), np.float32), np.zeros(0, bool), np.zeros(0, bool)
    rows_sel = ctx.pool.rows[Q]
    s = np.stack([_lookup(c, sc, rows_sel) for c, sc in per_group], axis=1)
    total = np.round(s.sum(axis=1), 6)
    has = total > 0
    is_top = has & (total == total.max())
    uniq = is_top & (int(is_top.sum()) == 1)
    F = np.column_stack([s[:, 0] / 10, s[:, 1] / 10, s[:, 2] / 10, np.log1p(total), has, is_top, uniq,
                         ctx.gap_model(pos_c - 1 - Q)]).astype(np.float32)
    return rows_sel, F, has, uniq


@dataclass
class Ranker:
    scaler: StandardScaler
    lr: LogisticRegression


def fit_ranker(ctx: Ctx, children: np.ndarray, parents: np.ndarray) -> Ranker:
    feats, labels = [], []
    for c, p in zip(children, parents):
        rows_sel, F, _, _ = featurize(ctx, int(c))
        if rows_sel.size:
            feats.append(F)
            labels.append(rows_sel == p)
    F, y = np.vstack(feats), np.concatenate(labels)
    if y.sum() == 0 or y.all():
        raise SystemExit("ERROR: improved linker cannot be trained (no positive candidates); use more rows.")
    sc = StandardScaler().fit(F)
    return Ranker(sc, LogisticRegression(max_iter=300).fit(sc.transform(F), y))


def predict_children(ctx: Ctx, model: Ranker, children: np.ndarray) -> dict:
    """Top-N candidates per child with softmax confidences. Children with no earlier payload get a dummy."""
    n = len(children)
    out = {"rows": np.full((n, TOP_N), -1, np.int64), "p": np.zeros((n, TOP_N)),
           "has": np.zeros((n, TOP_N), bool), "uniq": np.zeros((n, TOP_N), bool)}
    for i, c in enumerate(children):
        rows_sel, F, has, uniq = featurize(ctx, int(c))
        if rows_sel.size == 0:
            out["rows"][i, 0] = ctx.pool.rows[0]
            continue
        z = model.lr.decision_function(model.scaler.transform(F))
        p = np.exp(z - z.max())
        p /= p.sum()
        order = np.argsort(-z, kind="stable")[:TOP_N]
        m = order.size
        out["rows"][i, :m], out["p"][i, :m] = rows_sel[order], p[order]
        out["has"][i, :m], out["uniq"][i, :m] = has[order], uniq[order]
    return out


# --------------------------------------------------------------------------- confidence threshold and cap
def choose_tau(conf: np.ndarray, correct: np.ndarray, target: float) -> float:
    """Lowest confidence such that edges at or above it reach the target precision (largest such prefix)."""
    if conf.size == 0:
        return float("inf")
    order = np.argsort(-conf, kind="stable")
    cum = np.cumsum(correct[order]) / np.arange(1, conf.size + 1)
    ok = np.flatnonzero(cum >= target)
    return float(conf[order][ok.max()]) if ok.size else float("inf")


def apply_fanout_cap(top_rows: np.ndarray, top_p: np.ndarray, cap: int) -> np.ndarray:
    """Index (into each child's top-N list) of the chosen parent after capping fan-out per payload.
    Most confident children keep their slot; others move to their next-best candidate below the cap.
    If every candidate is full, the child keeps its first choice."""
    n = top_rows.shape[0]
    choice = np.zeros(n, np.int64)
    counts: dict[int, int] = {}
    for i in np.argsort(-top_p[:, 0], kind="stable"):
        placed = False
        for j in range(top_rows.shape[1]):
            r = int(top_rows[i, j])
            if r < 0:
                break
            if counts.get(r, 0) < cap:
                counts[r] = counts.get(r, 0) + 1
                choice[i], placed = j, True
                break
        if not placed:
            r = int(top_rows[i, 0])
            counts[r] = counts.get(r, 0) + 1
    return choice


# --------------------------------------------------------------------------- main entry
def run_improved(rows: pd.DataFrame, X, tokens: pd.DataFrame, split, pool, post, idf: np.ndarray,
                 token_ok: np.ndarray, n_train: int, k_order: int, target_precision: float,
                 cap_percentile: float, seed: int) -> tuple[pd.DataFrame, dict]:
    """Fit on training families, predict all test children. Returns (edges DataFrame, info dict)."""
    id_num = rows["id_num"].to_numpy().astype(np.float64)
    parent = rows["parent"].to_numpy()
    id_str = rows["id_str"].to_numpy()
    tok_group = token_groups(tokens)
    rng = np.random.default_rng(seed + 11)

    fit_all = np.concatenate([split.fit[k] for k in CHILD_KINDS])
    cnt = np.bincount(parent[fit_all]) if fit_all.size else np.zeros(0, int)
    cnt = cnt[cnt > 0]
    cap = max(5, int(np.ceil(np.percentile(cnt, cap_percentile)))) if cnt.size else 10 ** 9

    parts, taus = [], {}
    for k in CHILD_KINDS:
        fit, test = split.fit[k], split.test[k]
        if test.size == 0 or fit.size < 50:
            continue
        gaps = child_gaps(rows, pool, fit, parent[fit])
        ctx = Ctx(X, id_num, pool, post, idf, token_ok, tok_group, GapModel(gaps[gaps >= 0]), k_order)
        sample = rng.choice(fit, size=min(n_train, fit.size), replace=False)
        n_val = max(1, int(0.2 * sample.size))
        val, tr = sample[:n_val], sample[n_val:]
        model = fit_ranker(ctx, tr, parent[tr])
        pv = predict_children(ctx, model, val)                           # tau from held-out TRAINING children
        tau = choose_tau(pv["p"][:, 0], pv["rows"][:, 0] == parent[val], target_precision)
        taus[KIND_NAMES[k]] = tau
        pt = predict_children(ctx, model, test)
        parts.append((k, test, pt, tau))

    if not parts:
        raise SystemExit("ERROR: no test children for the improved linker; use more rows.")
    top_rows = np.vstack([p["rows"] for _, _, p, _ in parts])
    top_p = np.vstack([p["p"] for _, _, p, _ in parts])
    top_has = np.vstack([p["has"] for _, _, p, _ in parts])
    top_uni = np.vstack([p["uniq"] for _, _, p, _ in parts])
    children = np.concatenate([t for _, t, _, _ in parts])
    kinds = np.concatenate([np.full(t.size, k) for k, t, _, _ in parts])
    tau_vec = np.concatenate([np.full(t.size, tau) for _, t, _, tau in parts])

    choice = apply_fanout_cap(top_rows, top_p, cap)
    idx = np.arange(children.size)
    pred = top_rows[idx, choice]
    conf = top_p[idx, choice]
    et = np.where(top_uni[idx, choice], 0, np.where(top_has[idx, choice], 1, 2)).astype(int)
    edges = pd.DataFrame({
        "child_row": children, "child_id": id_str[children],
        "child_kind": [KIND_NAMES[int(k)] for k in kinds],
        "true_parent_row": parent[children], "true_parent_id": id_str[parent[children]],
        "pred_parent_row": pred, "pred_parent_id": id_str[pred],
        "edge_type": et, "correct": pred == parent[children],
        "confidence": conf, "confident": conf >= tau_vec})
    info = {"cap": cap, "tau": taus, "n_capped_moves": int((choice > 0).sum()),
            "target_precision": target_precision, "k_order": k_order}
    return edges, info