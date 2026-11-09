#!/usr/bin/env python
"""E3: do rows from the same parent family co-cluster using shared (non-hub) entities only?

Graph: bipartite rows x tokens, tokens with 2 <= df <= hub threshold, IDF edge weights.
Communities: igraph Leiden (modularity) -> igraph Louvain -> networkx label propagation.
Only IDs, kinds, token class names and counts are ever written. No text exists in memory.
"""
from __future__ import annotations

import argparse
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from common import (CHILD_KINDS, DEFAULT_HUB_THRESHOLD, KIND_NAMES, add_common_args, child_rows,
                    idf_weights, load_data, print_resources, release, seed_everything)

PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7"]


def select_rows(rows: pd.DataFrame, max_rows: int, orphan_share: float, seed: int):
    """Whole parent families first (random order, up to the family budget), then random orphans.

    Returns (sorted global row indices, family label per selected row; -1 = orphan).
    Family label = global row index of the family's parent payload.
    """
    rng = np.random.default_rng(seed)
    n = len(rows)
    parent = rows["parent"].to_numpy()
    kids = child_rows(rows)
    roots = np.unique(parent[kids])
    n_children = np.bincount(parent[kids], minlength=n)
    sizes = n_children[roots] + 1
    in_family = np.zeros(n, bool)
    in_family[kids] = True
    in_family[roots] = True
    orphan_pool = np.flatnonzero(~in_family)
    reserve = min(int(orphan_share * max_rows), orphan_pool.size)
    budget = max_rows - reserve
    perm = rng.permutation(len(roots))
    cum = np.cumsum(sizes[perm])
    k = int(np.searchsorted(cum, budget, side="right"))
    chosen_roots = roots[perm[:k]]
    is_chosen = np.zeros(n, bool)
    is_chosen[chosen_roots] = True
    kid_sel = kids[is_chosen[parent[kids]]]
    fam = np.full(n, -1, np.int64)
    fam[kid_sel] = parent[kid_sel]
    fam[chosen_roots] = chosen_roots
    members = np.flatnonzero(fam >= 0)
    n_orph = min(max_rows - members.size, orphan_pool.size)
    orph = rng.choice(orphan_pool, size=n_orph, replace=False) if n_orph > 0 else np.zeros(0, np.int64)
    sel = np.sort(np.concatenate([members, orph]))
    return sel, fam[sel]


def compact_columns(W: sp.csr_matrix) -> sp.csr_matrix:
    Wc = W.tocsc()
    keep = np.flatnonzero(np.diff(Wc.indptr) > 0)
    return Wc[:, keep].tocsr()


def cluster_rows(W: sp.csr_matrix, method: str, seed: int) -> tuple[np.ndarray, str]:
    """Community detection on the bipartite graph; returns compact labels for the row nodes."""
    R, T = W.shape
    coo = W.tocoo()
    n_nodes = R + T
    src = coo.row.tolist()
    dst = (coo.col + R).tolist()
    wts = coo.data.astype(float).tolist()
    labels, name = None, ""
    if method in ("auto", "leiden", "louvain"):
        try:
            import igraph as ig
        except ImportError:
            ig = None
            print("  python-igraph not installed; falling back to networkx label propagation.")
        if ig is not None:
            random.seed(seed)
            try:
                ig.set_random_number_generator(random)
            except Exception:
                pass
            g = ig.Graph(n=n_nodes, edges=list(zip(src, dst)), directed=False)
            if method in ("auto", "leiden"):
                try:
                    part = g.community_leiden(objective_function="modularity", weights=wts, n_iterations=10)
                    labels, name = np.asarray(part.membership[:R]), "igraph-leiden"
                except Exception as exc:
                    print(f"  Leiden failed ({type(exc).__name__}); using igraph Louvain.")
            if labels is None:
                part = g.community_multilevel(weights=wts)
                labels, name = np.asarray(part.membership[:R]), "igraph-louvain"
            del g
    if labels is None:
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(range(n_nodes))
        G.add_weighted_edges_from(zip(src, dst, wts))
        if method == "greedy":
            comms = nx.algorithms.community.greedy_modularity_communities(G, weight="weight")
            name = "networkx-greedy-modularity"
        else:
            comms = nx.algorithms.community.asyn_lpa_communities(G, weight="weight", seed=seed)
            name = "networkx-label-propagation"
        member = np.zeros(n_nodes, np.int64)
        for cid, nodes in enumerate(comms):
            member[list(nodes)] = cid
        labels = member[:R]
        del G
    return np.unique(labels, return_inverse=True)[1].ravel().astype(np.int64), name


def evaluate(labels, fam, connected, child_loc, parent_loc, child_kind_loc) -> dict:
    in_fam = fam >= 0
    res = {"n_rows": int(labels.size), "n_clusters": int(len(np.unique(labels))),
           "n_family_rows": int(in_fam.sum()), "n_isolated_rows": int((~connected).sum())}
    for tag, mask in (("all", in_fam), ("connected", in_fam & connected)):
        if mask.sum() > 1:
            res[f"nmi_{tag}"] = normalized_mutual_info_score(fam[mask], labels[mask])
            res[f"ari_{tag}"] = adjusted_rand_score(fam[mask], labels[mask])
        else:
            res[f"nmi_{tag}"] = res[f"ari_{tag}"] = np.nan
    same = labels[child_loc] == labels[parent_loc] if child_loc.size else np.zeros(0, bool)
    res["pair_cocluster_rate"] = float(same.mean()) if same.size else np.nan
    for k in CHILD_KINDS:
        m = child_kind_loc == k
        res[f"pair_cocluster_rate_{KIND_NAMES[k]}"] = float(same[m].mean()) if m.any() else np.nan
    sizes = np.bincount(labels).astype(float)
    res["pair_chance_rate"] = float(((sizes / sizes.sum()) ** 2).sum())   # P(two random rows share a cluster)
    return res


def shared_cols(Xrows: sp.csr_matrix, ok: np.ndarray):
    Xk = (Xrows @ sp.diags(ok.astype(np.float32), format="csr")).tocsr()
    Xk.eliminate_zeros()
    cs = np.diff(Xk.tocsc().indptr)
    return Xk, np.flatnonzero(cs >= 2)


def write_pyvis(path, rows, X, tokens, sel, local, labels, fam, hub_thr, max_nodes, rng) -> int:
    """Example clusters. Labels: row id + kind for rows, token class for tokens. Never text."""
    from pyvis.network import Network
    kind = rows["kind"].to_numpy()
    parent = rows["parent"].to_numpy()
    nclu = labels.max() + 1
    n_rows_c = np.bincount(labels, minlength=nclu)
    in_fam = fam >= 0
    pairs = pd.DataFrame({"c": labels[in_fam], "f": fam[in_fam]}).drop_duplicates()
    n_fam_c = np.zeros(nclu, int)
    vc = pairs.groupby("c").size()
    n_fam_c[vc.index.to_numpy()] = vc.to_numpy()
    cands = np.flatnonzero((n_rows_c >= 8) & (n_rows_c <= 60) & (n_fam_c >= 3))
    if cands.size == 0:
        cands = np.argsort(-n_fam_c)[:3]
    picked = list(rng.choice(cands, size=min(5, cands.size), replace=False))
    members = {int(c): list(np.flatnonzero(labels == c)[:60]) for c in picked}
    df = tokens["df"].to_numpy()
    tok_ok = (df >= 2) & (df <= hub_thr)

    def build(mem):
        loc = np.array(sorted({i for v in mem.values() for i in v}), dtype=np.int64)
        Xk, cols = shared_cols(X[sel[loc]], tok_ok)
        return loc, Xk, cols

    order = list(members)
    while True:
        loc, Xk, cols = build({c: members[c] for c in order})
        if loc.size + cols.size <= max_nodes or loc.size <= 2:
            break
        if len(order) > 1:
            order.pop()
        else:
            members[order[0]] = members[order[0]][:max(2, int(0.9 * len(members[order[0]])))]

    try:
        net = Network(height="850px", width="100%", bgcolor="#ffffff", font_color="#222222",
                      cdn_resources="in_line")
    except TypeError:
        net = Network(height="850px", width="100%", bgcolor="#ffffff", font_color="#222222")
    shape_of = {0: "square", 1: "dot", 2: "triangle"}
    color_of = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(order)}
    sel_set = {int(i) for i in loc}
    for i in loc:
        g = int(sel[i])
        lab = f"{rows['id_str'].iloc[g]} | {KIND_NAMES[int(kind[g])]}"
        net.add_node(f"r{i}", label=lab, title=lab, color=color_of.get(int(labels[i]), "#999999"),
                     shape=shape_of.get(int(kind[g]), "dot"))
        pg = int(parent[g])
        if pg >= 0 and local[pg] >= 0 and int(local[pg]) in sel_set:
            net.add_edge(f"r{i}", f"r{int(local[pg])}", color="#000000", width=2)
    Xc = Xk.tocsc()
    pos_of = {int(r): j for j, r in enumerate(loc)}
    for c in cols:
        lab = str(tokens["cls"].iloc[c])               # class name only
        net.add_node(f"t{c}", label=lab, title=lab, color="#cccccc", shape="diamond", size=8)
        for j in Xc.indices[Xc.indptr[c]:Xc.indptr[c + 1]]:
            net.add_edge(f"r{int(loc[j])}", f"t{c}", color="#bbbbbb", width=1)
    net.generate_html()
    with open(path, "w", encoding="utf-8") as f:
        f.write(net.html)
    return int(loc.size + cols.size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-rows", type=int, default=40000)
    ap.add_argument("--orphan-share", type=float, default=0.1,
                    help="share of max-rows reserved for random orphans (observed, never scored)")
    ap.add_argument("--hub-threshold", type=int, default=DEFAULT_HUB_THRESHOLD)
    ap.add_argument("--method", choices=["auto", "leiden", "louvain", "lpa", "greedy"], default="auto")
    ap.add_argument("--pyvis-max-nodes", type=int, default=300)
    add_common_args(ap)
    args = ap.parse_args()
    t0 = time.time()
    rng = seed_everything(args.seed)
    data = load_data(args.sample)
    paths = data.paths
    paths.make_dirs()
    rows, X, tokens = data.rows, data.X, data.tokens
    n, T = len(rows), len(tokens)
    kind = rows["kind"].to_numpy()
    parent = rows["parent"].to_numpy()

    sel, fam = select_rows(rows, args.max_rows, args.orphan_share, args.seed)
    if sel.size == 0:
        sys.exit("ERROR: no rows selected.")
    local = np.full(n, -1, np.int64)
    local[sel] = np.arange(sel.size)
    kids = child_rows(rows)
    kids = kids[(local[kids] >= 0) & (local[parent[kids]] >= 0)]
    child_loc, parent_loc, child_kind_loc = local[kids], local[parent[kids]], kind[kids]
    print(f"Selected {sel.size:,} rows: {int((fam >= 0).sum()):,} in families, {int((fam < 0).sum()):,} orphans")

    df = tokens["df"].to_numpy()
    cls = tokens["cls"].to_numpy()
    idf = idf_weights(df, n)
    Xs = X[sel]
    local_df = np.bincount(Xs.indices, minlength=T)
    base_mask = (df >= 2) & (df <= args.hub_threshold) & (local_df >= 2)

    def weighted(drop: str | None = None) -> sp.csr_matrix:
        mask = base_mask if drop is None else base_mask & (cls != drop)
        W = (Xs @ sp.diags((idf * mask).astype(np.float32), format="csr")).tocsr()
        W.eliminate_zeros()
        return compact_columns(W)

    def run(label: str, drop: str | None, seed: int):
        W = weighted(drop)
        connected = np.diff(W.indptr) > 0
        print(f"[{label}] graph: {W.shape[0]:,} rows x {W.shape[1]:,} tokens, {W.nnz:,} edges")
        labels, name = cluster_rows(W, args.method, seed)
        del W
        release()
        return labels, connected, name

    full, conn_full, method_used = run("full", None, args.seed)
    print(f"Community detection method used: {method_used}")
    recs = []

    def record(cond: str, labels, connected, drop_cls: str = "") -> None:
        r = evaluate(labels, fam, connected, child_loc, parent_loc, child_kind_loc)
        r.update({"condition": cond, "dropped_class": drop_cls, "method": method_used,
                  "ari_vs_full": 1.0 if cond == "full" else adjusted_rand_score(full, labels)})
        recs.append(r)

    record("full", full, conn_full)
    lab, conn, _ = run("full_reseed", None, args.seed + 1)
    record("full_reseed", lab, conn)
    for cl in sorted(set(cls.tolist())):
        lab, conn, _ = run(f"drop_{cl}", cl, args.seed)
        record(f"drop_{cl}", lab, conn, cl)
    metrics = pd.DataFrame(recs)
    lead = ["condition", "dropped_class", "method", "n_rows", "n_family_rows", "n_clusters", "n_isolated_rows"]
    metrics = metrics[lead + [c for c in metrics.columns if c not in lead]]
    metrics.to_csv(paths.tables / "e3_metrics.csv", index=False)

    # ---- cluster summary and orphan observations (orphans are never scored)
    nclu = full.max() + 1
    in_fam = fam >= 0
    pairs = pd.DataFrame({"c": full[in_fam], "f": fam[in_fam]}).drop_duplicates()
    n_fam = np.zeros(nclu, int)
    vc = pairs.groupby("c").size()
    n_fam[vc.index.to_numpy()] = vc.to_numpy()
    summ = pd.DataFrame({"cluster": np.arange(nclu), "n_rows": np.bincount(full, minlength=nclu),
                         "n_family_rows": np.bincount(full[in_fam], minlength=nclu),
                         "n_orphan_rows": np.bincount(full[~in_fam], minlength=nclu),
                         "n_families": n_fam})
    for k in (0, 1, 2):
        summ[f"n_{KIND_NAMES[k]}"] = np.bincount(full[kind[sel] == k], minlength=nclu)
    summ.to_csv(paths.tables / "e3_cluster_summary.csv", index=False)
    om = ~in_fam
    pd.DataFrame({"row_id": rows["id_str"].to_numpy()[sel[om]],
                  "kind": [KIND_NAMES[int(k)] for k in kind[sel[om]]],
                  "cluster": full[om], "has_kept_token": conn_full[om]}
                 ).to_csv(paths.tables / "e3_orphan_assignments.csv", index=False)

    # ---- figure
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(metrics))
    w = 0.27
    for i, (col, lab) in enumerate((("nmi_all", "NMI vs family"), ("ari_all", "ARI vs family"),
                                    ("ari_vs_full", "ARI vs full clustering"))):
        ax.bar(x + (i - 1) * w, np.nan_to_num(metrics[col].to_numpy(dtype=float)), w, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics["condition"], rotation=35, ha="right")
    ax.set_title(f"E3 ({method_used})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(paths.figures / "e3_metrics.png", dpi=150)
    plt.close(fig)

    n_nodes = write_pyvis(paths.figures / "e3_example_clusters.html", rows, X, tokens, sel, local, full,
                          fam, args.hub_threshold, args.pyvis_max_nodes, rng)
    f = metrics.iloc[0]
    print(f"Family co-clustering (full): NMI={f['nmi_all']:.3f} ARI={f['ari_all']:.3f} "
          f"pair co-cluster rate={f['pair_cocluster_rate']:.3f} (chance {f['pair_chance_rate']:.4f})")
    print(f"pyvis example graph: {n_nodes} nodes (limit {args.pyvis_max_nodes})")
    print_resources(t0, "e3_clusters")


if __name__ == "__main__":
    main()
