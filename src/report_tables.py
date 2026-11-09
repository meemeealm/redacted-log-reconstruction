#!/usr/bin/env python
"""Collect all CSVs and figures into report/summary.md (tables only + short results text)."""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from common import add_common_args, get_paths, print_resources

LIMITATIONS = [
    "**ID order leaks parent structure and may reflect how the dataset was assembled** (Spearman 0.954 for "
    "responses, 0.647 for recovered_text). Method A is a reference and a confound, not a realistic attacker "
    "capability.",
    "**recovered_text is probably derived from its payload**, so token overlap is inflated for that child kind; "
    "treat its token-based numbers as an upper-end estimate.",
    "**No time dimension and depth-1 links only** (`time_utc` is always null). No temporal, propagation or "
    "cascade claims are made.",
    "**Orphans are never scored.** Results speak only to records with a known parent.",
    "**Shared service, not confirmed cooperating agents.** Claims are about linkage recoverability, not "
    "collusion or coordination.",
    "**Three different 'not recovered' claims** (no shared surviving token; ID order does not single out the "
    "parent; none of the tested methods finds the parent) are reported separately in e2_claims.csv. None proves a "
    "link is fundamentally unrecoverable; the third only describes the methods tested here. Most children with no "
    "shared token simply carry no indexed tokens at all (see E1), which we observe but cannot attribute to redaction.",
    "**Leakage controls.** The ID-order model is fit on training families only; metrics use test families only "
    "(family-disjoint). IDF and the inverted index are label-free but built from all rows, and the candidate pool "
    "contains the test parents, as it would for an attacker holding all payloads. The `shares_token` / "
    "`no_shared_token` strata use ground-truth links and are a reporting split only.",
    "**Imbalance.** There is one true parent among tens of thousands of payloads, so accuracy is not reported. "
    "Ranking metrics are given against an exact random-linkage baseline. Ties in A and B are handled as the exact "
    "expectation under random tie-breaking.",
    "**Masking controls.** Random removal is Bernoulli per token. Class-matched removal matches the *fraction of "
    "usable child tokens* a class accounts for, not how informative those tokens are, which is what the "
    "comparison probes. Children carry only about 1-2 tokens, so a class that is most of a child's tokens can look "
    "important simply because removing it leaves nothing.",
    "**Improved linker (v2).** It is fit on training families only (a sample of training children, a gap model, a "
    "logistic score), its confident-edge threshold is chosen on held-out training children, and its fan-out cap "
    "trades true large hubs against false ones. It considers only the K nearest earlier payloads plus token "
    "matches, so a parent that is far away and shares no token cannot be found. It is reported next to the baseline, "
    "not instead of it.",
    "**Fan-out audit (E5).** Flags measure unusual group size or token-class mix only; with no agent identity, "
    "time or policy metadata they cannot show a violation, a boundary crossing or coordination. Percentile and "
    "z-score thresholds are arbitrary defaults (99th percentile, z > 3), and z-scores are weak on heavy-tailed counts. "
    "No power-law fit is made; the CCDF is descriptive. Order-only guesses in the reconstruction can create false hubs.",
    "**Reconstructed network (E4).** Each child is forced to one parent, so every child gets an edge, including "
    "order-only guesses that are mostly wrong; judge the graph by edge type, not by edge count. Families are "
    "evaluated through their test children only, and the figure shows randomly sampled families.",
    "Single dataset, single split seed; E2 uses a random sample of children (E1 covers all links). Only structural "
    "features are used (token indices, row ids, kinds); no content analysis was performed, so a content-aware "
    "attacker could do better.",
]


def md_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else format(float(v), floatfmt))
            elif isinstance(v, (bool, np.bool_)):
                cells.append(str(bool(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def load(tables, name: str):
    p = tables / name
    return pd.read_csv(p) if p.exists() else None


def results_paragraph(e1s, e2, unamb, claims, msum, matched, g4=None, f5=None, f5s=None, g4v=None,
                      f5sv=None) -> str:
    parts = []
    if e1s is not None and (e1s["child_kind"] == "all").any():
        a = e1s[e1s["child_kind"] == "all"].iloc[0]
        parts.append(f"Of {int(a['n_links']):,} scorable true parent-child links, {pct(a['frac_no_shared_token'])} "
                     f"share no indexed token: in {pct(a['frac_child_no_tokens'])} of links the child carries no "
                     f"indexed token at all, and in {pct(a['frac_both_have_tokens_but_disjoint'])} both carry tokens "
                     f"but none in common. {pct(a['frac_no_shared_nonhub_token'])} share no non-hub token. This is a "
                     f"statement about shared tokens only, not about recoverability by every method.")
    if e2 is not None:
        for kn in ("response", "recovered_text"):
            sub = e2[(e2["kind"] == kn) & (e2["stratum"] == "all")]
            g = {r["method"]: r for _, r in sub.iterrows()}
            if {"A_id_order", "B_token_idf", "C_tokens_then_order", "R_random"} <= set(g):
                parts.append(
                    f"For {kn} children (n={int(g['A_id_order']['n'])}), top-1 / MRR are "
                    f"{g['A_id_order']['top1']:.3f} / {g['A_id_order']['mrr']:.3f} for ID order, "
                    f"{g['B_token_idf']['top1']:.3f} / {g['B_token_idf']['mrr']:.3f} for token-IDF and "
                    f"{g['C_tokens_then_order']['top1']:.3f} / {g['C_tokens_then_order']['mrr']:.3f} for tokens-then-order, "
                    f"against {g['R_random']['top1']:.5f} / {g['R_random']['mrr']:.5f} for random linkage.")
            sh = e2[(e2["kind"] == kn) & (e2["method"] == "B_token_idf") & (e2["stratum"] == "shares_token")]
            ns = e2[(e2["kind"] == kn) & (e2["method"] == "B_token_idf") & (e2["stratum"] == "no_shared_token")]
            if len(sh) and len(ns):
                parts.append(f"Token-IDF reaches top-1 {sh.iloc[0]['top1']:.3f} when the true parent shares a token "
                             f"and {ns.iloc[0]['top1']:.3f} when it does not.")
    if unamb is not None:
        for kn in ("response", "recovered_text"):
            r = unamb[(unamb["kind"] == kn) & (unamb["stratum"] == "all")]
            if len(r):
                r = r.iloc[0]
                parts.append(f"Answering only when token-IDF has a unique top payload covers "
                             f"{pct(r['coverage_unambiguous'])} of {kn} children at precision {r['precision']:.3f} "
                             f"(recall {r['recall']:.3f}, F1 {r['f1']:.3f}).")
    if claims is not None:
        for kn in ("response", "recovered_text"):
            u = claims[claims["kind"] == kn].set_index("claim")
            need = {"1_no_shared_surviving_token", "2_order_does_not_single_out_parent",
                    "3_not_recovered_by_tested_methods"}
            if need <= set(u.index):
                parts.append(f"For {kn} test children, {pct(u.loc['1_no_shared_surviving_token', 'fraction'])} share "
                             f"no surviving token, {pct(u.loc['2_order_does_not_single_out_parent', 'fraction'])} are "
                             f"not singled out by ID order, and {pct(u.loc['3_not_recovered_by_tested_methods', 'fraction'])} "
                             f"are not recovered by any tested method; these are three different claims.")
    if msum is not None:
        for kn in ("response", "recovered_text"):
            sub = msum[(msum["kind"] == kn) & (msum["method"] == "B_token_idf")].set_index("condition")
            if "baseline" not in sub.index:
                continue
            base = sub.loc["baseline", "mrr_mean"]
            drops = sub[sub["family"] == "drop_class"]
            txt = f"Under masking, token-IDF's {kn} MRR is {base:.3f} at baseline"
            if len(drops):
                worst = drops["mrr_mean"].idxmin()
                txt += f"; the most damaging single-class drop is {worst} ({drops.loc[worst, 'mrr_mean']:.3f})"
            if "shuffle_child_ids" in sub.index:
                txt += f"; with child IDs shuffled (tokens only) it is {sub.loc['shuffle_child_ids', 'mrr_mean']:.3f}"
            ca = msum[(msum["kind"] == kn) & (msum["method"] == "C_tokens_then_order") &
                      (msum["condition"] == "drop_all_tokens")]
            if len(ca):
                txt += f"; with all tokens removed, ID order alone (via C) gives {ca.iloc[0]['mrr_mean']:.3f}"
            parts.append(txt + ".")
    if matched is not None and len(matched):
        for kn in ("response", "recovered_text"):
            mm = matched[(matched["kind"] == kn) & (matched["method"] == "B_token_idf")]
            if len(mm):
                top = mm.loc[mm["excess_loss"].idxmax()]
                parts.append(f"For {kn}, the class with the largest excess loss for token-IDF is {top['token_class']} "
                             f"(about {pct(top['removed_frac'])} of usable child tokens): dropping it costs "
                             f"{top['excess_loss']:+.3f} MRR more than removing the same share of tokens at random "
                             f"(positive = the class matters beyond the amount removed; zero or negative = quantity "
                             f"explains the loss).")
    if g4 is not None and len(g4):
        v = g4.set_index(["metric", "kind"])["value"]
        try:
            parts.append(
                f"Reconstructing the network by linking every test child to one payload gets "
                f"{pct(v[('edge_accuracy', 'all')])} of edges right; {pct(v[('token_based_share', 'all')])} of edges rest "
                f"on a shared token (precision {v[('token_edge_precision', 'all')]:.3f}) and the rest are order-only "
                f"guesses (precision {v[('order_only_edge_precision', 'all')]:.3f}). "
                f"{pct(v[('family_exact_recovery_rate', 'all')])} of true families are recovered exactly, and "
                f"{pct(v[('sibling_pair_coassignment_rate', 'all')])} of sibling pairs are linked to the same payload.")
        except KeyError:
            pass
    if f5 is not None and len(f5):
        s5 = f5.set_index("metric")["value"]
        try:
            parts.append(f"Fan-out per parent in the true graph has median {s5['median_fan_out']:.0f}, p99 "
                         f"{s5['p99_fan_out']:.0f} and maximum {s5['max_fan_out']:.0f}; the top 1% of parents hold "
                         f"{pct(s5['share_of_children_under_top_1pct_parents'])} of children.")
        except KeyError:
            pass
    if f5s is not None and len(f5s):
        r = f5s[(f5s["edge_set"] == "all_edges") & (f5s["rule"] == "percentile")]
        q = f5s[(f5s["edge_set"] == "token_based_only") & (f5s["rule"] == "percentile")]
        if len(r) and len(q):
            r, q = r.iloc[0], q.iloc[0]
            parts.append(f"The rank correlation of fan-out between the true and reconstructed graph is "
                         f"{r['spearman_true_vs_pred']:.2f} for all edges and {q['spearman_true_vs_pred']:.2f} for "
                         f"token-based edges; percentile flags transfer with precision {r['flag_precision']:.2f} and "
                         f"recall {r['flag_recall']:.2f} for all edges ({int(r['n_false_hubs'])} false hubs) and "
                         f"precision {q['flag_precision']:.2f} and recall {q['flag_recall']:.2f} for token-based edges.")
    if g4 is not None and g4v is not None and len(g4v):
        v1 = g4.set_index(["metric", "kind"])["value"]
        v2 = g4v.set_index(["metric", "kind"])["value"]
        try:
            txt = (f"An improved linker (parent must come before child, a learned order model, one combined token-and-order "
                   f"score and a fan-out cap, all fit on training families only) moves edge accuracy from "
                   f"{pct(v1[('edge_accuracy', 'all')])} to {pct(v2[('edge_accuracy', 'all')])}; its confident edges cover "
                   f"{pct(v2[('confident_share', 'all')])} of children at precision {v2[('confident_precision', 'all')]:.3f}, "
                   f"and the largest predicted fan-out is {int(v2[('max_predicted_fan_out', 'all')])}.")
            if f5sv is not None:
                r = f5sv[(f5sv["edge_set"] == "confident_only") & (f5sv["rule"] == "percentile_relative")]
                if len(r):
                    r = r.iloc[0]
                    txt += (f" Fan-out flags built from confident edges only, each graph using its own 99th percentile, "
                            f"reach precision {r['flag_precision']:.2f} and recall {r['flag_recall']:.2f}.")
            parts.append(txt)
        except KeyError:
            pass
    return " ".join(parts) if parts else "No results available yet; run the experiment scripts first."


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    args = ap.parse_args()
    t0 = time.time()
    paths = get_paths(args.sample)
    paths.make_dirs()
    T = paths.tables
    audit, e1s, e1c = load(T, "audit.csv"), load(T, "e1_summary.csv"), load(T, "e1_by_class.csv")
    e2, unamb, claims = load(T, "e2_results.csv"), load(T, "e2_unambiguous.csv"), load(T, "e2_claims.csv")
    msum, matched = load(T, "e2_masking_summary.csv"), load(T, "e2_masking_matched.csv")
    g4, g4e = load(T, "e4_graph_metrics.csv"), load(T, "e4_edge_types.csv")
    g4p = load(T, "e4_precision_levels.csv")
    f5, f5b = load(T, "e5_fanout_summary.csv"), load(T, "e5_fanout_homogeneity.csv")
    f5s = load(T, "e5_fanout_survival.csv")
    g4v, g4ev = load(T, "e4_graph_metrics_v2.csv"), load(T, "e4_edge_types_v2.csv")
    g4pv, f5sv = load(T, "e4_precision_levels_v2.csv"), load(T, "e5_fanout_survival_v2.csv")

    def rel(p) -> str:
        return os.path.relpath(p, paths.report).replace(os.sep, "/")

    out = ["# What Survives Redaction? - results summary", "",
           "_Auto-generated by `src/report_tables.py`. Tables contain only row IDs, kinds, token class names and counts._", "",
           "## Results", "", results_paragraph(e1s, e2, unamb, claims, msum, matched, g4, f5, f5s, g4v, f5sv), ""]

    out += ["## Data audit", ""]
    if audit is not None:
        out += [md_table(audit[audit["section"].isin(["rows", "parents", "tokens"])], ".4g"), ""]
        bad = audit[audit["flag"] == "MISMATCH"]
        if len(bad):
            out += ["**Audited values differing from the stated ones** (e.g. a link whose parent is not a payload "
                    "is excluded from scoring):", "", md_table(bad, ".4g"), ""]
    else:
        out += ["_audit.csv not found (run prepare.py)._", ""]

    out += ["## E1 - which links share a surviving token", ""]
    if e1s is not None:
        out += ["`frac_no_shared_token` is claim 1 only. It does not say the link cannot be recovered by other "
                "means.", "", md_table(e1s), ""]
        if e1c is not None:
            top = (e1c[e1c["child_kind"] == "all"].nlargest(12, "frac_links_class_shared")
                   [["token_class", "n_links_class_shared", "frac_links_class_shared",
                     "frac_links_sole_carrier", "share_of_shared_token_instances"]])
            out += ["Top token classes carrying a shared token (all child kinds; full table in e1_by_class.csv):", "",
                    md_table(top), ""]
        out += [f"![E1]({rel(paths.figures / 'e1_by_class.png')})", ""]
    else:
        out += ["_Not run._", ""]

    out += ["## E2 - parent recovery", ""]
    if e2 is not None:
        out += ["Test split (family-disjoint), 95% bootstrap CIs. `R_random` = random linkage over all payloads. "
                "Strata use any shared indexed token (E1 definition) and are a reporting split only.", "",
                md_table(e2), "", f"![E2]({rel(paths.figures / 'e2_recovery.png')})", ""]
        if unamb is not None:
            out += ["Token-IDF answering only when its top payload is unique (no tuned threshold):", "",
                    md_table(unamb), ""]
        if claims is not None:
            out += ["Three different 'not recovered' claims (95% Wilson intervals; none shows fundamental "
                    "unrecoverability):", "", md_table(claims), ""]
    else:
        out += ["_Not run._", ""]

    out += ["## E2 - which redactions matter", ""]
    if msum is not None:
        out += [md_table(msum), "", f"![masking]({rel(paths.figures / 'e2_masking.png')})", ""]
        if matched is not None and len(matched):
            out += ["Drop-class vs matched random removal (`excess_loss` > 0: dropping the class hurts more than "
                    "removing the same share of tokens at random):", "", md_table(matched), ""]
    else:
        out += ["_Not run._", ""]

    out += ["## E4 - reconstructed network", ""]
    if g4 is not None:
        out += ["Every test child (all children of the held-out test families) is linked to exactly one payload: "
                "its unique top token-IDF payload; if several tie, the tied payload nearest the ID-order prediction; "
                "if no payload shares a token, the payload nearest the ID-order prediction (an order-only guess). "
                "Ties are broken deterministically, so numbers can differ slightly from the expectation-based method C. "
                "The figure shows randomly sampled families (not hand-picked); labels are row IDs only.", ""]
        if g4e is not None:
            out += [md_table(g4e), ""]
        if g4p is not None:
            out += ["Precision and recall at four levels (edge, parent node, exact family, sibling pair), for all edges and for token-based edges only. Recall always uses all test children, so the token-only rows show precision bought at the cost of coverage:", "", md_table(g4p), ""]
        out += [md_table(g4), "", f"![E4]({rel(paths.figures / 'e4_reconstructed_graph.png')})", ""]
    else:
        out += ["_Not run._", ""]

    if g4v is not None:
        out += ["## E4b - improved linker (v2)", "",
                "Same test children as E4. Candidates are only payloads earlier in ID order; a learned gap model and "
                "a logistic token-and-order score (one model per child kind, fit on a sample of training children) "
                "pick the parent; `confident` edges have softmax confidence >= tau, where tau is chosen on held-out "
                "training children to reach the target precision; a fan-out cap (a high percentile of training-family "
                "fan-out) moves children off overloaded payloads. The baseline results above are unchanged and remain "
                "the baseline.", ""]
        if g4ev is not None:
            out += [md_table(g4ev), ""]
        if g4pv is not None:
            out += [md_table(g4pv), ""]
        out += [md_table(g4v), "", f"![E4b]({rel(paths.figures / 'e4_reconstructed_graph_v2.png')})", ""]

    out += ["## E5 - fan-out audit", ""]
    if f5 is not None:
        out += ["Fan-out k = number of children of a payload (true graph, all links). Flags: percentile rule "
                "(k above the chosen percentile) and z-score rule. Homogeneity is structural only: the kind mix "
                "and the mix of token classes across a group's children. No tag or text content is used, so a flag "
                "means unusual size or mix, not a policy violation.", "", md_table(f5), ""]
        if f5b is not None:
            out += ["Group homogeneity by fan-out bucket, and for flagged vs unflagged parents:", "", md_table(f5b), ""]
        if f5s is not None:
            out += ["Does the fan-out picture survive redaction? True vs reconstructed fan-out on the test families, "
                    "flags thresholded on the true test graph (n_false_hubs = flagged in the reconstruction only):", "",
                    md_table(f5s), ""]
        if f5sv is not None:
            out += ["Same check with the improved linker's edges (v2). `confident_only` keeps edges with confidence >= tau; `percentile_relative` flags the top percentile of each graph by its own fan-out:", "", md_table(f5sv), ""]
        out += [f"![E5]({rel(paths.figures / 'e5_fanout.png')})", ""]
    else:
        out += ["_Not run._", ""]

    out += ["## Limitations", ""] + [f"- {x}" for x in LIMITATIONS] + [""]
    dest = paths.report / "summary.md"
    dest.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {dest}")
    print_resources(t0, "report_tables")


if __name__ == "__main__":
    main()