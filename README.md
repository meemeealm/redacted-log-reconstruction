# What Survives Redaction? Link Recovery in Redacted Multi-Agent Traces 

Question: after identifiers in agent traces are redacted, how much parent-child structure can still be recovered, and which redactions matter most?  
Known `parent_id` links are the ground truth.

## Safety
- `text` is treated only as an opaque string for regex extraction in `src/prepare.py`. It is never executed, saved or plotted.
- Only row IDs, kinds, token class names and counts reach any output file.
- All analysis is structural. 

## Install
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Data is at `data/swarm_traces.jsonl` (or pass `--input`). 

## Run order
```bash
python src/prepare.py --input data/swarm_traces.jsonl
python src/e1_redaction.py
python src/e2_recovery.py
python src/e2_masking.py            # independent of e2_recovery.py; use the same --seed and --n-eval
python src/e4_graph.py              # reconstructed network (same --seed gives the same test families)
python src/e5_fanout.py             # fan-out audit (needs e4_graph.py)
python src/report_tables.py
```

## Smoke test (a few minutes)
Every script takes `--sample N` (first N rows) and `--seed`. Smoke mode writes to `artifacts_smoke/`,
`outputs_smoke/` and `report_smoke/`, never over full results.
```bash
python src/prepare.py --input data/swarm_traces.jsonl --sample 20000
python src/e1_redaction.py   --sample 20000
python src/e2_recovery.py    --sample 20000 --n-eval 500 --n-boot 200
python src/e2_masking.py     --sample 20000 --n-eval 500 --n-seeds 2
python src/e4_graph.py       --sample 20000
python src/e5_fanout.py      --sample 20000
python src/report_tables.py  --sample 20000
```

## What it does
- **E1** (`e1_redaction.py`): for every true link, do child and parent share an indexed token? Reports the
  headline fraction with no shared token, why (child has no tokens / parent has none / both have tokens but
  disjoint), and which token classes carry the shared tokens.
- **E2 recovery** (`e2_recovery.py`): rank candidate parent payloads for each child.
  - **A, ID order:** isotonic regression of parent ID on child ID (fit on training families); rank by ID distance.
  - **B, token-IDF:** sum of IDF of shared non-hub tokens, using an inverted index.
  - **C, tokens then order:** B's ranking first; payloads sharing no token follow, ordered by ID distance. This
    replaces the earlier hard ID window, which excluded most true parents.
  - **R, random:** uniform random ranking (exact expectation).
  - Metrics: top-1, recall@10, MRR with 95% bootstrap CIs, for all children and split by whether the true parent
    shares a token. Also coverage, precision, recall and F1 for B answering only when its top payload is unique.
- **E2 masking** (`e2_masking.py`): rerun A, B, C with a class dropped (top-k classes by usable-token share),
  all tokens dropped, child IDs shuffled, and random removal at 25/50/75%. Class-matched random removal removes
  the same fraction of tokens a class accounts for, to separate "this class matters" from "removing any tokens hurts".
- **E4 reconstructed network** (`e4_graph.py`): links every test child (all children of the held-out test
  families) to one payload and compares the rebuilt graph with the true one.
  - Edge types: `unique_token_top` (one payload has the strictly highest token-IDF), `tied_token_top_resolved_by_order`
    (ties broken by ID distance to the ID-order prediction), `order_only` (no shared token; nearest payload by ID).
  - Metrics: precision per edge type, edge accuracy, exact family recovery, sibling-pair co-assignment, and
    `e4_precision_levels.csv`: precision and recall at four levels (edge, parent node, exact family, sibling pair),
    for all edges and for token-based edges only.
  - Figure: randomly sampled families, true graph beside reconstructed graph (green = correct link, red = wrong,
    dashed = order-only guess). Labels are row IDs only. Ties are broken deterministically, so top-1 can differ
    slightly from the expectation-based method C in E2.
  - **Improved linker** (`improved_linker.py`, run by default; `--no-improved` skips it). Baseline results are
    unchanged; the improved results are written next to them with a `_v2` suffix. It (1) allows only earlier
    payloads as parents, (2) learns the gap (payloads between parent and child) on training families, (3) combines
    IDF scores split by token class group and the gap density in one logistic score per child kind, (4) picks a
    confidence threshold tau on held-out training children to reach `--target-precision` (default 0.9), giving
    the confident edges, and (5) caps fan-out at a percentile of training-family fan-out (`--cap-percentile`,
    default 99.9). Test children and labels are never used for fitting, tau or the cap. Options: `--n-train`,
    `--k-order`.
- **E5 fan-out audit** (`e5_fanout.py`, needs `e4_graph.py`):
  - Fan-out k = number of children per payload (true graph, all links), with anomaly flags: a percentile rule
    (`--pct`, default 99) and a z-score rule (`--z`, default 3).
  - Global fan-out distribution (log-log frequency and CCDF) for tail risks. No power-law fit is made.
  - Structural homogeneity of each group: kind mix and token-class mix (distinct classes, entropy), by fan-out
    bucket and for flagged vs unflagged parents. No tag or text content is used, so a flag means unusual size
    or mix, not a policy violation.
  - Survival under redaction: rank correlation, top-10 overlap, flag precision/recall and false hubs, comparing
    true and reconstructed fan-out on the test families, for all edges and for token-based edges only.
- **Report** (`report_tables.py`): collects everything into `report/summary.md`.

## Evaluation protocol and leakage controls
- Each child has one true parent among tens of thousands of payloads, so accuracy is not reported.
- Split: 80/20 by parent family, so no parent's children appear on both sides. The ID-order model is fit on
  training families; all metrics come from test families.
- IDF and the inverted index are label-free (token counts only), built from all rows; the candidate pool contains
  the test parents, as it would for an attacker holding all payloads.
- Ground-truth links are used only to score predictions and to split reported results into `shares_token` /
  `no_shared_token`. They are never used to build a prediction.
- Ties in A and B are scored as the exact expectation under random tie-breaking.

## Three different "not recovered" claims (`e2_claims.csv`)
1. No shared surviving token (child and true parent share no indexed token).
2. ID order does not single out the parent (A gives it expected top-1 probability below 0.5).
3. None of A, B, C finds the parent (expected top-1 probability below 0.5 for all).

Claim 3 only describes the methods tested. None shows a link is fundamentally unrecoverable.

## Masking details
- Removal is Bernoulli per usable child token (children carry only about 1-2 tokens, so rounding a fraction would be biased).
- `drop_all_tokens` leaves ID order only; `shuffle_child_ids` leaves tokens only.
- Matching is on the fraction of tokens, not on how informative they are.

## Output files
`artifacts/` (smoke: `artifacts_smoke/`): `rows.parquet`, `matrix.npz`, `tokens.parquet`, `meta.json`

`outputs/tables/`: `audit.csv`, `e1_summary.csv`, `e1_by_class.csv`, `e2_results.csv`, `e2_unambiguous.csv`,
`e2_claims.csv`, `e2_masking.csv` (per run), `e2_masking_summary.csv`, `e2_masking_matched.csv`,
`e4_edges.csv` (IDs and kinds only), `e4_edge_types.csv`, `e4_graph_metrics.csv`, `e4_precision_levels.csv`,
`e4_edges_v2.csv`, `e4_edge_types_v2.csv`, `e4_graph_metrics_v2.csv`, `e4_precision_levels_v2.csv`,
`e5_fanout_by_parent.csv`, `e5_fanout_summary.csv`, `e5_fanout_homogeneity.csv`, `e5_fanout_survival.csv`,
`e5_fanout_survival_v2.csv`

`outputs/figures/`: `e1_by_class.png`, `e2_recovery.png`, `e2_masking.png`, `e4_reconstructed_graph.png`, `e4_reconstructed_graph_v2.png`, `e5_fanout.png`, `e5_fanout_v2.png`

`report/summary.md`

## What was removed from the earlier version, and why
- E3 clustering: it mostly restated E1, and NMI was inflated by many singleton clusters.
- The ID-window method and its window grid: the chosen window sat at the grid edge and excluded most true parents.
- The `payloads_with_children` pool, tuned abstention thresholds and the hub-threshold table: extra complexity
  for little insight. 