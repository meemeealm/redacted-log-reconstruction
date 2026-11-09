#!/usr/bin/env python
"""Stream swarm_traces.jsonl once and save compact artifacts + audit.csv.

SAFETY: `text` is only passed to a regex and then dropped. It is never printed,
logged, saved, executed, rendered or fetched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from array import array
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import (DEFAULT_HUB_THRESHOLD, KIND_CODES, KIND_NAMES, TOKEN_RE, add_common_args,
                    get_paths, print_resources, token_class)

EXPECTED = {
    "total_rows": 189579, "payload": 91037, "recovered_text": 75534, "response": 23008,
    "rows_with_parent_id": 61125, "orphans": 189579 - 61125,
}


def digits_to_int(s: str) -> int:
    d = "".join(ch for ch in s if ch.isdigit())
    return int(d) if d else -1


def parse_jsonl(path: Path, limit: int | None):
    """Single streaming pass. Returns compact arrays; text never leaves this function."""
    tok2id: dict[str, int] = {}
    indices = array("i")
    indptr = array("q", [0])
    id_str: list[str] = []
    id_num, parent_num, kind = array("q"), array("q"), array("b")
    n_bad = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if limit is not None and len(id_str) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                n_bad += 1
                continue
            if not isinstance(obj, dict):
                n_bad += 1
                continue
            rid = str(obj.get("id", ""))
            kcode = KIND_CODES.get(str(obj.get("kind", "")), 3)
            pid = obj.get("parent_id")
            text = obj.get("text")
            found = TOKEN_RE.findall(text) if isinstance(text, str) else []
            del obj, text, line                       # discard text immediately
            ids = sorted({tok2id.setdefault(t, len(tok2id)) for t in found})
            indices.extend(ids)
            indptr.append(len(indices))
            id_str.append(rid)
            id_num.append(digits_to_int(rid))
            kind.append(kcode)
            parent_num.append(digits_to_int(str(pid)) if pid not in (None, "") else -1)
            if len(id_str) % 25000 == 0:
                print(f"  parsed {len(id_str):,} rows")
    tokens = list(tok2id)
    del tok2id
    return id_str, id_num, parent_num, kind, indices, indptr, tokens, n_bad


def resolve_parents(id_num: np.ndarray, parent_num: np.ndarray) -> tuple[np.ndarray, int]:
    """Map parent id numbers to row indices; returns (parent index or -1, dangling count)."""
    if len(id_num) == 0:
        return np.zeros(0, np.int32), 0
    order = np.argsort(id_num, kind="stable")
    sorted_ids = id_num[order]
    pos = np.clip(np.searchsorted(sorted_ids, parent_num), 0, len(sorted_ids) - 1)
    found = (parent_num >= 0) & (sorted_ids[pos] == parent_num)
    parent_idx = np.where(found, order[pos], -1).astype(np.int32)
    return parent_idx, int(((parent_num >= 0) & ~found).sum())


def build_audit(rows: pd.DataFrame, tokens: pd.DataFrame, X: sp.csr_matrix, parent_num: np.ndarray,
                n_bad: int, n_dangling: int, hub_thr: int, check: bool) -> pd.DataFrame:
    kind = rows["kind"].to_numpy()
    parent = rows["parent"].to_numpy()
    id_num = rows["id_num"].to_numpy()
    n = len(rows)
    recs: list[dict] = []

    def add(section: str, metric: str, value, expected=None, tol: float = 0.0) -> None:
        flag = ""
        if expected is not None:
            flag = ("ok" if abs(float(value) - float(expected)) <= tol else "MISMATCH") if check else "n/a (sample)"
        recs.append({"section": section, "metric": metric, "value": value,
                     "expected": "" if expected is None else expected, "flag": flag})

    add("rows", "total_rows", n, EXPECTED["total_rows"])
    for k in (0, 1, 2):
        add("rows", f"kind_{KIND_NAMES[k]}", int((kind == k).sum()), EXPECTED[KIND_NAMES[k]])
    add("rows", "kind_other", int((kind == 3).sum()), 0)
    add("rows", "skipped_unparseable_lines", n_bad, 0)

    n_parent_set = int((parent_num >= 0).sum())
    resolved = parent >= 0
    add("parents", "rows_with_parent_id", n_parent_set, EXPECTED["rows_with_parent_id"])
    add("parents", "orphans_no_parent_id", n - n_parent_set, EXPECTED["orphans"])
    add("parents", "dangling_parents", n_dangling, 0)
    add("parents", "parent_id_set_on_payload_rows", int(((parent_num >= 0) & (kind == 0)).sum()), 0)
    for k in (1, 2):
        add("parents", f"linked_children_{KIND_NAMES[k]}", int((resolved & (kind == k)).sum()))
    for k in (0, 1, 2):
        add("parents", f"orphans_{KIND_NAMES[k]}", int(((parent_num < 0) & (kind == k)).sum()))
    ci = np.flatnonzero(resolved)
    add("parents", "link_parent_not_payload", int((kind[parent[ci]] != 0).sum()), 0)
    add("parents", "link_parent_id_not_less_than_child", int((id_num[parent[ci]] >= id_num[ci]).sum()), 0)
    add("parents", "link_depth_gt_1", int((parent[parent[ci]] >= 0).sum()), 0)
    add("parents", "duplicate_ids", int(n - len(np.unique(id_num))), 0)
    add("parents", "distinct_parents_with_children", int(len(np.unique(parent[ci]))))

    df = tokens["df"].to_numpy()
    n_tok = len(tokens)
    add("tokens", "unique_indexed_tokens", n_tok)
    add("tokens", "token_occurrences_nnz", int(X.nnz))
    n_single = int((df == 1).sum())
    add("tokens", "singleton_tokens_df_eq_1", n_single)
    add("tokens", "fraction_singleton_tokens", round(n_single / max(n_tok, 1), 4), 0.61, 0.01)
    add("tokens", f"hub_tokens_df_gt_{hub_thr}", int((df > hub_thr).sum()), 32)
    nnz_row = np.diff(X.indptr)
    for k in (0, 1, 2):
        m = kind == k
        add("tokens", f"rows_with_no_token_{KIND_NAMES[k]}", int((nnz_row[m] == 0).sum()))
        add("tokens", f"mean_tokens_per_row_{KIND_NAMES[k]}", round(float(nnz_row[m].mean()) if m.any() else 0.0, 3))
    for cls in sorted(tokens["cls"].unique()):
        sub = tokens[tokens["cls"] == cls]
        add("token_class", f"{cls}:unique_tokens", int(len(sub)))
        add("token_class", f"{cls}:occurrences", int(sub["df"].sum()))
        add("token_class", f"{cls}:singleton_tokens", int((sub["df"] == 1).sum()))
        add("token_class", f"{cls}:hub_tokens", int((sub["df"] > hub_thr).sum()))
    return pd.DataFrame(recs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", default="data/swarm_traces.jsonl", help="path to swarm_traces.jsonl")
    ap.add_argument("--hub-threshold", type=int, default=DEFAULT_HUB_THRESHOLD,
                    help="df above which a token is a hub (audit only)")
    add_common_args(ap)
    args = ap.parse_args()
    t0 = time.time()
    paths = get_paths(args.sample)
    paths.make_dirs()
    src = Path(args.input)
    if not src.exists():
        sys.exit(f"ERROR: input file not found: {src}\n       Pass --input path/to/swarm_traces.jsonl")

    print(f"Streaming {src} (limit={args.sample}) ...")
    id_str, id_num, parent_num, kind, indices, indptr, tokens, n_bad = parse_jsonl(src, args.sample)
    n_rows, n_tok = len(id_str), len(tokens)
    if n_rows == 0:
        sys.exit("ERROR: no rows parsed.")

    id_num_np = np.frombuffer(id_num, dtype=np.int64).copy()
    parent_num_np = np.frombuffer(parent_num, dtype=np.int64).copy()
    kind_np = np.frombuffer(kind, dtype=np.int8).copy()
    parent_idx, n_dangling = resolve_parents(id_num_np, parent_num_np)

    idx_np = np.frombuffer(indices, dtype=np.intc).astype(np.int32)
    ptr_np = np.frombuffer(indptr, dtype=np.int64)
    ptr_np = ptr_np.astype(np.int32) if ptr_np[-1] < 2**31 - 1 else ptr_np.copy()
    del indices, indptr
    X = sp.csr_matrix((np.ones(idx_np.size, np.float32), idx_np, ptr_np), shape=(n_rows, n_tok))
    df = np.bincount(X.indices, minlength=n_tok).astype(np.int32)

    rows = pd.DataFrame({"id_str": id_str, "id_num": id_num_np, "kind": kind_np,
                         "parent": parent_idx})
    tok_df = pd.DataFrame({"token": tokens, "cls": [token_class(t) for t in tokens], "df": df})
    rows.to_parquet(paths.rows_file, index=False)
    tok_df.to_parquet(paths.tokens_file, index=False)
    sp.save_npz(paths.matrix_file, X, compressed=True)
    paths.meta_file.write_text(json.dumps({"n_rows": n_rows, "n_tokens": n_tok, "nnz": int(X.nnz),
                                           "sample": args.sample, "input": str(src)}, indent=2))

    audit = build_audit(rows, tok_df, X, parent_num_np, n_bad, n_dangling,
                        args.hub_threshold, check=args.sample is None)
    audit.to_csv(paths.tables / "audit.csv", index=False)

    print(f"rows={n_rows:,} tokens={n_tok:,} nnz={X.nnz:,} skipped_lines={n_bad}")
    bad = audit[audit["flag"] == "MISMATCH"]
    if args.sample is not None:
        print("NOTE: sample mode - expected-count comparison skipped.")
    for _, r in bad.iterrows():
        print(f"WARNING: {r['section']}/{r['metric']} = {r['value']} (expected {r['expected']})")
    if args.sample is None and bad.empty:
        print("All audited numbers match the stated values.")
    print(f"Wrote artifacts to {paths.artifacts} and {paths.tables / 'audit.csv'}")
    print_resources(t0, "prepare")


if __name__ == "__main__":
    main()
