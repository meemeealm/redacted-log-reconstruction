"""Shared helpers: paths, seeding, token regex, artifact loading, split, resource reporting."""
from __future__ import annotations

import argparse
import gc
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent

# Indexed entity tokens only. Bare [REDACTED:runtime_identifier] (no index) is NOT matched.
TOKEN_RE = re.compile(r"\[(REDACTED:[a-z_]+:\d+|CREDENTIAL \d+|SERVICE \d+ URL \d+)\]")

KIND_NAMES = {0: "payload", 1: "recovered_text", 2: "response", 3: "other"}
KIND_CODES = {v: k for k, v in KIND_NAMES.items()}
CHILD_KINDS = (1, 2)  # recovered_text, response
DEFAULT_HUB_THRESHOLD = 1000


# --------------------------------------------------------------------------- paths
@dataclass(frozen=True)
class Paths:
    artifacts: Path
    outputs: Path
    tables: Path
    figures: Path
    report: Path

    @property
    def rows_file(self) -> Path:
        return self.artifacts / "rows.parquet"

    @property
    def matrix_file(self) -> Path:
        return self.artifacts / "matrix.npz"

    @property
    def tokens_file(self) -> Path:
        return self.artifacts / "tokens.parquet"

    @property
    def meta_file(self) -> Path:
        return self.artifacts / "meta.json"

    def make_dirs(self) -> None:
        for d in (self.artifacts, self.outputs, self.tables, self.figures, self.report):
            d.mkdir(parents=True, exist_ok=True)


def get_paths(sample: int | None = None) -> Paths:
    """Smoke-test mode (--sample) uses separate *_smoke directories so full results are safe."""
    s = "_smoke" if sample else ""
    out = ROOT / f"outputs{s}"
    return Paths(ROOT / f"artifacts{s}", out, out / "tables", out / "figures", ROOT / f"report{s}")


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sample", type=int, default=None,
                   help="smoke test: use only the first N rows (writes to *_smoke directories)")
    p.add_argument("--seed", type=int, default=0, help="random seed (default 0)")


def seed_everything(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def require_file(path: Path, hint: str) -> None:
    if not path.exists():
        sys.exit(f"ERROR: required file not found: {path}\n       Run `{hint}` first.")


def prepare_hint(sample: int | None) -> str:
    return "python src/prepare.py" + (f" --sample {sample}" if sample else "")


# --------------------------------------------------------------------------- tokens
def token_class(tok: str) -> str:
    """Class name of a token string (the regex group, without brackets)."""
    if tok.startswith("REDACTED:"):
        return tok.split(":")[1]
    if tok.startswith("CREDENTIAL"):
        return "CREDENTIAL"
    if tok.startswith("SERVICE"):
        return "SERVICE"
    return "other"


def idf_weights(df: np.ndarray, n_rows: int) -> np.ndarray:
    """IDF over all rows: log(N / df). float32."""
    return np.log(n_rows / np.maximum(df, 1)).astype(np.float32)


def token_ok_mask(df: np.ndarray, hub_threshold: int) -> np.ndarray:
    """Tokens usable for scoring: present and not a hub."""
    return (df >= 1) & (df <= hub_threshold)


# --------------------------------------------------------------------------- loading
@dataclass
class Data:
    rows: pd.DataFrame      # id_str, id_num (int64), kind (int8), parent (int32 row index or -1)
    X: sp.csr_matrix        # rows x tokens, float32 binary
    tokens: pd.DataFrame    # token, cls, df
    paths: Paths


def load_data(sample: int | None = None) -> Data:
    paths = get_paths(sample)
    hint = prepare_hint(sample)
    for f in (paths.rows_file, paths.matrix_file, paths.tokens_file):
        require_file(f, hint)
    rows = pd.read_parquet(paths.rows_file)
    tokens = pd.read_parquet(paths.tokens_file)
    X = sp.load_npz(paths.matrix_file).tocsr()
    if sample is not None and sample < len(rows):
        rows = rows.iloc[:sample].reset_index(drop=True)
        X = X[:sample]
        par = rows["parent"].to_numpy().copy()
        par[par >= sample] = -1           # links leaving the sample become orphans
        rows["parent"] = par.astype(np.int32)
        tokens = tokens.copy()
        tokens["df"] = np.bincount(X.indices, minlength=len(tokens)).astype(np.int32)
    return Data(rows, X, tokens, paths)


def child_rows(rows: pd.DataFrame) -> np.ndarray:
    """Row indices of scorable children: recovered_text/response with a payload parent."""
    parent = rows["parent"].to_numpy()
    kind = rows["kind"].to_numpy()
    ok = (parent >= 0) & np.isin(kind, CHILD_KINDS)
    ok &= kind[np.where(parent >= 0, parent, 0)] == 0
    return np.flatnonzero(ok)


def payload_rows(rows: pd.DataFrame) -> np.ndarray:
    return np.flatnonzero(rows["kind"].to_numpy() == 0)


def build_postings(X: sp.csr_matrix, payload_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverted index token -> payload rows, as (indptr, indices) with ORIGINAL row indices."""
    sub = X[payload_idx]
    sub_t = sub.T.tocsr()                       # tokens x payloads
    del sub
    indices = payload_idx[sub_t.indices].astype(np.int32)
    return sub_t.indptr.copy(), indices


# --------------------------------------------------------------------------- split
@dataclass
class EvalSplit:
    fit: dict[int, np.ndarray]     # all children of training families (for isotonic fit)
    train: dict[int, np.ndarray]   # sampled training children (window selection)
    test: dict[int, np.ndarray]    # sampled test children (reported)


def make_split(rows: pd.DataFrame, n_eval: int, seed: int, test_frac: float = 0.2) -> EvalSplit:
    """80/20 split by parent family; no parent's children appear on both sides."""
    rng = np.random.default_rng(seed)
    parent = rows["parent"].to_numpy()
    kind = rows["kind"].to_numpy()
    kids = child_rows(rows)
    families = np.unique(parent[kids])
    perm = rng.permutation(families)
    n_test = int(round(test_frac * len(perm))) if len(perm) > 1 else 0
    is_test_family = np.zeros(len(rows), dtype=bool)
    is_test_family[perm[:n_test]] = True
    fit, train, test = {}, {}, {}
    for k in CHILD_KINDS:
        kk = kids[kind[kids] == k]
        in_test = is_test_family[parent[kk]]
        tr_all, te_all = kk[~in_test], kk[in_test]
        fit[k] = tr_all
        train[k] = np.sort(rng.choice(tr_all, size=min(n_eval, tr_all.size), replace=False)) if tr_all.size else tr_all
        test[k] = np.sort(rng.choice(te_all, size=min(n_eval, te_all.size), replace=False)) if te_all.size else te_all
    return EvalSplit(fit, train, test)


# --------------------------------------------------------------------------- resources
def peak_memory_mb() -> float:
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024
    except ImportError:
        try:
            import psutil
            info = psutil.Process().memory_info()
            return getattr(info, "peak_wset", info.rss) / (1024 ** 2)
        except ImportError:
            return float("nan")


def print_resources(t0: float, script: str) -> None:
    print(f"[{script}] elapsed {time.time() - t0:.1f} s | peak memory {peak_memory_mb():.0f} MB")


def release() -> None:
    gc.collect()
