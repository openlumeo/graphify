"""Opt-in AOT-verified Nytro kernel backend for Graphify (`GRAPHIFY_USE_NYTRO=auto|1|0`).

Provides zero-lock-in, 1-line-reversible acceleration for Graphify's heaviest
CPU & memory bottlenecks while preserving byte-for-byte determinism and stock
fallback whenever `nytro` is absent or disabled:

  1. `louvain_communities_nytro`   — bit-exact drop-in for NetworkX >= 3.7 Louvain
  2. `betweenness_centrality_nytro` — bit-exact drop-in for NetworkX >= 3.5 Brandes BC (zero NumPy)
  3. `minhash_batch_nytro`          — bit-exact parallel batch MinHash (zero NumPy)
  4. `count_words_bytes`            — zero-allocation exact UTF-8 word counter
  5. `jaro_winkler_batch_nytro` / `damerau_levenshtein_le1_nytro` — RapidFuzz-exact metrics

Environment toggle:
  - `GRAPHIFY_USE_NYTRO=auto` (default): use Nytro when `nytro>=4.5.0` is installed
  - `GRAPHIFY_USE_NYTRO=1`: force-enable Nytro
  - `GRAPHIFY_USE_NYTRO=0`: disable Nytro (100% stock Graphify behavior)
"""

from __future__ import annotations

import array as _array
import os
import random
from typing import Any, Sequence

_MODS: tuple[Any, Any] | None = None
_MODS_CHECKED = False


def _load_nytro() -> tuple[Any, Any] | None:
    global _MODS, _MODS_CHECKED
    if not _MODS_CHECKED:
        _MODS_CHECKED = True
        try:
            from nytro.stdlib import graph as _ng, text as _nt

            if (
                hasattr(_ng, "louvain_one_level_csr_f64")
                and hasattr(_ng, "brandes_betweenness_csr_f64")
                and hasattr(_ng, "minhash_batch_shingles_u32")
                and hasattr(_nt, "count_words_utf8_u8")
                and hasattr(_nt, "jaro_winkler_batch")
            ):
                _MODS = (_ng, _nt)
        except Exception:
            _MODS = None
    return _MODS


def is_enabled() -> bool:
    """Return True when Nytro acceleration is active for the current process."""
    flag = os.environ.get("GRAPHIFY_USE_NYTRO", "auto").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return False
    return _load_nytro() is not None


# ---------------------------------------------------------------------------
# 1. Exact UTF-8 Word Counter (Zero Temporary String / Token-List Allocations)
# ---------------------------------------------------------------------------


def count_words_bytes(raw: bytes | bytearray | memoryview) -> int | None:
    """Exact parity with `len(raw.decode('utf-8', errors='ignore').split())`."""
    if not is_enabled():
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    return int(mods[1].count_words_utf8_u8(raw))


# ---------------------------------------------------------------------------
# 2. Bit-Exact Brandes Unweighted Betweenness Centrality (Zero NumPy)
# ---------------------------------------------------------------------------


def betweenness_centrality_nytro(G: Any, k: int | None, seed: int) -> dict[Any, float] | None:
    """Bit-for-bit identical to `nx.betweenness_centrality(G, k=k, seed=seed)` (>= 3.5)."""
    if not is_enabled():
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    ng = mods[0]

    nodes = list(G)
    n = len(nodes)
    if n == 0:
        return {}
    if k == n:
        k = None

    idx_map = dict(zip(nodes, range(n)))
    g_adj = G._adj
    indptr = _array.array("q", [0])
    indices = _array.array("q")
    for u in nodes:
        indices.extend(map(idx_map.__getitem__, g_adj[u]))
        indptr.append(len(indices))

    if len(indices) == 0:
        return {u: 0.0 for u in nodes}

    if k is None:
        sources = _array.array("q", range(n))
    else:
        sources = _array.array("q", (idx_map[v] for v in random.Random(seed).sample(nodes, k)))

    raw = ng.brandes_betweenness_csr_f64(indptr, indices, sources, num_nodes=n)
    targets = n - 1
    if targets >= 2:
        if k is None:
            scale = 1.0 / (targets * (targets - 1))
            return {nodes[i]: raw[i] * scale for i in range(n)}
        source_scale = 1.0 / ((k - 1) * (targets - 1))
        other_scale = 1.0 / (k * (targets - 1))
        sampled = set(sources)
        return {
            nodes[i]: raw[i] * (source_scale if i in sampled else other_scale)
            for i in range(n)
        }
    return {nodes[i]: float(raw[i]) for i in range(n)}


# ---------------------------------------------------------------------------
# 3. Bit-Exact Louvain Community Detection (NetworkX >= 3.7 Parity)
# ---------------------------------------------------------------------------


def louvain_communities_nytro(
    G: Any,
    *,
    resolution: float = 1.0,
    threshold: float = 0.0000001,
    max_level: int | None = None,
    seed: int | None = None,
) -> list[set[Any]] | None:
    """Bit-exact drop-in for `graphify._louvain.louvain_communities` (nx >= 3.7)."""
    if not is_enabled():
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    ng = mods[0]

    from graphify._louvain import _aggregate, _degrees, _singleton_modularity

    nodes = list(G)
    n0 = len(nodes)
    if not any(G._adj.values()):
        return [{u} for u in nodes]

    rng = random.Random(seed)
    index = dict(zip(nodes, range(n0)))
    g_adj = G._adj

    # Level-0 adjacency built in exact NetworkX edge-arrival order
    adj: list[dict[int, float]] = [{} for _ in range(n0)]
    seen: set[Any] = set()
    for u in nodes:
        iu = index[u]
        au = adj[iu]
        for v, dd in g_adj[u].items():
            if v not in seen:
                w = float(dd.get("weight", 1))
                iv = index[v]
                au[iv] = w
                adj[iv][iu] = w
        seen.add(u)
    del seen

    deg0: list[float] = []
    for u in nodes:
        nb = g_adj[u]
        d = sum(dd.get("weight", 1) for dd in nb.values())
        deg0.append(float(d + (u in nb and nb[u].get("weight", 1))))
    m = sum(deg0) / 2.0
    if m <= 0.0:
        return [{u} for u in nodes]
    mod = float(_singleton_modularity(adj, deg0, resolution))
    orig = list(range(n0))

    mod_kernel = ng.get_louvain_modularity_csr_f64()

    def _run_level(cur_adj: list[dict[int, float]]) -> tuple[list[int], int, int, list[float], _array.array, _array.array, _array.array, _array.array]:
        nc = len(cur_adj)
        degs = [float(x) for x in _degrees(cur_adj)]
        ip = _array.array("q", [0])
        ix = _array.array("q")
        wt = _array.array("d")
        sl = _array.array("d", [0.0]) * nc
        for i, nb in enumerate(cur_adj):
            for v, w in nb.items():
                if v == i:
                    sl[i] = float(w)
                else:
                    ix.append(v)
                    wt.append(float(w))
            ip.append(len(ix))
        rn = list(range(nc))
        rng.shuffle(rn)
        if not ix:
            return list(range(nc)), nc, 0, degs, sl, ip, ix, wt
        com_a, kc, imp = ng.louvain_one_level_csr_f64(
            ip, ix, wt, _array.array("d", degs), _array.array("q", rn),
            float(m), float(resolution), 256,
        )
        return list(com_a), int(kc), int(imp), degs, sl, ip, ix, wt

    com, kc, _, degs, sl, ip, ix, wt = _run_level(adj)
    improvement = True
    last: tuple[list[int], int] | None = None
    yielded = 0
    while improvement:
        orig = [com[c] for c in orig]
        last = (orig, kc)
        yielded += 1
        if max_level is not None and yielded >= max_level:
            break
        if ix:
            comm_in = _array.array("d", [0.0]) * kc
            comm_deg = _array.array("d", [0.0]) * kc
            new_mod = float(
                mod_kernel(
                    memoryview(ip),
                    memoryview(ix),
                    memoryview(wt),
                    memoryview(_array.array("d", degs)),
                    memoryview(sl),
                    memoryview(_array.array("q", com)),
                    kc,
                    float(resolution),
                    memoryview(comm_in),
                    memoryview(comm_deg),
                )
            )
        else:
            new_mod = mod
        if new_mod - mod <= threshold:
            break
        mod = new_mod
        adj = _aggregate(adj, com, kc)
        com, kc, imp_flag, degs, sl, ip, ix, wt = _run_level(adj)
        improvement = bool(imp_flag)

    assert last is not None
    final, count = last
    out: list[set[Any]] = [set() for _ in range(count)]
    for i, c in enumerate(final):
        out[c].add(nodes[i])
    return out


# ---------------------------------------------------------------------------
# 4. Bit-Exact Batch MinHash (Zero Per-Shingle Python / NumPy Loop)
# ---------------------------------------------------------------------------


def minhash_batch_nytro(
    texts: Sequence[str],
    a_coeffs: Sequence[int],
    b_coeffs: Sequence[int],
    *,
    shingle_k: int = 3,
    strip_spaces: bool = True,
) -> Any | None:
    """Compute exact `datasketch`/`_minhash`-compatible signatures for a batch of labels."""
    if not is_enabled():
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    return mods[0].minhash_batch_shingles_u32(
        texts, a_coeffs, b_coeffs, shingle_k=shingle_k, strip_spaces=strip_spaces,
    )


# ---------------------------------------------------------------------------
# 5. Exact RapidFuzz-Compatible Jaro / Jaro-Winkler / Damerau-Levenshtein <= 1
# ---------------------------------------------------------------------------


def jaro_winkler_batch_nytro(
    strings: Sequence[str],
    pair_a: Sequence[int],
    pair_b: Sequence[int],
    pair_winkler: Sequence[int],
) -> Any | None:
    if not is_enabled():
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    return mods[1].jaro_winkler_batch(strings, pair_a, pair_b, pair_winkler)


def jaro_similarity_nytro(a: str, b: str) -> float | None:
    if not is_enabled():
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    return float(mods[1].jaro_similarity(a, b))


def jaro_winkler_similarity_nytro(a: str, b: str) -> float | None:
    if not is_enabled():
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    return float(mods[1].jaro_winkler_similarity(a, b))


def damerau_levenshtein_le1_nytro(a: str, b: str) -> bool | None:
    if not is_enabled():
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    return bool(mods[1].damerau_levenshtein_le1(a, b))
