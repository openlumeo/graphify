"""Verification tests for Graphify's opt-in Nytro backend (`GRAPHIFY_USE_NYTRO=auto|1|0`)."""

from __future__ import annotations

import os
from pathlib import Path

import networkx as nx

from graphify import analyze, dedup, detect, nytro_backend
from graphify._louvain import louvain_communities


def test_toggle_off_disables_nytro(monkeypatch) -> None:
    monkeypatch.setenv("GRAPHIFY_USE_NYTRO", "0")
    assert nytro_backend.is_enabled() is False
    assert nytro_backend.count_words_bytes(b"hello world") is None


def test_louvain_and_betweenness_bit_exact_toggle_parity(monkeypatch) -> None:
    G = nx.barbell_graph(12, 3)
    for i, (u, v) in enumerate(G.edges()):
        G[u][v]["weight"] = 1.0 + (i % 3) * 0.5

    monkeypatch.setenv("GRAPHIFY_USE_NYTRO", "0")
    c_stock = louvain_communities(G, resolution=1.0, seed=42)
    bc_stock = analyze._betweenness_centrality(G, k=None, seed=42)

    monkeypatch.setenv("GRAPHIFY_USE_NYTRO", "1")
    c_nyt = louvain_communities(G, resolution=1.0, seed=42)
    bc_nyt = analyze._betweenness_centrality(G, k=None, seed=42)

    assert c_nyt == c_stock
    assert list(bc_nyt.items()) == list(bc_stock.items())


def test_count_words_exact_toggle_parity(tmp_path: Path, monkeypatch) -> None:
    f = tmp_path / "sample.py"
    raw = b"def foo():\n  return 'bar\x1cbaz'\n# \xff\xfe invalid utf8\n" + "हिंदी\u3000日本語\n".encode("utf-8")
    f.write_bytes(raw)

    monkeypatch.setenv("GRAPHIFY_USE_NYTRO", "0")
    wc_stock = detect.count_words(f)
    monkeypatch.setenv("GRAPHIFY_USE_NYTRO", "1")
    wc_nyt = detect.count_words(f)
    assert wc_nyt == wc_stock


def test_dedup_exact_toggle_parity(monkeypatch) -> None:
    nodes = [
        {"id": "n1", "label": "Graph Community Detector", "file_type": "concept", "source_file": "a.md"},
        {"id": "n2", "label": "Graph Community Detecter", "file_type": "concept", "source_file": "a.md"},
        {"id": "n3", "label": "Authentication Token Validator", "file_type": "concept", "source_file": "b.md"},
    ]
    edges = [{"source": "n1", "target": "n3", "relation": "uses", "confidence": "EXTRACTED"}]

    monkeypatch.setenv("GRAPHIFY_USE_NYTRO", "0")
    n_stock, e_stock = dedup.deduplicate_entities(nodes, edges, communities={})
    monkeypatch.setenv("GRAPHIFY_USE_NYTRO", "1")
    n_nyt, e_nyt = dedup.deduplicate_entities(nodes, edges, communities={})

    assert [n["id"] for n in n_nyt] == [n["id"] for n in n_stock]
    assert e_nyt == e_stock
