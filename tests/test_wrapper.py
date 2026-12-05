"""Exercise the Windows/Linux ctypes ABI and compare retrieval with NumPy."""

import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python.hnsw_wrapper import HNSWIndex


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    vectors = rng.random((5000, 128), dtype=np.float32)
    queries = rng.random((100, 128), dtype=np.float32)
    with HNSWIndex.create(128, "l2", 24, 200, 42) as index:
        np.testing.assert_array_equal(index.add_batch(vectors), np.arange(len(vectors)))
        yield index, vectors, queries


def test_recall(data):
    index, vectors, queries = data
    hits = 0
    for query in queries:
        distances = np.sum((vectors - query) ** 2, axis=1)
        exact = np.argsort(distances)[:10]
        ids, dists, stats = index.search(query, 10, 128)
        hits += np.intersect1d(ids, exact).size
        np.testing.assert_allclose(dists, distances[ids], rtol=1e-6)
        assert stats["distance_computations"] > 0
    recall = hits / (10 * len(queries))
    print(f"Python recall@10 = {recall:.3f} (100 queries, efSearch=128)")
    assert recall >= 0.95


def test_round_trip(data, tmp_path):
    index, _, queries = data
    path = tmp_path / "index.hnsw"
    index.save(path)
    with HNSWIndex.load(path) as restored:
        assert restored.dim == 128
        for query in queries[:20]:
            ids, dists, _ = index.search(query, 10, 128)
            loaded_ids, loaded_dists, _ = restored.search(query, 10, 128)
            np.testing.assert_array_equal(loaded_ids, ids)
            assert loaded_dists.tobytes() == dists.tobytes()


def test_trace_and_neighbours(data):
    index, vectors, queries = data
    query = queries[0]
    ids, dists, _ = index.search(query, 10, 128)
    traced_ids, traced_dists, _, steps, truncated = index.search_trace(query, 10, 128)
    np.testing.assert_array_equal(traced_ids, ids)
    np.testing.assert_array_equal(traced_dists, dists)
    assert not truncated and steps[0]["event"] == "TRACE_ENTRY"
    assert [step["node_id"] for step in steps[-10:]] == ids.tolist()
    assert all(step["event"] == "TRACE_RESULT" for step in steps[-10:])
    seen = {}
    descent_node = steps[0]["node_id"]
    for position, step in enumerate(steps):
        if step["event"] in ("TRACE_ENTRY", "TRACE_RESULT", "TRACE_DROP_LAYER"):
            assert step["from_id"] == -1
        else:
            assert step["from_id"] in seen
            assert step["node_id"] in index.neighbours(step["from_id"], step["layer"])
        if step["event"] == "TRACE_ACCEPT" and step["layer"] > 0:
            descent_node = step["node_id"]
        if step["event"] == "TRACE_DROP_LAYER":
            assert step["node_id"] == descent_node
            assert step["dist"] == seen[descent_node]
            assert step["layer"] == steps[position - 1]["layer"] - 1
        seen[step["node_id"]] = step["dist"]
    tiny_ids, _, _, tiny, truncated = index.search_trace(query, 10, 128, trace_cap=1)
    np.testing.assert_array_equal(tiny_ids, ids)
    assert truncated and tiny == steps[:1]
    node = int(ids[0])
    links = index.neighbours(node, 0)
    assert 0 < len(links) <= 48
    assert len(set(links)) == len(links)
    assert all(0 <= other < len(vectors) and other != node for other in links)
    assert index.neighbours(node, 100).size == 0


def test_bad_input_and_close(data, tmp_path):
    index, _, queries = data
    query = queries[0]
    with pytest.raises(TypeError, match="float32"):
        index.search(query.astype(np.float64), 10, 128)
    with pytest.raises(ValueError, match="contiguous"):
        index.search(np.zeros(256, dtype=np.float32)[::2], 10, 128)
    with pytest.raises(ValueError, match="shape"):
        index.add_batch(query)
    with pytest.raises(ValueError, match="shape"):
        index.search(query[:127], 10, 128)
    with pytest.raises(ValueError, match="finite"):
        index.add_batch(np.full((1, 128), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="k must"):
        index.search(query, 0, 128)
    with pytest.raises(IndexError, match="Unknown node"):
        index.neighbours(5000)
    with pytest.raises(TypeError, match="copied"):
        copy.copy(index)
    with pytest.raises(OSError, match="Could not load"):
        HNSWIndex.load(tmp_path / "missing.hnsw")
    empty = HNSWIndex.create(128, "cosine", 8, 32, 0)
    assert empty.search(query, 10, 128)[0].size == 0
    empty.close()
    empty.close()
    with pytest.raises(RuntimeError, match="closed"):
        empty.search(query, 10, 128)
