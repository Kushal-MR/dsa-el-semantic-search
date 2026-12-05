"""Own C HNSW indexes and expose search and trace results as NumPy arrays."""

import ctypes as ct
import operator
import os
from pathlib import Path
import sys
from threading import Lock

import numpy as np


class SearchStats(ct.Structure):
    _fields_ = [("distance_computations", ct.c_uint64), ("nodes_visited", ct.c_uint64),
                ("time_us", ct.c_double)]


class TraceStep(ct.Structure):
    _fields_ = [("layer", ct.c_int), ("node_id", ct.c_int), ("event", ct.c_int),
                ("dist", ct.c_float), ("from_id", ct.c_int)]


class HNSWMemory(ct.Structure):
    _fields_ = [("vector_bytes", ct.c_uint64), ("link_bytes", ct.c_uint64)]


_EVENTS = ("TRACE_ENTRY", "TRACE_HOP", "TRACE_DROP_LAYER", "TRACE_VISIT",
           "TRACE_ACCEPT", "TRACE_RESULT")
_FLOATS = ct.POINTER(ct.c_float)
_INTS = ct.POINTER(ct.c_int)
_STATS = ct.POINTER(SearchStats)
_INDEX = ct.c_void_p
_INT_MAX = (1 << (8 * ct.sizeof(ct.c_int) - 1)) - 1


def _load_library():
    if sys.platform == "win32":
        name = "libhnsw.dll"
    elif sys.platform.startswith("linux"):
        name = "libhnsw.so"
    else:
        raise ImportError(f"HNSW shared library is unsupported on {sys.platform}")
    path = Path(__file__).resolve().parents[1] / "c" / "build" / name
    try:
        return ct.CDLL(str(path))
    except OSError as exc:
        raise ImportError(f"Cannot load {path}. Build the normal lib target in c first.") from exc


_lib = _load_library()
_search_args = [_INDEX, _FLOATS, ct.c_int, ct.c_int, _INTS, _FLOATS, _STATS]
for _name, _args, _return in (
    ("hnsw_create", [ct.c_int] * 4 + [ct.c_uint32], _INDEX),
    ("hnsw_create_with_mode", [ct.c_int] * 4 + [ct.c_uint32, ct.c_int], _INDEX),
    ("hnsw_insert", [_INDEX, _FLOATS], ct.c_int),
    ("hnsw_search", _search_args, ct.c_int),
    ("hnsw_search_trace", _search_args + [ct.POINTER(TraceStep), ct.c_int, _INTS, _INTS], ct.c_int),
    ("hnsw_get_neighbours", [_INDEX, ct.c_int, ct.c_int, _INTS, ct.c_int], ct.c_int),
    ("hnsw_mark_deleted", [_INDEX, ct.c_int], ct.c_int),
    ("hnsw_is_deleted", [_INDEX, ct.c_int], ct.c_int),
    ("hnsw_get_deleted_count", [_INDEX], ct.c_int),
    ("hnsw_get_max_level", [_INDEX], ct.c_int),
    ("hnsw_get_node_level", [_INDEX, ct.c_int], ct.c_int),
    ("hnsw_get_count", [_INDEX], ct.c_int),
    ("hnsw_get_dim", [_INDEX], ct.c_int),
    ("hnsw_memory_usage", [_INDEX], HNSWMemory),
    ("hnsw_save", [_INDEX, ct.c_char_p], ct.c_int),
    ("hnsw_load", [ct.c_char_p], _INDEX),
    ("hnsw_free", [_INDEX], None),
    ("bruteforce_search", [_FLOATS, ct.c_int, ct.c_int, ct.c_int, _FLOATS, ct.c_int,
                           _INTS, _FLOATS, _STATS], ct.c_int),
):
    _function = getattr(_lib, _name)
    _function.argtypes = _args
    _function.restype = _return


def _integer(name, value, minimum, maximum=_INT_MAX):
    try:
        value = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return value


def _path_argument(path):
    raw = os.fspath(path)
    if isinstance(raw, str):
        raw = raw.encode("mbcs") if sys.platform == "win32" else os.fsencode(raw)
    if not raw or b"\x00" in raw:
        raise ValueError("path must be nonempty and contain no NUL bytes")
    return raw


def _validate_array(array, dim, batch=False):
    if not isinstance(array, np.ndarray) or array.dtype != np.float32:
        raise TypeError("Expected a native NumPy float32 array")
    if not array.flags.c_contiguous or not array.flags.aligned:
        raise ValueError("Array must be C-contiguous and aligned")
    if array.ndim != (2 if batch else 1) or array.shape[-1] != dim:
        expected = f"(n, {dim})" if batch else f"({dim},)"
        raise ValueError(f"Expected array shape {expected}")
    if not np.isfinite(array).all():
        raise ValueError("Array must contain only finite values")


def brute_force_search(vectors, query, k):
    """Run the exact C cosine scan over the same embeddings used by the index."""
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
        raise ValueError("Vectors must be a two-dimensional NumPy array")
    count, dim = vectors.shape
    _integer("vector count", count, 0)
    _integer("dimension", dim, 1)
    k = _integer("k", k, 1)
    _validate_array(vectors, dim, batch=True)
    _validate_array(query, dim)
    ids = np.empty(min(k, count), dtype=np.intc)
    dists = np.empty(len(ids), dtype=np.float32)
    stats = SearchStats()
    found = _lib.bruteforce_search(vectors.ctypes.data_as(_FLOATS), count, dim, 1,
                                   query.ctypes.data_as(_FLOATS), k, ids.ctypes.data_as(_INTS),
                                   dists.ctypes.data_as(_FLOATS), ct.byref(stats))
    if found < 0:
        raise RuntimeError("Brute-force search failed")
    return ids[:found], dists[:found], {key: getattr(stats, key) for key, _ in stats._fields_}


class HNSWIndex:
    """An index created with create() or load(); use close() or a with block."""

    def __init__(self):
        raise TypeError("Use HNSWIndex.create() or HNSWIndex.load()")

    @classmethod
    def _open(cls, function, arguments, error):
        index = cls.__new__(cls)
        index._lock = Lock()
        index._handle = function(*arguments)
        if not index._handle:
            raise error
        index._dim = _lib.hnsw_get_dim(index._handle)
        return index

    @property
    def dim(self):
        return self._dim

    @property
    def count(self):
        with self._lock:
            return _lib.hnsw_get_count(self._require_open())

    @classmethod
    def create(cls, dim, metric, M, ef_construction, seed):
        dim = _integer("dim", dim, 1)
        M = _integer("M", M, 2, _INT_MAX // 2)
        ef_construction = _integer("ef_construction", ef_construction, M)
        seed = _integer("seed", seed, 0, (1 << 32) - 1)
        if isinstance(metric, str):
            if metric not in ("l2", "cosine"):
                raise ValueError("metric must be 'l2', 'cosine', 0, or 1")
            metric = int(metric == "cosine")
        metric = _integer("metric", metric, 0, 1)
        return cls._open(_lib.hnsw_create, (dim, metric, M, ef_construction, seed),
                         MemoryError("Could not allocate the HNSW index"))

    @classmethod
    def load(cls, path):
        return cls._open(_lib.hnsw_load, (_path_argument(path),),
                         OSError(f"Could not load HNSW index from {path}"))

    def _require_open(self):
        if not self._handle:
            raise RuntimeError("The HNSW index is closed")
        return self._handle

    def add_batch(self, vectors):
        _validate_array(vectors, self.dim, batch=True)
        with self._lock:
            handle = self._require_open()
            if len(vectors) > _INT_MAX - _lib.hnsw_get_count(handle):
                raise ValueError("Batch exceeds the maximum index size")
            ids = np.empty(len(vectors), dtype=np.intc)
            for i, vector in enumerate(vectors):
                node_id = _lib.hnsw_insert(handle, vector.ctypes.data_as(_FLOATS))
                if node_id < 0:
                    raise MemoryError(f"Insertion stopped after {i} vectors were added")
                ids[i] = node_id
            return ids

    def _search(self, query, k, ef_search, trace_cap):
        _validate_array(query, self.dim)
        k = _integer("k", k, 1)
        ef_search = _integer("ef_search", ef_search, 1)
        with self._lock:
            handle = self._require_open()
            size = min(k, _lib.hnsw_get_count(handle))
            ids = np.empty(size, dtype=np.intc)
            dists = np.empty(size, dtype=np.float32)
            stats = SearchStats()
            args = (handle, query.ctypes.data_as(_FLOATS), k, ef_search,
                    ids.ctypes.data_as(_INTS), dists.ctypes.data_as(_FLOATS), ct.byref(stats))
            if trace_cap is None:
                count = _lib.hnsw_search(*args)
            else:
                buffer = (TraceStep * trace_cap)()
                length, truncated = ct.c_int(), ct.c_int()
                count = _lib.hnsw_search_trace(*args, buffer, trace_cap, ct.byref(length),
                                               ct.byref(truncated))
            if count < 0:
                raise RuntimeError("HNSW search failed")
        results = (ids[:count], dists[:count],
                   {name: getattr(stats, name) for name, _ in stats._fields_})
        if trace_cap is None:
            return results
        trace = [{"layer": step.layer, "node_id": step.node_id,
                  "event": _EVENTS[step.event], "dist": step.dist, "from_id": step.from_id}
                 for step in buffer[:length.value]]
        return (*results, trace, bool(truncated.value))

    def search(self, query, k, ef_search):
        return self._search(query, k, ef_search, None)

    def search_trace(self, query, k, ef_search, trace_cap=16384):
        return self._search(query, k, ef_search, _integer("trace_cap", trace_cap, 0))

    def neighbours(self, node_id, layer=0):
        node_id = _integer("node_id", node_id, 0)
        layer = _integer("layer", layer, 0)
        with self._lock:
            handle = self._require_open()
            count = _lib.hnsw_get_neighbours(handle, node_id, layer, None, 0)
            if count < 0:
                raise IndexError(f"Unknown node ID {node_id}")
            ids = np.empty(count, dtype=np.intc)
            written = _lib.hnsw_get_neighbours(handle, node_id, layer, ids.ctypes.data_as(_INTS),
                                                count)
            return ids[:written]

    @property
    def deleted_count(self):
        with self._lock:
            return _lib.hnsw_get_deleted_count(self._require_open())

    @property
    def max_level(self):
        with self._lock:
            return _lib.hnsw_get_max_level(self._require_open())

    def mark_deleted(self, node_id):
        """Tombstone a node so search never returns it. True if newly marked."""
        node_id = _integer("node_id", node_id, 0)
        with self._lock:
            result = _lib.hnsw_mark_deleted(self._require_open(), node_id)
        if result < 0:
            raise IndexError(f"Unknown node ID {node_id}")
        return bool(result)

    def is_deleted(self, node_id):
        node_id = _integer("node_id", node_id, 0)
        with self._lock:
            result = _lib.hnsw_is_deleted(self._require_open(), node_id)
        if result < 0:
            raise IndexError(f"Unknown node ID {node_id}")
        return bool(result)

    def level_counts(self):
        """How many nodes reach each layer, from layer 0 upwards."""
        with self._lock:
            handle = self._require_open()
            top = _lib.hnsw_get_max_level(handle)
            counts = [0] * (top + 1)
            for node in range(_lib.hnsw_get_count(handle)):
                # A node whose top layer is L appears on layers 0..L.
                for layer in range(_lib.hnsw_get_node_level(handle, node) + 1):
                    counts[layer] += 1
            return counts

    def save(self, path):
        with self._lock:
            if not _lib.hnsw_save(self._require_open(), _path_argument(path)):
                raise OSError(f"Could not save HNSW index to {path}")

    def close(self):
        with self._lock:
            if self._handle:
                _lib.hnsw_free(self._handle)
                self._handle = None

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()

    def __copy__(self):
        raise TypeError("An HNSW index cannot be copied")

    def __deepcopy__(self, memo):
        return self.__copy__()
