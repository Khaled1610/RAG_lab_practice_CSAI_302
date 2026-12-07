"""Practice 9 - sharded, replicated, in-memory vector store (teaching simulator).

Only the standard library and NumPy are used.
"""
from __future__ import annotations

import bisect
import hashlib

import numpy as np


class Unavailable(Exception):
    """Not enough live replicas to accept a write, or none to serve a read."""


class TransactionAborted(Exception):
    """A batch was rolled back; none of its documents were written."""


def _h(text: str) -> int:
    """Stable 64-bit hash (Python's hash() changes between runs)."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


class _Node:
    """One machine: documents {id: (version, unit_vector, text)} plus 2PC staging."""

    def __init__(self, name: str, dim: int):
        self.name, self.dim = name, dim
        self.docs: dict[str, tuple] = {}
        self.up = True
        self._staged: dict[int, dict] = {}
        self._cache = None

    # --- two-phase commit participant -------------------------------------
    def prepare(self, txn: int, entries: dict, capacity) -> bool:
        """Vote YES/NO. Nothing is stored until commit()."""
        new = sum(1 for d in entries if d not in self.docs)
        if capacity is not None and len(self.docs) + new > capacity:
            return False
        self._staged[txn] = entries
        return True

    def commit(self, txn: int) -> None:
        for d, rec in self._staged.pop(txn).items():
            self.docs[d] = rec
        self._cache = None

    def abort(self, txn: int) -> None:
        self._staged.pop(txn, None)

    # --- direct storage operations (repair / rebalance) -------------------
    def put(self, d, rec) -> None:
        self.docs[d] = rec
        self._cache = None

    def drop(self, d) -> None:
        del self.docs[d]
        self._cache = None

    def matrix(self):
        """(ids sorted, versions, matrix) - sorted ids make a stable sort break ties by id."""
        if self._cache is None:
            ids = sorted(self.docs)
            vers = [self.docs[i][0] for i in ids]
            mat = (np.vstack([self.docs[i][1] for i in ids]) if ids
                   else np.empty((0, self.dim)))
            self._cache = (ids, vers, mat)
        return self._cache


class ShardedVectorStore:
    """Consistent-hash placement, replicas with a write quorum, scatter-gather k-NN, 2PC batches."""

    def __init__(self, nodes, dim: int, *, replication: int = 3, write_quorum: int = 2,
                 vnodes: int = 64, capacity: int | None = None):
        names = list(nodes)
        if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
            raise ValueError("nodes must be distinct, non-empty strings")
        if not _is_int(dim) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        if not (_is_int(replication) and _is_int(write_quorum)
                and 1 <= write_quorum <= replication <= len(names)):
            raise ValueError("need 1 <= write_quorum <= replication <= len(nodes)")
        if not _is_int(vnodes) or vnodes < 1:
            raise ValueError("vnodes must be a positive integer")
        if capacity is not None and (not _is_int(capacity) or capacity < 0):
            raise ValueError("capacity must be None or a non-negative integer")
        self.dim, self.replication, self.write_quorum = int(dim), int(replication), int(write_quorum)
        self.vnodes, self.capacity = int(vnodes), capacity
        self._nodes = {n: _Node(n, self.dim) for n in names}
        self._ever: set[str] = set()      # every id ever committed (for `complete` / get -> None)
        self._clock = 0                   # version counter, one tick per committed batch
        self._rebuild_ring()

    # ------------------------------------------------------------ helpers
    def _rebuild_ring(self) -> None:
        points = sorted((_h(f"{n}#{i}"), n) for n in self._nodes for i in range(self.vnodes))
        self._keys = [p[0] for p in points]
        self._owners = [p[1] for p in points]
        self._pcache: dict[str, list[str]] = {}

    def _node(self, name: str) -> _Node:
        if name not in self._nodes:
            raise KeyError(name)
        return self._nodes[name]

    def _check_id(self, doc_id) -> None:
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("document id must be a non-empty string")

    def _unit(self, vector) -> np.ndarray:
        try:
            a = np.asarray(vector, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("vector must be numeric") from None
        if a.shape != (self.dim,) or not np.all(np.isfinite(a)):
            raise ValueError(f"vector must have exactly {self.dim} finite numbers")
        m = float(np.max(np.abs(a)))
        if m == 0.0:
            raise ValueError("vector must not be all zeros")
        a = a / m                          # avoids overflow for huge components
        return a / np.linalg.norm(a)

    def _newest(self, nodes) -> dict:
        """{doc_id: newest record} over the given nodes."""
        best: dict[str, tuple] = {}
        for node in nodes:
            for d, rec in node.docs.items():
                if d not in best or rec[0] > best[d][0]:
                    best[d] = rec
        return best

    def _rebalance(self, newest: dict) -> int:
        """Make every node hold exactly the docs whose placement includes it (newest version)."""
        target: dict[str, set] = {n: set() for n in self._nodes}
        for d in newest:
            for p in self.placement(d):
                target[p].add(d)
        moved = 0
        for name, node in self._nodes.items():
            for d in sorted(target[name]):
                rec = newest[d]
                if d not in node.docs or node.docs[d][0] < rec[0]:
                    node.put(d, rec)
                    moved += 1
            for d in [x for x in node.docs if x not in target[name]]:
                node.drop(d)
        return moved

    # ---------------------------------------------- membership and failures
    def placement(self, doc_id: str) -> list[str]:
        self._check_id(doc_id)
        if doc_id in self._pcache:
            return list(self._pcache[doc_id])
        i = bisect.bisect_right(self._keys, _h(doc_id))
        out: list[str] = []
        for step in range(len(self._keys)):
            owner = self._owners[(i + step) % len(self._keys)]
            if owner not in out:
                out.append(owner)
                if len(out) == self.replication:
                    break
        self._pcache[doc_id] = out
        return list(out)

    def add_node(self, name: str) -> int:
        if not isinstance(name, str) or not name:
            raise ValueError("node name must be a non-empty string")
        if name in self._nodes:
            raise ValueError(f"node {name!r} already exists")
        newest = self._newest(self._nodes.values())
        self._nodes[name] = _Node(name, self.dim)
        self._rebuild_ring()
        return self._rebalance(newest)

    def remove_node(self, name: str) -> int:
        self._node(name)
        if len(self._nodes) - 1 < self.replication:
            raise ValueError("removing this node would leave fewer nodes than the replication factor")
        newest = self._newest(self._nodes.values())   # hand over: includes the leaving node's copies
        del self._nodes[name]
        self._rebuild_ring()
        return self._rebalance(newest)

    def fail(self, name: str) -> None:
        self._node(name).up = False

    def recover(self, name: str) -> int:
        self._node(name).up = True
        live = [n for n in self._nodes.values() if n.up]
        repaired = 0
        for d, rec in self._newest(live).items():
            pl = self.placement(d)
            if name not in pl:
                continue
            for p in pl:
                pn = self._nodes[p]
                if pn.up and (d not in pn.docs or pn.docs[d][0] < rec[0]):
                    pn.put(d, rec)
                    repaired += 1
        return repaired

    def live_nodes(self) -> list[str]:
        return sorted(n for n, node in self._nodes.items() if node.up)

    # ------------------------------------------------------------------ data
    def upsert(self, doc_id: str, vector, text: str = "") -> list[str]:
        return self.upsert_many([(doc_id, vector, text)])[doc_id]

    def upsert_many(self, items) -> dict[str, list[str]]:
        # 0. validate everything before touching anything
        batch: dict[str, tuple] = {}
        for item in list(items):
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                raise ValueError("each item must be (doc_id, vector, text)")
            d, v, t = item
            self._check_id(d)
            if not isinstance(t, str):
                raise ValueError("text must be a string")
            if d in batch:
                raise ValueError(f"duplicate id in batch: {d!r}")
            batch[d] = (self._unit(v), t)
        if not batch:
            return {}
        # 1. write-quorum check
        written: dict[str, list[str]] = {}
        for d in batch:
            live = [p for p in self.placement(d) if self._nodes[p].up]
            if len(live) < self.write_quorum:
                raise Unavailable(f"{d!r}: {len(live)} live replicas < write_quorum {self.write_quorum}")
            written[d] = live
        # 2. phase 1: every involved node votes
        self._clock += 1
        txn, version = self._clock, self._clock
        shares: dict[str, dict] = {}
        for d, nodes in written.items():
            for n in nodes:
                shares.setdefault(n, {})[d] = (version, batch[d][0], batch[d][1])
        votes = {n: self._nodes[n].prepare(txn, share, self.capacity) for n, share in sorted(shares.items())}
        if not all(votes.values()):
            for n in shares:
                self._nodes[n].abort(txn)
            no = sorted(n for n, ok in votes.items() if not ok)
            raise TransactionAborted(f"nodes voted NO (capacity): {no}")
        # 3. phase 2: everyone applies
        for n in shares:
            self._nodes[n].commit(txn)
        self._ever.update(batch)
        return written

    def get(self, doc_id: str):
        self._check_id(doc_id)
        if doc_id not in self._ever:
            return None
        best = None
        for p in self.placement(doc_id):
            node = self._nodes[p]
            if node.up and doc_id in node.docs and (best is None or node.docs[doc_id][0] > best[0]):
                best = node.docs[doc_id]
        if best is None:
            raise Unavailable(f"no live node holds {doc_id!r}")
        return best[2]

    def search(self, query, k: int) -> dict:
        q = self._unit(query)
        if not _is_int(k) or k <= 0:
            raise ValueError("k must be a positive integer")
        live = [self._nodes[n] for n in self.live_nodes()]
        newest = {d: rec[0] for d, rec in self._newest(live).items()}
        cand: dict[str, float] = {}
        distances = 0
        for node in live:
            ids, vers, mat = node.matrix()
            if not ids:
                continue
            keep = [i for i, (d, v) in enumerate(zip(ids, vers)) if newest[d] == v]  # skip stale copies
            if len(keep) != len(ids):
                ids = [ids[i] for i in keep]
                mat = mat[keep]
            if not ids:
                continue
            scores = mat @ q
            distances += len(ids)
            for i in np.argsort(-scores, kind="stable")[:k]:      # local top-k, ties by id
                cand[ids[i]] = float(scores[i])
        results = sorted(cand.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return {"results": results, "complete": self._ever <= set(newest),
                "nodes_asked": len(live), "distances": distances}

    def copies(self) -> dict[str, list[str]]:
        return {n: sorted(node.docs) for n, node in self._nodes.items()}

    # -------------------------------------------- extra helper (for experiments)
    def node_documents(self, name: str):
        """(ids, matrix) of everything stored on a node - used to build a per-node ANN index."""
        ids, _, mat = self._node(name).matrix()
        return list(ids), mat.copy()
