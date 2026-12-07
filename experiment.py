"""Practice 9 experiment: rebalancing cost, balance, and ANN (HNSW) recall inside the shards."""
import heapq
import math

import numpy as np

from student import ShardedVectorStore

N_DOCS, DIM, N_NODES, REPL = 2000, 32, 5, 3
SEED = 42

# ----------------------------------------------------------------------------
# HNSW used by each node.  The task says to use HNSWIndex from labs/lab09/vector_search.py.
# That file is not available here, so a small self-contained HNSW is used by default.
# To use the course class set USE_COURSE_HNSW = True and fix the 2 lines in `CourseAdapter`.
# ----------------------------------------------------------------------------
USE_COURSE_HNSW = False


class MiniHNSW:
    """Simplified HNSW over unit vectors (cosine = dot). Counts similarity computations."""

    def __init__(self, ids, mat, M=16, seed=0):
        self.ids, self.X, self.M = ids, mat, M
        n = len(ids)
        rng = np.random.default_rng(seed)
        mL = 1.0 / math.log(M)
        self.level = [int(-math.log(1.0 - rng.random()) * mL) for _ in range(n)]
        self.top = max(self.level) if n else 0
        self.graph = [[[] for _ in range(self.level[i] + 1)] for i in range(n)]
        self.entry = 0
        lv = np.array(self.level)
        for i in range(1, n):                       # exhaustive neighbour selection (allowed)
            for l in range(self.level[i] + 1):
                members = np.nonzero(lv[:i] >= l)[0]
                if len(members) == 0:
                    continue
                sims = self.X[members] @ self.X[i]
                near = members[np.argsort(-sims, kind="stable")[: M]]
                cap = 2 * M if l == 0 else M
                for j in map(int, near):
                    self.graph[i][l].append(j)
                    self.graph[j][l].append(i)
                    if len(self.graph[j][l]) > cap:           # prune back to the closest
                        nb = np.array(self.graph[j][l])
                        keep = nb[np.argsort(-(self.X[nb] @ self.X[j]), kind="stable")[:cap]]
                        self.graph[j][l] = [int(x) for x in keep]
            if self.level[i] > self.level[self.entry]:
                self.entry = i

    def search(self, q, k, ef):
        """Returns (list of (id, score), number of similarity computations)."""
        dist = 0
        cur = self.entry
        cur_s = float(self.X[cur] @ q); dist += 1
        for l in range(self.level[self.entry], 0, -1):      # greedy descent
            moved = True
            while moved:
                moved = False
                for j in self.graph[cur][l]:
                    s = float(self.X[j] @ q); dist += 1
                    if s > cur_s:
                        cur, cur_s, moved = j, s, True
        visited = {cur}
        cand = [(-cur_s, cur)]                             # max-heap by similarity
        best = [(cur_s, cur)]                              # min-heap, size ef
        while cand:
            ns, c = heapq.heappop(cand)
            if len(best) >= ef and -ns < best[0][0]:
                break
            for j in self.graph[c][0]:
                if j in visited:
                    continue
                visited.add(j)
                s = float(self.X[j] @ q); dist += 1
                if len(best) < ef or s > best[0][0]:
                    heapq.heappush(cand, (-s, j))
                    heapq.heappush(best, (s, j))
                    if len(best) > ef:
                        heapq.heappop(best)
        top = sorted(best, key=lambda t: (-t[0], self.ids[t[1]]))[:k]
        return [(self.ids[j], s) for s, j in top], dist


class CourseAdapter:
    """Wrap labs/lab09/vector_search.py::HNSWIndex with the same interface as MiniHNSW."""

    def __init__(self, ids, mat, M=16, seed=0):
        import sys
        sys.path.insert(0, "labs/lab09")
        from vector_search import HNSWIndex
        self.ids = ids
        self.index = HNSWIndex(mat, M=M, seed=seed)       # <-- adjust to the real constructor

    def search(self, q, k, ef):
        res = self.index.search(q, k, ef=ef)               # <-- adjust to the real search call
        raise NotImplementedError("map res -> ([(doc_id, score)], distance_count)")


Index = CourseAdapter if USE_COURSE_HNSW else MiniHNSW


def make_docs(n, dim, seed):
    return np.random.default_rng(seed).normal(size=(n, dim))


def build(vnodes, prefix="n", docs=None):
    names = [f"{prefix}{i}" for i in range(N_NODES)]
    s = ShardedVectorStore(names, DIM, replication=REPL, write_quorum=2, vnodes=vnodes)
    s.upsert_many([(f"doc{i}", v, "") for i, v in enumerate(docs)])
    return s


def part_a_and_b(docs):
    ideal = 1 / (N_NODES + 1)
    trials = 5
    print(f"## A. Fraction of copies moved by add_node (N={N_NODES} -> {N_NODES + 1}, "
          f"{N_DOCS} docs x {REPL} copies = {N_DOCS * REPL}; ideal = 1/(N+1) = {ideal:.3f})\n")
    print("| vnodes | moved copies (trial 0) | fraction (trial 0) | mean fraction over 5 name sets | ideal |")
    print("|---:|---:|---:|---:|---:|")
    balance_rows = []
    for vn in (1, 16, 128):
        fr, moved0, counts0, ratios, cvs = [], None, None, [], []
        for t in range(trials):
            s = build(vn, prefix=f"t{t}n", docs=docs)
            c = np.array([len(d) for d in s.copies().values()])
            ratios.append(c.max() / c.mean())
            cvs.append(c.std() / c.mean())
            if t == 0:
                counts0 = c.tolist()
            m = s.add_node(f"t{t}new")
            fr.append(m / (N_DOCS * REPL))
            if t == 0:
                moved0 = m
        print(f"| {vn} | {moved0} | {fr[0]:.3f} | {np.mean(fr):.3f} | {ideal:.3f} |")
        balance_rows.append((vn, counts0, float(np.mean(ratios)), float(np.mean(cvs))))
    print(f"\n## B. Balance: copies per node before add_node (ideal = {N_DOCS * REPL / N_NODES:.0f} each)\n")
    print("| vnodes | copies per node (trial 0) | min | max | max/mean (mean of 5) | std/mean (mean of 5) |")
    print("|---:|---|---:|---:|---:|---:|")
    for vn, c0, r, cv in balance_rows:
        print(f"| {vn} | {c0} | {min(c0)} | {max(c0)} | {r:.2f} | {cv:.3f} |")


def part_c(docs):
    print(f"\n## C. Exact vs HNSW inside each node ({'course HNSWIndex' if USE_COURSE_HNSW else 'MiniHNSW fallback'}, "
          f"{N_NODES} nodes, k=10, M=16, 50 queries, vnodes=64)\n")
    s = build(64, docs=docs)
    queries = make_docs(50, DIM, SEED + 1)
    shard_idx = {}
    for n in s.live_nodes():
        ids, mat = s.node_documents(n)
        shard_idx[n] = Index(ids, mat, M=16, seed=0)
    exact = [s.search(q, 10) for q in queries]
    exact_dist = np.mean([e["distances"] for e in exact])
    print("| method | recall@10 | distances / query |")
    print("|---|---:|---:|")
    print(f"| exact scatter-gather | 1.000 | {exact_dist:.0f} |")
    for ef in (10, 50):
        rec, dist = [], []
        for q, e in zip(queries, exact):
            qn = q / np.linalg.norm(q)
            merged, d = {}, 0
            for n, idx in shard_idx.items():
                res, dd = idx.search(qn, 10, ef)
                d += dd
                for doc, sc in res:
                    merged[doc] = sc
            top = [doc for doc, _ in sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]
            truth = [doc for doc, _ in e["results"]]
            rec.append(len(set(top) & set(truth)) / 10)
            dist.append(d)
        print(f"| HNSW, ef={ef} | {np.mean(rec):.3f} | {np.mean(dist):.0f} |")


if __name__ == "__main__":
    docs = make_docs(N_DOCS, DIM, SEED)
    part_a_and_b(docs)
    part_c(docs)
