"""Reproduces the six required cases and prints the observed outcomes."""
import numpy as np
from student import ShardedVectorStore, TransactionAborted, Unavailable

N, D = ["n1", "n2", "n3", "n4", "n5"], 8
ones = np.ones(D)
rng = np.random.default_rng(0)

print("== Case 1: placement of 5 docs, then add_node")
s = ShardedVectorStore(N, D)
before = {f"doc{i}": s.placement(f"doc{i}") for i in range(5)}
for i in range(5): s.upsert(f"doc{i}", rng.normal(size=D), str(i))
for d, p in before.items(): print(d, p)
big = ShardedVectorStore(N, D)
for i in range(300): big.upsert(f"doc{i}", rng.normal(size=D))
b5 = {f"doc{i}": big.placement(f"doc{i}") for i in range(300)}
moved = big.add_node("n6")
a5 = {f"doc{i}": big.placement(f"doc{i}") for i in range(300)}
print("5 docs after add_node(n6):", {d: s2 for d, s2 in [(d, None) for d in []]})
s.add_node("n6")
for i in range(5): print(f"doc{i}", before[f"doc{i}"], "->", s.placement(f"doc{i}"))
changed = [d for d in b5 if b5[d] != a5[d]]
print(f"300 docs: moved copies={moved} of 900; docs whose placement changed={len(changed)}; "
      f"all changes only add n6: {all(set(a5[d]) - set(b5[d]) == {'n6'} for d in changed)}")

print("\n== Case 2: search with one node down / all replicas of doc0 down")
s = ShardedVectorStore(N, D)
docs = {f"doc{i}": rng.normal(size=D) for i in range(60)}
for d, v in docs.items(): s.upsert(d, v, d)
q = rng.normal(size=D)
a = s.search(q, 5); print("all up:", a["complete"], a["nodes_asked"], a["distances"], [d for d, _ in a["results"]])
s.fail("n3"); a = s.search(q, 5); print("n3 down:", a["complete"], a["nodes_asked"], a["distances"], [d for d, _ in a["results"]])
s.recover("n3")
for n in s.placement("doc0"): s.fail(n)
a = s.search(docs["doc0"], 3); print("doc0 replicas down:", a["complete"], a["nodes_asked"], "doc0 in results:", "doc0" in [d for d, _ in a["results"]])
try: s.get("doc0")
except Unavailable as e: print("get(doc0) ->", type(e).__name__, e)

print("\n== Case 3: write with one replica down, then recover")
s = ShardedVectorStore(N, D); s.upsert("doc", ones, "v1")
down = s.placement("doc")[0]; s.fail(down)
w = s.upsert("doc", np.arange(1, D + 1), "v2"); print("down:", down, "written to:", w, "get:", s.get("doc"))
print("copy on down node still holds v1 (stale):", "doc" in s.copies()[down])
print("recover repaired:", s.recover(down))
for o in s.placement("doc"):
    if o != down: s.fail(o)
print("only repaired node live -> get:", s.get("doc"))

print("\n== Case 4: write that fails with Unavailable")
s = ShardedVectorStore(N, D); p = s.placement("doc"); s.fail(p[0]); s.fail(p[1])
try: s.upsert("doc", ones, "never")
except Unavailable as e: print("Unavailable:", e)
print("copies on any node:", sum(len(v) for v in s.copies().values()), "| get ->", s.get("doc"))

print("\n== Case 5: batch aborted by a full node")
s = ShardedVectorStore(N, D, replication=2, write_quorum=1, capacity=3)
batch = [(f"d{i}", v, "") for i, v in enumerate(rng.normal(size=(12, D)))]
try: s.upsert_many(batch)
except TransactionAborted as e: print("TransactionAborted:", e)
print("copies after abort:", s.copies())
print("small batch ok:", sorted(s.upsert_many(batch[:2])))

print("\n== Case 6: complete but stale (write_quorum=1)")
s = ShardedVectorStore(N, D, write_quorum=1); a_, b_, c_ = s.placement("doc")
s.upsert("doc", ones, "OLD"); s.fail(a_); s.fail(b_)
print("write v2 reaches:", s.upsert("doc", -ones, "NEW"))
s.fail(c_); s.recover(a_)
r = s.search(-ones, 1); print("search:", r, "| get:", s.get("doc"))
s2 = ShardedVectorStore(N, D, write_quorum=3); p = s2.placement("doc"); s2.upsert("doc", ones, "OLD"); s2.fail(p[0])
try: s2.upsert("doc", -ones, "NEW")
except Unavailable as e: print("W=3, one replica down -> write refused:", e)
