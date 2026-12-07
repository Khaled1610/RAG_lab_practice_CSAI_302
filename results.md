# Practice 9 — Results report

## 1. Representation choices
- Each node stores `{doc_id: (version, unit_vector, text)}`. `version` is a global counter that increases by one per committed batch, so "newest" is simply the largest version. Vectors are stored normalised, so cosine similarity is a dot product.
- Ring: `vnodes` points per node, hashed with `blake2b` (64-bit) from the label `"<node>#<i>"`. `placement` walks clockwise from the document hash and keeps the first `replication` distinct node names; it never looks at which nodes are up.
- 2PC is real: each node has `prepare` (vote + stage, nothing stored), `commit` and `abort`. A NO vote makes the coordinator abort every participant, so nothing is ever stored by an aborted batch.
- `search`: the coordinator first learns the newest version of every id among live nodes (metadata only). Each live node scores only the copies that are the newest version known, returns its local top-k (ties by id), and the coordinator merges. `distances` counts similarity computations (every non-stale copy on every live node).
- `add_node` / `remove_node` are operator actions that work on stored data of **all** nodes, including down ones (a down node is a crashed process, not a lost disk). The count returned is the number of copies written.
- Extra helper `node_documents(name)` is used only by `experiment.py`.

## 2. The six required cases (observed with `demo_cases.py`)

| # | Scenario | Observed outcome |
|---|---|---|
| 1 | 5 docs, `replication=3`, then `add_node("n6")` | `doc0 [n1,n5,n4]`, `doc1 [n2,n3,n5]`, `doc2 [n5,n1,n2]`, `doc3 [n4,n2,n5]`, `doc4 [n1,n5,n4]`. After `add_node`, only `doc3` changed → `[n6,n4,n2]` (n6 enters, the last replica n5 leaves). With 300 docs: 124 of 900 copies moved (13.8 %, ideal 1/6 = 16.7 %); every changed placement differs from the old one only by adding `n6`. |
| 2 | Search with a node down / with all replicas of a doc down | All up: `complete=True`, 5 nodes, 180 distances. `n3` down: still `complete=True`, 4 nodes, 149 distances, identical top-5. All 3 replicas of `doc0` down: `complete=False`, only 2 nodes asked, `doc0` missing from the results, `get("doc0")` raises `Unavailable`. |
| 3 | Write with one replica down, then `recover` | Replica `n1` down; `v2` written to `[n4, n5]` (quorum 2 met). `get` → `v2`. `n1` still holds stale `v1`. `recover(n1)` repairs 1 copy. With `n4`,`n5` then failed, `get` → `v2` (from the repaired copy). |
| 4 | Write with only 1 of 3 replicas live (W=2) | `Unavailable: 1 live replicas < write_quorum 2`. No node holds the doc, `get` → `None`. |
| 5 | Batch aborted by a full node (`replication=2, capacity=3`, 12 docs) | `TransactionAborted` (n1, n2, n5 voted NO). `copies()` is `{n: [] for every node}` afterwards. A 2-doc batch then succeeds. |
| 6 | `write_quorum=1`: complete but stale | See section 4. `search` returns `complete=True` with the OLD vector (score −1.0 for the query equal to the new vector); `get` returns `"OLD"`. |

## 3. Experiment (`python experiment.py`, 2000 docs, dim 32, 5 nodes, replication 3)

### A. Fraction of copies moved by `add_node` (ideal = 1/(N+1) = 0.167)

| vnodes | moved copies (trial 0) | fraction (trial 0) | mean fraction, 5 node-name sets | ideal |
|---:|---:|---:|---:|---:|
| 1 | 703 | 0.117 | 0.135 | 0.167 |
| 16 | 971 | 0.162 | 0.185 | 0.167 |
| 128 | 952 | 0.159 | 0.170 | 0.167 |

### B. Balance (copies per node, ideal 1200)

| vnodes | copies per node (trial 0) | min | max | max/mean (mean of 5) | std/mean (mean of 5) |
|---:|---|---:|---:|---:|---:|
| 1 | [1646, 962, 1212, 703, 1477] | 703 | 1646 | 1.39 | 0.330 |
| 16 | [884, 1165, 1476, 1101, 1374] | 884 | 1476 | 1.18 | 0.142 |
| 128 | [1242, 1058, 1257, 1195, 1248] | 1058 | 1257 | 1.05 | 0.046 |

### C. Exact vs HNSW inside each node (k=10, M=16, 50 queries, vnodes=64)

| method | recall@10 | distances / query |
|---|---:|---:|
| exact scatter-gather | 1.000 | 6000 |
| HNSW, ef=10 | 0.974 | 1369 |
| HNSW, ef=50 | 1.000 | 3406 |

> Note: the course `vector_search.py` was not available, so part C uses the small HNSW included in `experiment.py` (`MiniHNSW`). The flag `USE_COURSE_HNSW` plus `CourseAdapter` is the place to switch to the course `HNSWIndex`.

### Interpretation
- **Movement:** consistent hashing moves roughly 1/(N+1) of the copies, not almost all of them as `hash(id) % N` would. Every moved copy goes to the new node. With 1 vnode the fraction depends on where one random point lands (0.117 here, 0.135 on average, noisy); with 16 and 128 it is close to the ideal.
- **Balance:** with 1 vnode the biggest node holds 2.3× the smallest (1646 vs 703); more vnodes average out the arc lengths, so imbalance drops (max/mean 1.39 → 1.18 → 1.05). The price of more vnodes is a bigger ring (memory and ring-build time).
- **ANN in shards:** the scatter-gather still touches every live node, so HNSW only reduces work *per node*. `ef=10` already needs 4.4× fewer distances than exact at recall 0.974; `ef=50` reaches recall 1.0 with 1.8× fewer. Higher `ef` costs more distances for more recall. Caveat: random Gaussian data with 32 dims and ~1200 docs per shard is small and easy; real embeddings and bigger shards will behave differently.

## 4. CAP analysis
- **Reads under failures:** the store always answers with what live nodes have, so reads and search stay *available* while any copy is live. It reports `complete=False` when some document has no live copy, and `get` raises `Unavailable` for that document. So it is available, but possibly incomplete (or stale), rather than refusing.
- **Writes:** a write is accepted only if at least `write_quorum` placement nodes are live; otherwise `Unavailable`, with nothing written. During a partition the store therefore gives up **availability for writes** of documents that lost their quorum; for reads it gives up **consistency** (it may return old data), not availability. It is "AP for reads, CP-leaning for writes".
- **Why the quorum rule exists:** with W=1 a write could land on a single node that then crashes; the latest version would be lost or invisible. Requiring W ≥ 2 means that at least two nodes hold each acknowledged write, so a single crash cannot hide it. The quorum is also the guard against accepting writes that cannot be made durable.
- **Moving `write_quorum`:** W=1 → writes are most available but least safe; W=replication → every live write is on all copies, but a single failed replica blocks writes of the documents it hosts (demo: W=3 with one replica down is refused).
- **Complete but stale (case 6):** `write_quorum=1`, placement `[a, b, c]`. (1) write `OLD` to a, b, c. (2) fail a and b. (3) write `NEW`; only c accepts it (1 ≥ W). (4) fail c. (5) recover a. Now live nodes hold only `OLD`; `search` says `complete=True` (a live copy exists) but returns `OLD`, and `get` returns `"OLD"`. Reason: the only copy of the new version is on the down node c, and nothing tells the read that a newer version exists. The rule that prevents it is **R + W > N**: reads must contact R replicas and writes W replicas so that every read quorum overlaps every write quorum. Here our reads use R = "any live replica" (R = 1), so W=1 gives R+W = 2 ≤ N = 3. With N=3 and W=3 (or W=2 with R=2) every read would see the newest version or fail with `Unavailable`.

## 5. Key invariants
1. Placement depends only on the ring (not on liveness) and has `replication` distinct nodes.
2. After any completed membership change, node X holds exactly the documents whose placement includes X, at the newest version.
3. A write is either on all live placement nodes (≥ W of them) or nowhere; an aborted batch changes no node, including the existing versions of documents it was updating.
4. `search` returns each document once, at the newest version among live nodes; when `complete=True` and there is no stale-only situation, it equals exact search.
5. `recover` never removes data; it only copies newer versions to live placement nodes.

## 6. Known simplifications
- Single process, no threads, no network, no persistence, no deletes, no hinted handoff.
- Membership changes (`add_node`, `remove_node`) also update down nodes' stored data directly.
- The coordinator knows newest versions from node metadata for free; a real system would need version vectors or read-repair round-trips.
- Version numbers are one global counter, not per-document vector clocks, so concurrent conflicting writes are not modelled.
- A crashed node never receives staged data of an in-flight 2PC (failures happen between operations, not during them).

## 7. Evidence from test runs
- `python test_student.py` → `Ran 17 tests ... OK`.
- `python test_extra.py` → `Ran 9 tests ... OK` (two failures in a row, abort of an update batch keeping the old version, complete-but-stale search, empty store / k larger than corpus, scale-invariant normalisation, removing a failed node, unknown names, add/remove round trip).
- `python experiment.py` → tables in section 3 (saved in `experiment_output.txt`); `python demo_cases.py` → section 2 (saved in `demo_output.txt`).
