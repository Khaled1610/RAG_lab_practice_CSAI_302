"""Original tests for Practice 9 (in addition to the public ones)."""
import unittest

import numpy as np

from student import ShardedVectorStore, TransactionAborted, Unavailable

NODES = ["n1", "n2", "n3", "n4", "n5"]
DIM = 8


def rand(count, seed=0):
    return np.random.default_rng(seed).normal(size=(count, DIM))


class TwoFailuresInARow(unittest.TestCase):
    def test_two_consecutive_failures_then_staged_recovery(self):
        s = ShardedVectorStore(NODES, DIM, write_quorum=1)
        a, b, c = s.placement("doc")
        s.upsert("doc", np.ones(DIM), "v1")
        s.fail(a)
        s.fail(b)                                   # two failures in a row
        self.assertEqual(s.upsert("doc", -np.ones(DIM), "v2"), [c])
        self.assertEqual(s.recover(a), 1)           # c is live -> a repaired
        self.assertEqual(s.recover(b), 1)           # b repaired too
        s.fail(c)
        for node in (a, b):
            self.assertEqual(s.copies()[node], ["doc"])
        self.assertEqual(s.get("doc"), "v2")

    def test_two_failures_block_quorum_writes_but_not_reads(self):
        s = ShardedVectorStore(NODES, DIM)           # W = 2 of 3
        s.upsert("doc", np.ones(DIM), "v1")
        p = s.placement("doc")
        s.fail(p[0])
        s.fail(p[1])
        with self.assertRaises(Unavailable):
            s.upsert("doc", np.ones(DIM), "v2")
        self.assertEqual(s.get("doc"), "v1")         # reads still work from the last replica


class AtomicityEdgeCases(unittest.TestCase):
    def test_aborted_batch_keeps_old_version_of_updated_doc(self):
        s = ShardedVectorStore(["a", "b", "c"], DIM, capacity=2)   # every node holds every doc
        s.upsert_many([("d0", np.ones(DIM), "old0"), ("d1", np.ones(DIM), "old1")])
        with self.assertRaises(TransactionAborted):
            s.upsert_many([("d0", -np.ones(DIM), "NEW0"), ("d2", np.ones(DIM), "new2")])
        self.assertEqual(s.get("d0"), "old0")
        self.assertIsNone(s.get("d2"))
        self.assertEqual(s.copies(), {n: ["d0", "d1"] for n in "abc"})
        s.upsert("d0", -np.ones(DIM), "NEW0")        # an update adds no document: capacity is fine
        self.assertEqual(s.get("d0"), "NEW0")

    def test_failed_validation_in_batch_writes_nothing(self):
        s = ShardedVectorStore(NODES, DIM)
        with self.assertRaises(ValueError):
            s.upsert_many([("ok", np.ones(DIM), "x"), ("bad", np.zeros(DIM), "x")])
        self.assertEqual(sum(len(d) for d in s.copies().values()), 0)


class ConsistencyAndSearch(unittest.TestCase):
    def test_complete_but_stale_search_with_small_write_quorum(self):
        s = ShardedVectorStore(NODES, DIM, write_quorum=1)
        a, b, c = s.placement("doc")
        s.upsert("doc", np.ones(DIM), "old")
        s.fail(a)
        s.fail(b)
        s.upsert("doc", -np.ones(DIM), "new")        # only c has the new version
        s.fail(c)
        s.recover(a)                                  # stale replica is the only live one
        ans = s.search(-np.ones(DIM), 1)
        self.assertTrue(ans["complete"])
        self.assertEqual(s.get("doc"), "old")
        self.assertAlmostEqual(ans["results"][0][1], -1.0, places=6)   # old vector scored

    def test_k_larger_than_corpus_and_empty_store(self):
        s = ShardedVectorStore(NODES, DIM)
        empty = s.search(np.ones(DIM), 5)
        self.assertEqual((empty["results"], empty["complete"], empty["distances"]), ([], True, 0))
        for i, v in enumerate(rand(4)):
            s.upsert(f"d{i}", v)
        self.assertEqual(len(s.search(np.ones(DIM), 100)["results"]), 4)

    def test_vector_is_normalised_and_scale_invariant(self):
        s = ShardedVectorStore(NODES, DIM)
        s.upsert("big", np.full(DIM, 1e300))
        s.upsert("small", np.full(DIM, 1e-300))
        res = dict(s.search(np.ones(DIM), 2)["results"])
        self.assertAlmostEqual(res["big"], 1.0, places=9)
        self.assertAlmostEqual(res["small"], 1.0, places=9)


class MembershipEdgeCases(unittest.TestCase):
    def test_remove_failed_node_hands_over_its_copies(self):
        s = ShardedVectorStore(NODES, DIM)
        for i, v in enumerate(rand(100, 5)):
            s.upsert(f"doc{i}", v, str(i))
        s.fail("n2")
        s.remove_node("n2")
        self.assertNotIn("n2", s.live_nodes())
        for node, docs in s.copies().items():
            self.assertEqual(docs, sorted(f"doc{i}" for i in range(100) if node in s.placement(f"doc{i}")))
        self.assertTrue(s.search(np.ones(DIM), 3)["complete"])

    def test_unknown_names_and_add_remove_roundtrip(self):
        s = ShardedVectorStore(NODES, DIM)
        for op in (s.recover, s.remove_node, s.fail):
            with self.assertRaises(KeyError):
                op("ghost")
        for i, v in enumerate(rand(60, 7)):
            s.upsert(f"doc{i}", v)
        before = s.copies()
        self.assertGreater(s.add_node("n6"), 0)
        s.remove_node("n6")
        self.assertEqual(s.copies(), before)          # placement depends only on the ring


if __name__ == "__main__":
    unittest.main(verbosity=2)
