"""Small deterministic check of the shared graph construction helpers."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from sparkov_shared_preprocessing import build_temporal_edges, make_undirected_edge_index


class GraphUtilsTest(unittest.TestCase):
    def test_temporal_edges_are_symmetric_and_deduplicated(self):
        edges = build_temporal_edges(3, 2) + [(0, 1), (1, 1)]
        result = make_undirected_edge_index(edges, 3)
        actual = {tuple(edge) for edge in result.t().tolist()}
        self.assertEqual(actual, {(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)})
        self.assertEqual(result.shape[1], 6)


if __name__ == "__main__":
    unittest.main()
