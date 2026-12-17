"""Unit tests for semantic-cache-drift-detector."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from semantic_cache_drift_detector import (
    CacheDriftError,
    CacheHitCandidate,
    audit_cache_hits,
    evaluate_cache_hit,
)
from semantic_cache_drift_detector.cli import main


class TestSemanticCacheDriftDetector(unittest.TestCase):
    def test_allows_true_paraphrase_hit(self):
        v = evaluate_cache_hit(
            CacheHitCandidate("p1", "How to rotate TLS certs in Kubernetes", "Guide for rotating Kubernetes TLS certs", 0.96)
        )
        self.assertEqual(v.action, "SAFE_CACHE_HIT")
        self.assertEqual(v.drift_risk_score, 0)

    def test_invalidates_negation_flip(self):
        v = evaluate_cache_hit(
            CacheHitCandidate("n1", "Run migration without locking table", "Run migration locking table", 0.93)
        )
        self.assertEqual(v.action, "INVALIDATE_HIT")
        self.assertIn("NEGATION_FLIP", [f.drift_type for f in v.findings])

    def test_invalidates_numeric_and_env_drift(self):
        v = evaluate_cache_hit(
            CacheHitCandidate("e1", "Keep 7 days of logs in prod", "Keep 30 days of logs in staging", 0.94)
        )
        dtypes = {f.drift_type for f in v.findings}
        self.assertEqual(v.action, "INVALIDATE_HIT")
        self.assertIn("NUMERIC_DRIFT", dtypes)
        self.assertIn("ENV_BOUNDARY_CROSS", dtypes)

    def test_invalidates_version_and_flag_divergence(self):
        v = evaluate_cache_hit(
            CacheHitCandidate("v1", "Build wheel for Python 3.12 --no-deps", "Build wheel for Python 3.11", 0.92)
        )
        dtypes = {f.drift_type for f in v.findings}
        self.assertIn("VERSION_MISMATCH", dtypes)
        self.assertIn("FLAG_DIVERGENCE", dtypes)

    def test_below_similarity_threshold_short_circuits(self):
        v = evaluate_cache_hit(CacheHitCandidate("b1", "Query A", "Query B", 0.50))
        self.assertEqual(v.action, "BELOW_SIM_THRESHOLD")

    def test_batch_audit_and_validation_errors(self):
        with self.assertRaises(CacheDriftError):
            audit_cache_hits([])
        with self.assertRaises(CacheDriftError):
            evaluate_cache_hit(CacheHitCandidate("bad", "a", "b", 1.5))

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["safe_hits"], 1)
        self.assertEqual(data["invalidated_hits"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hits.json"
            p.write_text(json.dumps([
                {"candidate_id": "c1", "incoming_query": "Scale to 5 replicas", "cached_query": "Scale to 2 replicas", "embedding_similarity": 0.95}
            ]), encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["invalidated_hits"], 1)


if __name__ == "__main__":
    unittest.main()
