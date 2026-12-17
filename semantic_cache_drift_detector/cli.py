"""CLI entrypoint for semantic-cache-drift-detector."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import CacheDriftError, CacheHitCandidate, DriftPolicy, audit_cache_hits


def _demo_candidates() -> List[CacheHitCandidate]:
    return [
        CacheHitCandidate(
            "hit-01",
            "How do I rotate Kubernetes TLS secrets?",
            "Guide to rotating Kubernetes TLS secrets",
            0.95,
        ),
        CacheHitCandidate(
            "hit-02",
            "Delete all records older than 30 days in production",
            "Delete all records older than 90 days in staging",
            0.94,
        ),
        CacheHitCandidate(
            "hit-03",
            "Upgrade Python runtime to 3.12 without downtime",
            "Upgrade Python runtime to 3.11 with downtime",
            0.93,
        ),
    ]


def _load_candidates(path: Path) -> List[CacheHitCandidate]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise CacheDriftError("Input JSON must be a list of candidate objects")
    return [
        CacheHitCandidate(
            candidate_id=str(item["candidate_id"]),
            incoming_query=str(item["incoming_query"]),
            cached_query=str(item["cached_query"]),
            embedding_similarity=float(item["embedding_similarity"]),
        )
        for item in raw
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="semantic-cache-drift-detector",
        description="Monitor embedding-keyed semantic caches for numeric, negation, and version drift.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in semantic cache drift demo")
    parser.add_argument("--input", type=Path, help="Path to JSON file of cache hit candidates")
    parser.add_argument("--sim-threshold", type=float, default=0.85, help="Min embedding similarity (default: 0.85)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.print_help(sys.stderr)
        return 2

    try:
        candidates = _demo_candidates() if args.demo else _load_candidates(args.input)
        report = audit_cache_hits(candidates, DriftPolicy(min_embedding_similarity=args.sim_threshold))
    except (OSError, KeyError, TypeError, ValueError, CacheDriftError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        payload = {
            "total_candidates": report.total_candidates,
            "safe_hits": report.safe_hits,
            "invalidated_hits": report.invalidated_hits,
            "false_positive_rate": report.false_positive_rate,
            "verdicts": [
                {
                    "candidate_id": v.candidate_id,
                    "action": v.action,
                    "drift_risk_score": v.drift_risk_score,
                    "drift_types": [f.drift_type for f in v.findings],
                    "suggested_key_salt": v.suggested_key_salt,
                }
                for v in report.verdicts
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Safe={report.safe_hits}, Invalidated={report.invalidated_hits}, FP_Rate={report.false_positive_rate:.1%}")
        for v in report.verdicts:
            print(f"- {v.candidate_id}: {v.action} (risk={v.drift_risk_score}, salt='{v.suggested_key_salt}')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
