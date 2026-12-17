"""Semantic Cache Drift Detector: guards embedding-keyed prompt caches against invariant drift."""
from .core import (
    BatchDriftReport,
    CacheDriftError,
    CacheDriftVerdict,
    CacheHitCandidate,
    DriftFinding,
    DriftPolicy,
    QueryFeatures,
    audit_cache_hits,
    evaluate_cache_hit,
    extract_query_features,
)

__version__ = "0.1.0"
__all__ = [
    "BatchDriftReport",
    "CacheDriftError",
    "CacheDriftVerdict",
    "CacheHitCandidate",
    "DriftFinding",
    "DriftPolicy",
    "QueryFeatures",
    "audit_cache_hits",
    "evaluate_cache_hit",
    "extract_query_features",
]
