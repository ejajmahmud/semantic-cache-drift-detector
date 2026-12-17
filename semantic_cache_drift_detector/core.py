"""Invariant facet extraction and false-positive drift detection for semantic prompt caches."""
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Set, Tuple


class CacheDriftError(ValueError):
    """Raised when cache hit candidates or drift policy inputs are invalid."""


@dataclass(frozen=True)
class DriftPolicy:
    """Thresholds and weights for semantic cache hit validation."""

    min_embedding_similarity: float = 0.85
    invalidate_risk_threshold: int = 25
    check_numbers: bool = True
    check_negations: bool = True
    check_versions: bool = True
    check_environments: bool = True
    check_flags: bool = True


@dataclass(frozen=True)
class QueryFeatures:
    """High-sensitivity invariant tokens extracted from a prompt/query."""

    numbers: Tuple[str, ...]
    negations: Tuple[str, ...]
    versions: Tuple[str, ...]
    environments: Tuple[str, ...]
    flags: Tuple[str, ...]


@dataclass(frozen=True)
class CacheHitCandidate:
    """A proposed semantic cache hit comparing incoming query against cached key."""

    candidate_id: str
    incoming_query: str
    cached_query: str
    embedding_similarity: float


@dataclass(frozen=True)
class DriftFinding:
    """Detected divergence in an invariant query facet."""

    drift_type: str
    severity: str
    incoming_values: Tuple[str, ...]
    cached_values: Tuple[str, ...]
    message: str


@dataclass(frozen=True)
class CacheDriftVerdict:
    """Cache gate decision for a single semantic cache hit candidate."""

    candidate_id: str
    action: str
    embedding_similarity: float
    drift_risk_score: int
    findings: Tuple[DriftFinding, ...]
    suggested_key_salt: str


@dataclass(frozen=True)
class BatchDriftReport:
    """Aggregate cache drift statistics across a batch of cache hit candidates."""

    total_candidates: int
    safe_hits: int
    invalidated_hits: int
    below_threshold: int
    false_positive_rate: float
    verdicts: Tuple[CacheDriftVerdict, ...]


_VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?(?:-[a-z0-9]+)?\b", re.I)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?%?(?![A-Za-z0-9_.])")
_FLAG_RE = re.compile(r"(?<!\S)--?[a-z0-9][a-z0-9_-]*", re.I)
_NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "without", "exclude", "excluding", "except",
    "disable", "disabled", "forbid", "skip", "omit", "non",
}
_ENV_WORDS: Set[str] = {
    "prod", "production", "staging", "stage", "dev", "development",
    "test", "qa", "sandbox", "us-east-1", "us-west-2", "eu-west-1", "eu-central-1",
}
_DRIFT_WEIGHTS = {
    "NEGATION_FLIP": 55,
    "ENV_BOUNDARY_CROSS": 45,
    "VERSION_MISMATCH": 40,
    "NUMERIC_DRIFT": 35,
    "FLAG_DIVERGENCE": 30,
}


def extract_query_features(query: str) -> QueryFeatures:
    """Extract numbers, negation markers, versions, environment tags, and CLI flags."""
    low = query.lower()
    versions = tuple(dict.fromkeys(_VERSION_RE.findall(low)))
    no_ver = _VERSION_RE.sub(" ", low)
    numbers = tuple(dict.fromkeys(_NUMBER_RE.findall(no_ver)))
    flags = tuple(dict.fromkeys(_FLAG_RE.findall(low)))

    words = re.findall(r"[a-z0-9-]+", low)
    negations = tuple(dict.fromkeys(w for w in words if w in _NEGATION_WORDS))
    envs = tuple(dict.fromkeys("production" if w == "prod" else ("development" if w == "dev" else w) for w in words if w in _ENV_WORDS))

    return QueryFeatures(
        numbers=numbers,
        negations=negations,
        versions=versions,
        environments=envs,
        flags=flags,
    )


def evaluate_cache_hit(
    candidate: CacheHitCandidate,
    policy: Optional[DriftPolicy] = None,
) -> CacheDriftVerdict:
    """Evaluate whether an embedding-matched cache hit is safe or suffers invariant drift."""
    cfg = policy or DriftPolicy()
    if not (0.0 <= candidate.embedding_similarity <= 1.0):
        raise CacheDriftError("embedding_similarity must be in [0.0, 1.0]")
    if not candidate.incoming_query.strip() or not candidate.cached_query.strip():
        raise CacheDriftError("incoming_query and cached_query must be non-empty")

    f_in = extract_query_features(candidate.incoming_query)
    f_ca = extract_query_features(candidate.cached_query)

    if candidate.embedding_similarity < cfg.min_embedding_similarity:
        return CacheDriftVerdict(
            candidate_id=candidate.candidate_id,
            action="BELOW_SIM_THRESHOLD",
            embedding_similarity=candidate.embedding_similarity,
            drift_risk_score=0,
            findings=(),
            suggested_key_salt="",
        )

    findings: List[DriftFinding] = []
    if cfg.check_negations and set(f_in.negations) != set(f_ca.negations):
        findings.append(
            DriftFinding(
                "NEGATION_FLIP",
                "critical",
                f_in.negations,
                f_ca.negations,
                f"Negation/polarity markers differ: incoming={list(f_in.negations)} vs cached={list(f_ca.negations)}",
            )
        )

    if cfg.check_versions and set(f_in.versions) != set(f_ca.versions):
        findings.append(
            DriftFinding(
                "VERSION_MISMATCH",
                "high",
                f_in.versions,
                f_ca.versions,
                f"Version tokens differ: incoming={list(f_in.versions)} vs cached={list(f_ca.versions)}",
            )
        )

    if cfg.check_numbers and set(f_in.numbers) != set(f_ca.numbers):
        findings.append(
            DriftFinding(
                "NUMERIC_DRIFT",
                "high",
                f_in.numbers,
                f_ca.numbers,
                f"Numeric literals/thresholds differ: incoming={list(f_in.numbers)} vs cached={list(f_ca.numbers)}",
            )
        )

    if cfg.check_environments and set(f_in.environments) != set(f_ca.environments):
        findings.append(
            DriftFinding(
                "ENV_BOUNDARY_CROSS",
                "critical",
                f_in.environments,
                f_ca.environments,
                f"Environment/region boundaries differ: incoming={list(f_in.environments)} vs cached={list(f_ca.environments)}",
            )
        )

    if cfg.check_flags and set(f_in.flags) != set(f_ca.flags):
        findings.append(
            DriftFinding(
                "FLAG_DIVERGENCE",
                "medium",
                f_in.flags,
                f_ca.flags,
                f"CLI/query flags differ: incoming={list(f_in.flags)} vs cached={list(f_ca.flags)}",
            )
        )

    risk_score = min(100, sum(_DRIFT_WEIGHTS.get(f.drift_type, 20) for f in findings))
    action = "INVALIDATE_HIT" if risk_score >= cfg.invalidate_risk_threshold else "SAFE_CACHE_HIT"
    salt_parts = list(f_in.environments) + list(f_in.versions) + list(f_in.numbers) + list(f_in.negations)
    salt = "|".join(salt_parts)

    return CacheDriftVerdict(
        candidate_id=candidate.candidate_id,
        action=action,
        embedding_similarity=candidate.embedding_similarity,
        drift_risk_score=risk_score,
        findings=tuple(findings),
        suggested_key_salt=salt,
    )


def audit_cache_hits(
    candidates: Sequence[CacheHitCandidate],
    policy: Optional[DriftPolicy] = None,
) -> BatchDriftReport:
    """Audit a batch of semantic cache hit candidates and compute false-positive hit rate."""
    if not candidates:
        raise CacheDriftError("candidates must be non-empty")
    verdicts = tuple(evaluate_cache_hit(c, policy) for c in candidates)
    safe = sum(1 for v in verdicts if v.action == "SAFE_CACHE_HIT")
    inv = sum(1 for v in verdicts if v.action == "INVALIDATE_HIT")
    below = sum(1 for v in verdicts if v.action == "BELOW_SIM_THRESHOLD")
    eligible = safe + inv
    fp_rate = round(inv / float(eligible), 4) if eligible > 0 else 0.0
    return BatchDriftReport(
        total_candidates=len(candidates),
        safe_hits=safe,
        invalidated_hits=inv,
        below_threshold=below,
        false_positive_rate=fp_rate,
        verdicts=verdicts,
    )
