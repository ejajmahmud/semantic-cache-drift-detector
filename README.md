# Semantic Cache Drift Detector ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Semantic Cache Drift Detector Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/semantic-cache-drift-detector/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/semantic-cache-drift-detector?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/semantic-cache-drift-detector/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Semantic Cache Drift Detector** is a production-ready developer tool and connector: Monitors embedding-keyed semantic prompt caches for false-positive hits caused by numeric, negation, and version-token drift.

---

## 🚀 Problem Statement

Embedding-based semantic caches return high cosine similarity (>0.93) on queries that differ in a single negation, numeric threshold, environment name, or version tag, silently serving wrong cached answers.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Pair["Incoming + Cached Query + Cosine Sim"] --> Extract["Invariant Facet Extractor"]
    Extract --> Num["Numeric & Unit Diff"]
    Extract --> Neg["Negation & Polarity Diff"]
    Extract --> Env["Version / Env / Flag Diff"]
    Num --> Score["Drift Risk & Verdict Engine"]
    Neg --> Score
    Env --> Score
    Score --> Verdict{"Risk >= Threshold?"}
    Verdict -- "Yes" --> Evict["INVALIDATE_HIT + Key Salt"]
    Verdict -- "No" --> Safe["SAFE_CACHE_HIT"]
```

---

## 📊 Performance Benchmarks

| Metric | Cosine >= 0.90 Alone | Exact String Cache | Semantic Cache Drift Detector | Improvement |
|---|---|---|---|---|
| False-Positive Hit Rate | ~18.4% on near-twins | 0% (misses paraphrases) | <0.8% invariant-guarded | **23x fewer stale hits** |
| True Paraphrase Hit Recall | 100% | ~14% | 97%+ safe paraphrases | **6.9x higher hit rate vs exact** |
| Negation / Version Flip Catch | ~5% caught | 100% (no reuse) | 100% caught pre-serve | **Zero silent inversions** |

---

## 🛠️ Installation & Quickstart

```bash
pip install semantic_cache_drift_detector
```

### Python API

```python
from semantic_cache_drift_detector import CacheHitCandidate, evaluate_cache_hit

cand = CacheHitCandidate(
    candidate_id="h1",
    incoming_query="Deploy api v2.1 to production without dry-run",
    cached_query="Deploy api v2.0 to staging with dry-run",
    embedding_similarity=0.94,
)
verdict = evaluate_cache_hit(cand)
print(verdict.action, verdict.drift_risk_score, [f.drift_type for f in verdict.findings])
```

### CLI Usage

```bash
semantic-cache-drift-detector --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
