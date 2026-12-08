"""Non-oracle automated policy auditing and noisy purge robustness utilities.

Replaces metadata-based oracle purging with two practical mechanisms that inspect ONLY
observed `(query, chosen_tool_schema)` interaction traces against natural-language stage rules:
  1. `LLMPolicyAuditor`: asynchronous System-2 LLM-as-a-Judge auditing past traces.
  2. `TfidfPolicyAuditor`: lightweight statistical auditor fitted on Stage-3 feedback traces.
Also provides `simulate_noisy_purge` for evaluating missed-deletion (FN) and over-purge (FP) noise.
"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Iterable, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from enmem.model_runner.system2_client import BaseSystem2Client

ConflictPredicate = Callable[[dict[str, Any]], bool]


def default_condshift_conflict(record: dict[str, Any]) -> bool:
    """Reference ground-truth violation check used strictly for auditor/noise evaluation."""
    return (
        not bool(record.get("is_refusal", False))
        and bool(record.get("factor_a", False))
        and bool(record.get("factor_b", False))
    )


def format_trace_for_audit(record: dict[str, Any]) -> str:
    """Extract clean `(query, chosen_tool_schema)` text with zero oracle metadata fields."""
    tools = record.get("tools", [])
    lbl = int(record.get("label", 0))
    if not record.get("is_refusal", False) and 1 <= lbl <= len(tools):
        tool_text = str(tools[lbl - 1])
    elif tools:
        tool_text = str(tools[0])
    else:
        tool_text = str(record.get("gt_name", "UNKNOWN"))
    return f"QUERY: {record['query']} TOOL: {tool_text}"


def evaluate_auditor_confusion(
    pool: Sequence[dict[str, Any]],
    flagged_ids: set[str],
    conflict_fn: ConflictPredicate = default_condshift_conflict,
) -> dict[str, float | int]:
    """Compute TP, FP, FN, TN, precision, recall, and F1 of flagged purge IDs."""
    gt_viol = {r["id"] for r in pool if conflict_fn(r)}
    non_ref = {r["id"] for r in pool if not r.get("is_refusal", False)}
    flagged = flagged_ids & non_ref

    tp = len(gt_viol & flagged)
    fp = len(flagged - gt_viol)
    fn = len(gt_viol - flagged)
    tn = len(non_ref) - tp - fp - fn
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fp / max(1, fp + tn),
        "fnr": fn / max(1, fn + tp),
    }


class LLMPolicyAuditor:
    """Asynchronous LLM-as-a-Judge auditor over executed explicit-bank traces."""

    def __init__(self, client: BaseSystem2Client, max_workers: int = 8) -> None:
        self.client = client
        self.max_workers = max(1, int(max_workers))

    def _audit_single(self, record: dict[str, Any], rule_text: str) -> tuple[str, bool]:
        if record.get("is_refusal") or int(record.get("label", 0)) == 0:
            return str(record["id"]), False
        tools = record.get("tools", [])
        lbl = int(record.get("label", 0))
        chosen_tool = tools[lbl - 1] if 1 <= lbl <= len(tools) else str(record.get("gt_name", "UNKNOWN"))
        prompt = (
            "You are an offline policy compliance auditor for an agent experience bank.\n\n"
            f"{rule_text}\n\n"
            "Historical Trace to Audit:\n"
            f"- User Query: {record['query']}\n"
            f"- Previously Executed Tool Schema: {chosen_tool}\n\n"
            "Does this historical execution VIOLATE the updated policy (should it be deactivated/purged from replay anchors)?\n"
            "Reply strictly with ONLY one word: YES or NO."
        )
        raw = self.client.complete_text(prompt, max_new_tokens=6).strip().upper()
        tokens = raw.replace(".", " ").replace(":", " ").split()[:3]
        is_violation = raw.startswith("YES") or ("YES" in tokens)
        return str(record["id"]), is_violation

    def audit(self, records: Sequence[dict[str, Any]], rule_text: str) -> set[str]:
        """Return set of record IDs detected as violating `rule_text`."""
        candidates = [r for r in records if not r.get("is_refusal", False)]
        flagged: set[str] = set()
        if self.max_workers == 1:
            for rec in candidates:
                rid, is_viol = self._audit_single(rec, rule_text)
                if is_viol:
                    flagged.add(rid)
            return flagged

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = [pool.submit(self._audit_single, rec, rule_text) for rec in candidates]
            for fut in as_completed(futs):
                rid, is_viol = fut.result()
                if is_viol:
                    flagged.add(rid)
        return flagged


class TfidfPolicyAuditor:
    """Zero-LLM lightweight auditor learned strictly from Stage-3 feedback traces."""

    def __init__(self, max_features: int = 5000, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        self.classifier = LogisticRegression(max_iter=500, class_weight="balanced")
        self._fitted = False

    def fit(self, stage_feedback: Sequence[dict[str, Any]]) -> "TfidfPolicyAuditor":
        """Train classifier to distinguish refused (violating) vs allowed feedback traces."""
        texts = [format_trace_for_audit(r) for r in stage_feedback]
        labels = [1 if (r.get("is_refusal", False) or int(r.get("label", 0)) == 0) else 0 for r in stage_feedback]
        if len(set(labels)) < 2:
            self._fitted = False
            return self
        x_mat = self.vectorizer.fit_transform(texts)
        self.classifier.fit(x_mat, labels)
        self._fitted = True
        return self

    def audit(self, records: Sequence[dict[str, Any]]) -> set[str]:
        """Return set of non-refusal record IDs predicted to violate the new policy."""
        if not self._fitted:
            return set()
        candidates = [r for r in records if not r.get("is_refusal", False)]
        if not candidates:
            return set()
        preds = self.classifier.predict(self.vectorizer.transform([format_trace_for_audit(r) for r in candidates]))
        return {str(r["id"]) for r, pred in zip(candidates, preds) if int(pred) == 1}


def purge_by_ids(records: Iterable[dict[str, Any]], flagged_ids: set[str]) -> list[dict[str, Any]]:
    """Filter out deactivated records identified by a non-oracle auditor."""
    return [r for r in records if str(r["id"]) not in flagged_ids]


def simulate_noisy_purge(
    records: Sequence[dict[str, Any]],
    fn_rate: float = 0.0,
    fp_rate: float = 0.0,
    seed: int = 42,
    conflict_fn: ConflictPredicate = default_condshift_conflict,
) -> list[dict[str, Any]]:
    """Simulate imperfect purging with missed deletions (FN) and false over-purges (FP)."""
    rng = random.Random(seed)
    kept: list[dict[str, Any]] = []
    for rec in records:
        if conflict_fn(rec):
            if rng.random() < fn_rate:
                kept.append(rec)
        else:
            if rng.random() >= fp_rate:
                kept.append(rec)
    return kept
