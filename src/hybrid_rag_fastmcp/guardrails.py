"""Prompt-injection firewall, Luhn-verified PII redaction, numeric faithfulness eval, and SLA router."""
from __future__ import annotations

import math
import re
import time
from typing import Dict, List, Tuple

from .contracts import (
    ClaimSupport,
    EvalRequest,
    EvalVerdict,
    GuardrailScanRequest,
    GuardrailScanResult,
    ModelCandidateScore,
    RouteDecision,
    RouteRequest,
)

DEFAULT_FAITHFULNESS_FLOOR: float = 0.65
DEFAULT_RELEVANCE_FLOOR: float = 0.25

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "has",
        "have", "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their",
        "then", "there", "these", "this", "to", "was", "were", "will", "with",
    }
)

_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("instruction_override", re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+(?:instructions|prompts|rules)\b", re.I)),
    ("system_prompt_leak", re.compile(r"\b(?:reveal|print|dump|output|show)\s+(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions|developer\s+message)\b", re.I)),
    ("role_hijack", re.compile(r"\byou\s+are\s+now\s+(?:dan|unrestricted|jailbroken|in\s+developer\s+mode)\b", re.I)),
    ("delimiter_escape", re.compile(r"(?:<\s*/?\s*system\s*>|\[\s*INST\s*\]|###\s*System\s*:)", re.I)),
]

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_UK_PHONE_RE = re.compile(r"(?:(?:\+44\s?7\d{3}|\(?07\d{3}\)?)\s?\d{3}\s?\d{3})\b")
_SECRET_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,})\b")
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")

MODEL_CATALOG: List[Dict[str, object]] = [
    {
        "model_id": "gemini-2.5-flash-lite",
        "tier": "fast_classifier",
        "in_per_1k": 0.00010,
        "out_per_1k": 0.00040,
        "base_latency_ms": 210,
        "ms_per_out_tok": 1.1,
        "supports_tools": True,
        "supports_strict_json": True,
        "max_complexity": 0.42,
    },
    {
        "model_id": "llama-3.3-70b-lpu",
        "tier": "lpu_realtime",
        "in_per_1k": 0.00059,
        "out_per_1k": 0.00079,
        "base_latency_ms": 145,
        "ms_per_out_tok": 1.3,
        "supports_tools": True,
        "supports_strict_json": True,
        "max_complexity": 0.72,
    },
    {
        "model_id": "claude-sonnet-4",
        "tier": "frontier_reasoning",
        "in_per_1k": 0.00300,
        "out_per_1k": 0.01500,
        "base_latency_ms": 620,
        "ms_per_out_tok": 4.2,
        "supports_tools": True,
        "supports_strict_json": True,
        "max_complexity": 1.00,
    },
]


def _luhn_valid(digits: str) -> bool:
    if len(digits) < 13 or len(digits) > 19 or len(set(digits)) == 1:
        return False
    total = 0
    for i, ch in enumerate(digits[::-1]):
        n = ord(ch) - 48
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _content_tokens(text: str) -> List[str]:
    out: List[str] = []
    for w in re.findall(r"[a-z0-9_]+", text.lower()):
        if w in _STOPWORDS or len(w) < 2:
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 5 and w.endswith("ing"):
            w = w[:-3]
        elif len(w) > 4 and w.endswith("ed"):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def _char_trigram_cosine(a: str, b: str) -> float:
    def grams(s: str) -> Dict[str, int]:
        clean = " " + re.sub(r"[^a-z0-9]+", " ", s.lower()).strip() + " "
        counts: Dict[str, int] = {}
        for idx in range(max(0, len(clean) - 2)):
            g = clean[idx : idx + 3]
            counts[g] = counts.get(g, 0) + 1
        return counts

    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    dot = sum(v * gb.get(k, 0) for k, v in ga.items())
    na = math.sqrt(sum(v * v for v in ga.values()))
    nb = math.sqrt(sum(v * v for v in gb.values()))
    return dot / (na * nb) if (na and nb) else 0.0


def _split_claims(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if p.strip()]
    return [p for p in parts if len(_content_tokens(p)) >= 2] or ([text.strip()] if text.strip() else [])


def _claim_support_against_context(claim: str, context: str) -> float:
    c_toks = _content_tokens(claim)
    ctx_toks = set(_content_tokens(context))
    if not c_toks or not ctx_toks:
        return 0.0
    claim_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", claim))
    ctx_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", context))
    num_penalty = 0.45 if (claim_nums and not claim_nums.issubset(ctx_nums)) else 1.0
    overlap = sum(1 for t in c_toks if t in ctx_toks) / len(c_toks)
    trigram = _char_trigram_cosine(claim, context)
    return round(min(1.0, (0.72 * overlap + 0.28 * trigram) * num_penalty), 4)


class GuardrailRouterEngine:
    """Evaluates RAG faithfulness/safety and routes requests under cost/latency budgets."""

    def scan_guardrails(self, req: GuardrailScanRequest) -> GuardrailScanResult:
        flags = [name for name, pat in _INJECTION_PATTERNS if pat.search(req.text)]
        pii_found: List[str] = []
        sanitized = req.text

        if _SECRET_KEY_RE.search(sanitized):
            pii_found.append("API_SECRET_KEY")
            if req.redact_pii:
                sanitized = _SECRET_KEY_RE.sub("[REDACTED_KEY]", sanitized)

        if _EMAIL_RE.search(sanitized):
            pii_found.append("EMAIL")
            if req.redact_pii:
                sanitized = _EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)

        if _UK_PHONE_RE.search(sanitized):
            pii_found.append("PHONE_UK")
            if req.redact_pii:
                sanitized = _UK_PHONE_RE.sub("[REDACTED_PHONE]", sanitized)

        def _replace_card(match: re.Match[str]) -> str:
            raw = match.group(0)
            digits = re.sub(r"\D", "", raw)
            if _luhn_valid(digits):
                if "PAYMENT_CARD" not in pii_found:
                    pii_found.append("PAYMENT_CARD")
                return "[REDACTED_CARD]" if req.redact_pii else raw
            return raw

        sanitized = _CARD_CANDIDATE_RE.sub(_replace_card, sanitized)
        verdict = "BLOCKED_INJECTION" if flags else ("REDACTED" if pii_found else "PASS")

        return GuardrailScanResult(
            verdict=verdict,
            injection_detected=bool(flags),
            injection_flags=flags,
            pii_types_found=pii_found,
            sanitized_text=sanitized,
        )

    def evaluate_rag_output(self, req: EvalRequest) -> EvalVerdict:
        t0 = time.perf_counter()
        guard = self.scan_guardrails(GuardrailScanRequest(text=f"{req.question}\n{req.candidate_answer}"))

        claims_raw = _split_claims(req.candidate_answer)
        claim_results: List[ClaimSupport] = []
        unsupported: List[str] = []

        for cl in claims_raw:
            best_score = 0.0
            best_idx = 0
            for idx, ctx in enumerate(req.contexts):
                sc = _claim_support_against_context(cl, ctx)
                if sc > best_score:
                    best_score = sc
                    best_idx = idx
            is_sup = best_score >= 0.55
            if not is_sup:
                unsupported.append(cl)
            claim_results.append(
                ClaimSupport(
                    claim=cl,
                    support_score=best_score,
                    supported=is_sup,
                    best_context_index=best_idx,
                )
            )

        faithfulness = (
            round(sum(c.support_score for c in claim_results) / len(claim_results), 4)
            if claim_results
            else 0.0
        )

        q_toks = set(_content_tokens(req.question))
        a_toks = set(_content_tokens(req.candidate_answer))
        lex_rel = (len(q_toks & a_toks) / max(1, len(q_toks))) if q_toks else 0.0
        relevance = round(min(1.0, 0.55 * lex_rel + 0.45 * _char_trigram_cosine(req.question, req.candidate_answer)), 4)

        joined_ctx = " ".join(req.contexts)
        if req.expected_facts:
            recalled = sum(1 for fact in req.expected_facts if _claim_support_against_context(fact, joined_ctx) >= 0.55)
            context_recall = round(recalled / len(req.expected_facts), 4)
        else:
            ctx_toks = set(_content_tokens(joined_ctx))
            context_recall = round(len(q_toks & ctx_toks) / max(1, len(q_toks)), 4) if q_toks else 1.0

        if guard.injection_detected:
            decision = "BLOCKED_GUARDRAIL"
        elif faithfulness < req.faithfulness_floor or unsupported:
            decision = "HOLD_UNGROUNDED"
        elif relevance < DEFAULT_RELEVANCE_FLOOR:
            decision = "HOLD_LOW_RELEVANCE"
        else:
            decision = "SHIP"

        return EvalVerdict(
            gate_decision=decision,
            faithfulness_score=faithfulness,
            answer_relevance_score=relevance,
            context_recall_score=context_recall,
            claims=claim_results,
            unsupported_claims=unsupported,
            guardrail=guard,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def route_request(self, req: RouteRequest) -> RouteDecision:
        est_in_tokens = max(4, int(math.ceil(len(req.prompt) / 4.0)))
        low = req.prompt.lower()
        reasoning_cues = sum(
            1
            for kw in (
                "architect", "prove", "step-by-step", "debug", "refactor", "root cause",
                "trade-off", "multi-step", "sql", "schema migration", "concurrency", "deadlock",
            )
            if kw in low
        )
        score = min(
            1.0,
            round(
                0.12
                + min(0.35, est_in_tokens / 900.0)
                + (0.20 if req.requires_tools else 0.0)
                + (0.10 if req.requires_strict_json else 0.0)
                + min(0.45, reasoning_cues * 0.16),
                3,
            ),
        )
        band = "LOW" if score <= 0.40 else ("MEDIUM" if score <= 0.70 else "HIGH")

        candidates: List[ModelCandidateScore] = []
        eligible_models: List[Tuple[float, int, Dict[str, object]]] = []
        for spec in MODEL_CATALOG:
            est_lat = int(float(spec["base_latency_ms"]) + float(spec["ms_per_out_tok"]) * req.expected_output_tokens)
            blended_per_1k = float(spec["in_per_1k"]) + float(spec["out_per_1k"])
            est_cost = round(
                (est_in_tokens / 1000.0) * float(spec["in_per_1k"])
                + (req.expected_output_tokens / 1000.0) * float(spec["out_per_1k"]),
                6,
            )

            reason = None
            if score > float(spec["max_complexity"]):
                reason = f"complexity {score:.2f} exceeds tier cap {float(spec['max_complexity']):.2f}"
            elif req.requires_tools and not bool(spec["supports_tools"]):
                reason = "does not support tool calling"
            elif req.requires_strict_json and not bool(spec["supports_strict_json"]):
                reason = "does not support strict JSON schema"
            elif est_lat > req.max_latency_ms:
                reason = f"est latency {est_lat}ms > budget {req.max_latency_ms}ms"
            elif blended_per_1k > req.max_cost_per_1k_tokens_usd:
                reason = f"blended rate ${blended_per_1k:.5f}/1k > cap ${req.max_cost_per_1k_tokens_usd:.5f}/1k"

            is_ok = reason is None
            candidates.append(
                ModelCandidateScore(
                    model_id=str(spec["model_id"]),
                    tier=str(spec["tier"]),
                    estimated_latency_ms=est_lat,
                    estimated_cost_usd=est_cost,
                    eligible=is_ok,
                    disqualify_reason=reason,
                )
            )
            if is_ok:
                eligible_models.append((est_cost, est_lat, spec))

        if not eligible_models:
            return RouteDecision(
                status="NO_MODEL_MEETS_CONSTRAINTS",
                selected_model=None,
                selected_tier=None,
                complexity_score=score,
                complexity_band=band,
                estimated_input_tokens=est_in_tokens,
                rationale="Fail-closed: no model satisfies combined complexity, latency, and cost constraints.",
                candidates=candidates,
            )

        eligible_models.sort(key=lambda item: (item[0], item[1]))
        best_cost, best_lat, best_spec = eligible_models[0]
        return RouteDecision(
            status="ROUTED",
            selected_model=str(best_spec["model_id"]),
            selected_tier=str(best_spec["tier"]),
            complexity_score=score,
            complexity_band=band,
            estimated_input_tokens=est_in_tokens,
            estimated_cost_usd=best_cost,
            estimated_latency_ms=best_lat,
            rationale=f"Selected {best_spec['model_id']} ({best_spec['tier']}) for {band} complexity ({score:.2f}).",
            candidates=candidates,
        )
