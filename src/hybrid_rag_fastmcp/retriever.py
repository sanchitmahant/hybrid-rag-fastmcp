"""Hybrid Okapi BM25 + Character-Trigram TF-IDF Cosine Retriever with RRF (k=60)."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
import urllib.request
import uuid
from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("hybrid_rag_fastmcp")

from .contracts import DocumentChunk, RagQueryResponse
from .corpus import DEFAULT_CORPUS

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "what",
        "when", "where", "which", "who", "why", "with", "does", "do",
    }
)


def tokenize_words(text: str) -> List[str]:
    """Extract lowercase alphanumeric tokens excluding lightweight stopwords."""
    return [tok for tok in re.findall(r"[a-z0-9_]+", text.lower()) if tok not in _STOPWORDS]


def tokenize_subwords(text: str, n: int = 3) -> List[str]:
    """Extract word tokens plus character n-grams for morphological/fuzzy recall."""
    words = tokenize_words(text)
    grams: List[str] = list(words)
    for word in words:
        if len(word) >= n:
            for idx in range(len(word) - n + 1):
                grams.append(f"~{word[idx : idx + n]}")
    return grams


def chunk_text(text: str, chunk_size: int = 360, overlap: int = 60) -> List[str]:
    """Split text into overlapping character windows aligned on word boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start, end)
            if space_idx > start + overlap:
                end = space_idx
        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(segment)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


class HybridIndex:
    """In-memory Okapi BM25 + Subword TF-IDF Cosine index with RRF (k=60) fusion."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, rrf_k: int = 60) -> None:
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self._docs: List[Dict[str, str]] = []
        self._word_tfs: List[Counter[str]] = []
        self._sub_vecs: List[Dict[str, float]] = []
        self._doc_norms: List[float] = []
        self._word_df: Counter[str] = Counter()
        self._sub_df: Counter[str] = Counter()
        self._avgdl: float = 1.0

    def add_documents(self, docs: List[Dict[str, str]]) -> None:
        """Append documents and rebuild sparse and subword vector statistics."""
        for doc in docs:
            self._docs.append(
                {
                    "id": str(doc["id"]),
                    "source": str(doc.get("source", "internal_kb")),
                    "content": str(doc["content"]),
                }
            )
        self._rebuild()

    def _rebuild(self) -> None:
        n_docs = len(self._docs)
        self._word_tfs = []
        self._word_df = Counter()
        sub_tfs: List[Counter[str]] = []
        self._sub_df = Counter()

        total_len = 0
        for doc in self._docs:
            w_toks = tokenize_words(doc["content"])
            s_toks = tokenize_subwords(doc["content"])
            total_len += len(w_toks)
            w_tf = Counter(w_toks)
            s_tf = Counter(s_toks)
            self._word_tfs.append(w_tf)
            sub_tfs.append(s_tf)
            for term in w_tf:
                self._word_df[term] += 1
            for term in s_tf:
                self._sub_df[term] += 1

        self._avgdl = max(1.0, total_len / max(1, n_docs))
        self._sub_vecs = []
        self._doc_norms = []
        for s_tf in sub_tfs:
            vec: Dict[str, float] = {}
            sq_sum = 0.0
            for term, tf in s_tf.items():
                df = self._sub_df[term]
                idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
                weight = (1.0 + math.log(tf)) * idf
                vec[term] = weight
                sq_sum += weight * weight
            self._sub_vecs.append(vec)
            self._doc_norms.append(math.sqrt(sq_sum) if sq_sum > 0 else 1.0)

    def _bm25_scores(self, query_words: List[str]) -> List[float]:
        n_docs = len(self._docs)
        if not query_words or n_docs == 0:
            return [0.0] * n_docs

        q_counts = Counter(query_words)
        scores = [0.0] * n_docs
        for idx, doc_tf in enumerate(self._word_tfs):
            dl = sum(doc_tf.values())
            score = 0.0
            for term in q_counts:
                tf = doc_tf.get(term, 0)
                if tf == 0:
                    continue
                df = self._word_df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / max(1e-9, denom))
            scores[idx] = score
        return scores

    def _vector_cosine_scores(self, query_subwords: List[str]) -> List[float]:
        n_docs = len(self._docs)
        if not query_subwords or n_docs == 0:
            return [0.0] * n_docs

        q_tf = Counter(query_subwords)
        q_vec: Dict[str, float] = {}
        q_sq = 0.0
        for term, tf in q_tf.items():
            df = self._sub_df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            weight = (1.0 + math.log(tf)) * idf
            q_vec[term] = weight
            q_sq += weight * weight

        if q_sq <= 0.0:
            return [0.0] * n_docs
        q_norm = math.sqrt(q_sq)

        scores = [0.0] * n_docs
        for idx, doc_vec in enumerate(self._sub_vecs):
            dot = sum(val * doc_vec.get(term, 0.0) for term, val in q_vec.items())
            scores[idx] = dot / (q_norm * self._doc_norms[idx]) if dot > 0 else 0.0
        return scores

    def _stage2_rerank_score(
        self,
        query_words: List[str],
        doc_content: str,
        rrf_norm: float,
    ) -> float:
        """Compute Stage-2 IDF-coverage + adjacent-bigram proximity rerank score."""
        doc_words = tokenize_words(doc_content)
        if not query_words or not doc_words:
            return round(0.45 * rrf_norm, 6)

        n_docs = max(1, len(self._docs))
        doc_set = set(doc_words)
        q_unique = list(dict.fromkeys(query_words))

        total_idf = 0.0
        matched_idf = 0.0
        for term in q_unique:
            df = self._word_df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) if df > 0 else 0.5
            total_idf += idf
            if term in doc_set:
                matched_idf += idf
        idf_cov = matched_idf / max(1e-9, total_idf)

        if len(query_words) >= 2 and len(doc_words) >= 2:
            q_bigrams = {(query_words[i], query_words[i + 1]) for i in range(len(query_words) - 1)}
            d_bigrams = {(doc_words[i], doc_words[i + 1]) for i in range(len(doc_words) - 1)}
            d_skipgrams = {(doc_words[i], doc_words[i + 2]) for i in range(len(doc_words) - 2)}
            exact_bi = len(q_bigrams & d_bigrams)
            skip_bi = len(q_bigrams & d_skipgrams) * 0.5
            proximity = min(1.0, (exact_bi + skip_bi) / max(1, len(q_bigrams)))
        else:
            proximity = idf_cov

        return round(min(1.0, (0.45 * rrf_norm) + (0.35 * idf_cov) + (0.20 * proximity)), 6)

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_cosine: float = 0.15,
        enable_reranker: bool = True,
        retrieval_mode: str = "hybrid_rerank",
    ) -> Tuple[List[DocumentChunk], bool]:
        """Run BM25, Vector, Hybrid RRF (k=60), or Hybrid + Stage-2 Reranker; returns (chunks, abstained)."""
        if not self._docs or not query.strip():
            return [], True

        effective_mode = retrieval_mode
        if retrieval_mode == "hybrid_rerank" and not enable_reranker:
            effective_mode = "hybrid_rrf"

        q_words = tokenize_words(query)
        q_subs = tokenize_subwords(query)
        bm25 = self._bm25_scores(q_words)
        vecs = self._vector_cosine_scores(q_subs)

        bm25_order = sorted(range(len(self._docs)), key=lambda i: bm25[i], reverse=True)
        vec_order = sorted(range(len(self._docs)), key=lambda i: vecs[i], reverse=True)

        bm25_ranks = {doc_idx: rank + 1 for rank, doc_idx in enumerate(bm25_order) if bm25[doc_idx] > 0}
        vec_ranks = {doc_idx: rank + 1 for rank, doc_idx in enumerate(vec_order) if vecs[doc_idx] > 0}

        if effective_mode == "bm25_only":
            active_indices = set(bm25_ranks)
        elif effective_mode == "vector_only":
            active_indices = set(vec_ranks)
        else:
            active_indices = set(bm25_ranks) | set(vec_ranks)

        if not active_indices:
            return [], True

        max_vec = max((vecs[i] for i in active_indices), default=0.0)
        max_bm25 = max((bm25[i] for i in active_indices), default=0.0)
        q_set = set(q_words)
        max_word_overlap = max((len(q_set & set(self._word_tfs[i].keys())) for i in active_indices), default=0)

        if effective_mode == "vector_only":
            if max_vec < max(0.22, min_cosine):
                return [], True
        elif effective_mode == "bm25_only":
            if max_bm25 <= 0.0:
                return [], True
        else:
            if max_bm25 <= 0.0 and max_vec < max(0.22, min_cosine):
                return [], True
            # Reject single-incidental word or trigram collision on unrelated multi-word OOD prompts
            if len(q_set) >= 3 and max_word_overlap <= 1 and max_vec < max(0.22, min_cosine):
                return [], True

        fused: List[Tuple[int, float]] = []
        for idx in active_indices:
            if effective_mode == "bm25_only":
                fused.append((idx, bm25[idx]))
            elif effective_mode == "vector_only":
                fused.append((idx, vecs[idx]))
            else:
                rrf = 0.0
                if idx in bm25_ranks:
                    rrf += 1.0 / (self.rrf_k + bm25_ranks[idx])
                if idx in vec_ranks:
                    rrf += 1.0 / (self.rrf_k + vec_ranks[idx])
                fused.append((idx, rrf + (vecs[idx] * 1e-4)))

        fused.sort(key=lambda pair: pair[1], reverse=True)
        max_possible_rrf = 2.0 / (self.rrf_k + 1.0)
        do_rerank = effective_mode == "hybrid_rerank"
        pool_limit = max(top_k * 3, 8) if do_rerank else max(1, top_k)

        candidates: List[Tuple[float, DocumentChunk]] = []
        for idx, raw_score in fused[:pool_limit]:
            doc = self._docs[idx]
            if effective_mode == "bm25_only":
                norm_conf = min(1.0, raw_score / max(1.0, max_bm25))
                rrf_out = 0.0
            elif effective_mode == "vector_only":
                norm_conf = min(1.0, raw_score)
                rrf_out = 0.0
            else:
                norm_conf = min(1.0, raw_score / max_possible_rrf)
                rrf_out = raw_score
            rerank_val = (
                self._stage2_rerank_score(q_words, doc["content"], norm_conf)
                if do_rerank
                else round(norm_conf, 6)
            )
            final_score = round(min(1.0, rerank_val if do_rerank else norm_conf), 4)
            candidates.append(
                (
                    rerank_val if do_rerank else raw_score,
                    DocumentChunk(
                        id=doc["id"],
                        source=doc["source"],
                        content=doc["content"],
                        score=final_score,
                        bm25_score=round(bm25[idx], 4),
                        vector_score=round(vecs[idx], 4),
                        rrf_score=round(rrf_out, 6),
                        rerank_score=round(rerank_val, 4),
                    ),
                )
            )
        if do_rerank:
            candidates.sort(key=lambda pair: pair[0], reverse=True)
        results = [item[1] for item in candidates[: max(1, top_k)]]
        return results, False


def compute_faithfulness(answer: str, chunks: List[DocumentChunk]) -> float:
    """Measure fraction of answer content tokens grounded in retrieved chunks."""
    answer_tokens = tokenize_words(answer)
    if not answer_tokens or not chunks:
        return 0.0
    evidence_vocab = set()
    for ch in chunks:
        evidence_vocab.update(tokenize_words(ch.content))
        evidence_vocab.update(tokenize_words(ch.id))
    grounded = sum(1 for tok in answer_tokens if tok in evidence_vocab)
    return round(grounded / len(answer_tokens), 4)


def _has_only_grounded_numbers(answer: str, chunks: List[DocumentChunk]) -> bool:
    """Reject LLM answers containing numeric claims absent from retrieved evidence."""
    ans_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", answer))
    if not ans_nums:
        return True
    evidence = " ".join(f"{c.id} {c.content}" for c in chunks)
    ev_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", evidence))
    return ans_nums.issubset(ev_nums)


def _default_free_llm_synth(prompt: str, chunks: List[DocumentChunk]) -> Tuple[str, str, str]:
    """Call Gemini primary or Groq failover using stdlib urllib with strict timeouts."""
    evidence_lines = "\n".join(f"[{c.id}] {c.content}" for c in chunks)
    sys_msg = (
        "Answer in 2 concise sentences using ONLY facts and numbers in the retrieved evidence. "
        "Cite source IDs in square brackets. Never invent metrics."
    )
    user_msg = f"Question: {prompt}\n\nRetrieved Evidence:\n{evidence_lines}"

    gem_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gem_key:
        model = "gemini-flash-lite-latest"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gem_key}"
        payload = json.dumps({
            "systemInstruction": {"parts": [{"text": sys_msg}]},
            "contents": [{"parts": [{"text": user_msg}]}],
            "generationConfig": {"maxOutputTokens": 180, "temperature": 0.1},
        }).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    return text, "gemini", model
        except Exception:
            pass

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        model = "openai/gpt-oss-20b"
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            "max_tokens": 180,
            "temperature": 0.1,
        }).encode("utf-8")
        try:
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=payload,
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json", "User-Agent": "HybridRagFastMCP/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = str(data["choices"][0]["message"].get("content") or "").strip()
                if text:
                    return text, "groq", model
        except Exception:
            pass

    raise RuntimeError("NO_LIVE_LLM_SYNTHESIS")


class HybridKnowledgeEngine:
    """Hybrid BM25 + Subword Cosine RRF knowledge engine with fail-closed abstention."""

    def __init__(
        self,
        corpus: Optional[List[Dict[str, str]]] = None,
        llm_synth: Optional[Callable[[str, List[DocumentChunk]], Tuple[str, str, str]]] = None,
    ) -> None:
        self.index = HybridIndex()
        self.index.add_documents(corpus if corpus is not None else DEFAULT_CORPUS)
        self._llm_synth = llm_synth or _default_free_llm_synth

    def ingest_document(self, doc_id: str, title: str, content: str, source: str = "runtime_ingest") -> int:
        windows = chunk_text(f"{title}. {content}")
        docs = [
            {"id": f"{doc_id}#c{i}", "source": source, "content": seg}
            for i, seg in enumerate(windows)
        ]
        self.index.add_documents(docs)
        return len(docs)

    def query(
        self,
        prompt: str,
        top_k: int = 3,
        min_cosine: float = 0.15,
        enable_reranker: bool = True,
        retrieval_mode: str = "hybrid_rerank",
        use_llm: bool = False,
    ) -> RagQueryResponse:
        t0 = time.perf_counter()
        trace_id = f"rag_{uuid.uuid4().hex[:12]}"
        chunks, abstained = self.index.search(
            prompt,
            top_k=top_k,
            min_cosine=min_cosine,
            enable_reranker=enable_reranker,
            retrieval_mode=retrieval_mode,
        )
        if abstained or not chunks:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            logger.info(json.dumps({"trace_id": trace_id, "abstained": True, "reranked": enable_reranker, "latency_ms": elapsed}))
            return RagQueryResponse(
                answer="NO_GROUNDED_MATCH: Query fell below retrieval grounding floor.",
                citations=[],
                retrieved_chunks=[],
                abstained=True,
                faithfulness_score=0.0,
                latency_ms=elapsed,
                reranked=enable_reranker,
                trace_id=trace_id,
                synthesis_mode="FAIL_CLOSED_ABSTAINED",
            )

        citations = [c.id for c in chunks]
        extractive = " ".join(c.content for c in chunks)
        answer = extractive
        synthesis_mode = "DETERMINISTIC_EXTRACTIVE"
        provider_used: Optional[str] = None
        model_used: Optional[str] = None

        if use_llm:
            try:
                candidate, prov, model = self._llm_synth(prompt, chunks)
                cand_faith = compute_faithfulness(candidate, chunks)
                if cand_faith >= 0.45 and _has_only_grounded_numbers(candidate, chunks):
                    answer = candidate
                    synthesis_mode = f"LIVE_{prov.upper()}_GROUNDED"
                    provider_used = prov
                    model_used = model
                else:
                    synthesis_mode = "FALLBACK_EXTRACTIVE_UNGROUNDED_LLM"
            except Exception:
                synthesis_mode = "DETERMINISTIC_EXTRACTIVE_NO_KEY"

        faithfulness = compute_faithfulness(answer, chunks)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        logger.info(
            json.dumps(
                {
                    "trace_id": trace_id,
                    "abstained": False,
                    "reranked": enable_reranker,
                    "top_citation": citations[0],
                    "faithfulness": faithfulness,
                    "synthesis_mode": synthesis_mode,
                    "latency_ms": elapsed,
                }
            )
        )
        return RagQueryResponse(
            answer=answer,
            citations=citations,
            retrieved_chunks=chunks,
            abstained=False,
            faithfulness_score=faithfulness,
            latency_ms=elapsed,
            reranked=enable_reranker,
            trace_id=trace_id,
            synthesis_mode=synthesis_mode,
            provider_used=provider_used,
            model_used=model_used,
        )
