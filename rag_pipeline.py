"""Retrieval-augmented generation (RAG) indexing, retrieval, and grounding module."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hamdgai.rag_pipeline")

DEFAULT_TOP_K = 3
DEFAULT_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "id": "doc-architecture-001",
        "source": "hamdGAI-architecture",
        "text": (
            "hamdGAI coordinates deterministic tool execution, schema validation, "
            "and structured logging across agent control steps."
        ),
    },
    {
        "id": "doc-rocm-002",
        "source": "rocm-compute-guide",
        "text": (
            "ROCm compute primitives support batched GEMM, FFT, and Cholesky operations "
            "with explicit fallback paths when hardware acceleration is unavailable."
        ),
    },
    {
        "id": "doc-observability-003",
        "source": "telemetry-spec",
        "text": (
            "Service health checks, Prometheus metrics exporters, and structured error "
            "tracking provide runtime observability for production workloads."
        ),
    },
]
_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens for deterministic lexical scoring."""
    if not isinstance(text, str) or not text.strip():
        return set()
    return set(_TOKEN_PATTERN.findall(text.lower()))


class RAGPipeline:
    """In-memory document retriever and grounded answer synthesizer."""

    def __init__(
        self,
        top_k: int = DEFAULT_TOP_K,
        documents: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        self.top_k = max(1, int(top_k)) if top_k is not None else DEFAULT_TOP_K
        self._corpus: List[Dict[str, Any]] = []
        seed_docs = list(documents) if documents is not None else DEFAULT_DOCUMENTS
        self.add_documents(seed_docs)
        logger.info(
            "Initialized RAGPipeline",
            extra={"top_k": self.top_k, "document_count": len(self._corpus)},
        )

    def add_documents(self, documents: Sequence[Dict[str, Any]]) -> int:
        """Validate and index documents into the local retrieval store."""
        added = 0
        try:
            for idx, doc in enumerate(documents):
                if not isinstance(doc, dict):
                    logger.warning("Skipping non-dict document at index %d", idx)
                    continue
                text = str(doc.get("text", "")).strip()
                if not text:
                    logger.warning("Skipping document with empty text at index %d", idx)
                    continue

                doc_id = str(doc.get("id") or f"doc-{len(self._corpus) + 1:03d}")
                source = str(doc.get("source") or "local-corpus")
                tokens = _tokenize(text)
                self._corpus.append(
                    {
                        "id": doc_id,
                        "source": source,
                        "text": text,
                        "tokens": tokens,
                    }
                )
                added += 1

            logger.info("Indexed RAG documents", extra={"added": added, "total": len(self._corpus)})
            return added
        except Exception as exc:
            logger.exception("Failed to index documents into RAGPipeline: %s", exc)
            return added

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[str]:
        """Rank indexed passages by lexical overlap with query and return top-k texts."""
        limit = max(1, int(top_k)) if top_k is not None else self.top_k
        try:
            query_tokens = _tokenize(query)
            if not self._corpus:
                logger.warning("RAG corpus is empty; returning empty passage list.")
                return []

            if not query_tokens:
                return [entry["text"] for entry in self._corpus[:limit]]

            scored: List[tuple[float, int, str]] = []
            for order_idx, entry in enumerate(self._corpus):
                doc_tokens: set[str] = entry["tokens"]
                overlap = len(query_tokens.intersection(doc_tokens))
                if overlap > 0:
                    score = overlap / float(len(query_tokens))
                    scored.append((score, -order_idx, entry["text"]))

            if not scored:
                return [entry["text"] for entry in self._corpus[:limit]]

            scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
            selected = [text for _, _, text in scored[:limit]]
            logger.info(
                "Retrieved RAG passages",
                extra={"query": query, "requested_k": limit, "returned": len(selected)},
            )
            return selected
        except Exception as exc:
            logger.exception("RAG retrieve failed for query '%s': %s", query, exc)
            return [entry["text"] for entry in self._corpus[:limit]]

    def grounded_answer(
        self,
        query: str,
        passages: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Synthesize a structured grounded response dictionary from supplied or retrieved passages."""
        clean_query = query.strip() if isinstance(query, str) and query.strip() else "general task"
        try:
            resolved_passages = (
                [p.strip() for p in passages if isinstance(p, str) and p.strip()]
                if passages is not None
                else self.retrieve(clean_query, top_k=self.top_k)
            )

            if resolved_passages:
                combined_context = " | ".join(resolved_passages)
                answer_text = (
                    f"Grounded Answer for '{clean_query}' "
                    f"({len(resolved_passages)} passages): {combined_context}"
                )
            else:
                answer_text = (
                    f"Grounded Answer for '{clean_query}' "
                    f"(no matching passages found; using baseline fallback)."
                )

            return {
                "query": clean_query,
                "answer": answer_text,
                "passages": resolved_passages,
                "passage_count": len(resolved_passages),
            }
        except Exception as exc:
            logger.exception("grounded_answer encountered an error: %s", exc)
            fallback_answer = f"Grounded Answer for '{clean_query}' (fallback state)."
            return {
                "query": clean_query,
                "answer": fallback_answer,
                "passages": passages or [],
                "passage_count": len(passages) if passages else 0,
            }
