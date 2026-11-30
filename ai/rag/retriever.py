"""Milestone 2: Semantic RAG Retriever & Vector Store.

Embeds curated domain/security knowledge from `ai/rag/knowledge_base.json`
into dense semantic vectors using CodeBERT (`microsoft/codebert-base` from the
local adapter cache or Hugging Face cache) and retrieves the top-k most
relevant security rules and repair patterns via Cosine Similarity.

Includes an automatic TF-IDF / n-gram vector fallback so the retriever never
crashes if run offline without PyTorch/Transformers loaded.
"""

import argparse
import json
import math
import os
import re
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.defect.config import ADAPTER_DIR, MODEL_NAME, get_inference_device

KB_PATH = Path(__file__).resolve().parent / "knowledge_base.json"



class CodeRAGRetriever:
    """Semantic Vector Store and Retriever for Autonomous Web (Milestone 2)."""

    def __init__(self, kb_path: Path = KB_PATH, use_neural: bool = True, security_only: bool = False):
        self.kb_path = Path(kb_path)
        if not self.kb_path.exists():
            raise FileNotFoundError(f"Knowledge base file not found: {self.kb_path}")

        with open(self.kb_path, "r", encoding="utf-8") as f:
            self.documents: List[Dict[str, Any]] = json.load(f)

        if security_only:
            self.documents = [doc for doc in self.documents if doc.get("id", "").startswith("SEC-")]

        self.corpus_texts = [self._format_doc(doc) for doc in self.documents]
        self.backend = "tfidf_cosine_vector"
        self.tokenizer = None
        self.encoder = None
        self.doc_embeddings = None

        self.fallback_reason = None
        if use_neural:
            try:
                global torch, F
                import torch
                import torch.nn.functional as F
                from transformers import AutoModel, AutoTokenizer
                self.device = get_inference_device()
                tok_source = str(ADAPTER_DIR) if ADAPTER_DIR.exists() else MODEL_NAME
                self.tokenizer = AutoTokenizer.from_pretrained(tok_source, local_files_only=True)
                self.encoder = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True).to(self.device)
                self.encoder.eval()
                self.doc_embeddings = self._neural_embed(self.corpus_texts)
                self.backend = "codebert_dense_768d"
            except Exception as exc:
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                self.backend = "tfidf_cosine_vector"

        # Always build lexical/IDF vector representations for hybrid semantic + keyword precision
        self.idf_weights, self.sparse_doc_vecs = self._build_sparse_index(self.corpus_texts)

    @staticmethod
    def _format_doc(doc: Dict[str, Any]) -> str:
        kw = " ".join(doc.get("keywords", []))
        return (
            f"{doc.get('id', '')} {doc.get('category', '')} {doc.get('title', '')} "
            f"{kw} {doc.get('rule', '')} {doc.get('vulnerable_pattern', '')} "
            f"{doc.get('secure_pattern', '')}"
        )

    @staticmethod
    def _tokenize_terms(text: str) -> List[str]:
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def _build_sparse_index(self, texts: List[str]):
        tokenized_docs = [self._tokenize_terms(t) for t in texts]
        n_docs = len(tokenized_docs)
        df: Counter = Counter()
        for toks in tokenized_docs:
            for term in set(toks):
                df[term] += 1

        idf = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }

        doc_vecs = []
        for toks in tokenized_docs:
            tf = Counter(toks)
            vec = {term: (count / max(len(toks), 1)) * idf.get(term, 1.0) for term, count in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            doc_vecs.append({k: v / norm for k, v in vec.items()})

        return idf, doc_vecs

    def _sparse_similarity(self, query: str) -> List[float]:
        q_toks = self._tokenize_terms(query)
        tf = Counter(q_toks)
        q_vec = {
            term: (count / max(len(q_toks), 1)) * self.idf_weights.get(term, 1.0)
            for term, count in tf.items()
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {k: v / q_norm for k, v in q_vec.items()}

        scores = []
        for d_vec in self.sparse_doc_vecs:
            dot = sum(q_val * d_vec.get(term, 0.0) for term, q_val in q_vec.items())
            scores.append(dot)
        return scores

    def _neural_embed(self, texts: List[str]):
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            outputs = self.encoder(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            summed = torch.sum(outputs.last_hidden_state * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            mean_pooled = summed / counts
        return F.normalize(mean_pooled, p=2, dim=1)

    def retrieve(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        """Retrieve top_k most relevant knowledge entries using hybrid cosine similarity."""
        if not query.strip() or top_k <= 0:
            return []
        sparse_scores = self._sparse_similarity(query)

        if self.backend == "codebert_dense_768d" and self.doc_embeddings is not None:
            q_emb = self._neural_embed([query])
            neural_scores = torch.matmul(q_emb, self.doc_embeddings.T).squeeze(0).cpu().tolist()
            combined_scores = [
                0.55 * n_score + 0.45 * s_score
                for n_score, s_score in zip(neural_scores, sparse_scores)
            ]
        else:
            combined_scores = sparse_scores

        ranked_indices = sorted(
            range(len(self.documents)),
            key=lambda idx: combined_scores[idx],
            reverse=True,
        )[: max(1, min(top_k, len(self.documents)))]

        results = []
        for rank, idx in enumerate(ranked_indices, start=1):
            entry = dict(self.documents[idx])
            entry["rank"] = rank
            entry["similarity_score"] = round(float(combined_scores[idx]), 4)
            entry["embedding_backend"] = self.backend
            entry["fallback_reason"] = self.fallback_reason
            results.append(entry)
        return results


_DEFAULT_RETRIEVER = None


def retrieve_context(query: str, top_k: int = 2) -> List[Dict[str, Any]]:
    """Convenience function to retrieve top-k rules from the cached knowledge base."""
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = CodeRAGRetriever()
    return _DEFAULT_RETRIEVER.retrieve(query=query, top_k=top_k)


def main():
    parser = argparse.ArgumentParser(description="Milestone 2: Query the Local Security RAG Knowledge Base.")
    parser.add_argument(
        "--query",
        type=str,
        default="Build a user authentication SQL query handler in C without strcpy buffer overflow",
        help="Search query or objective",
    )
    parser.add_argument("--top-k", type=int, default=2, help="Number of rules to retrieve")
    args = parser.parse_args()

    results = retrieve_context(args.query, top_k=args.top_k)
    print(json.dumps({"query": args.query, "retrieved_rules": results}, indent=2))


if __name__ == "__main__":
    main()
