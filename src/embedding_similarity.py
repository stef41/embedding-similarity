"""Compute and compare text embeddings with cosine similarity."""

import math
import re
from collections import Counter

__version__ = "0.1.0"


def cosine_similarity(vec_a, vec_b):
    """Compute cosine similarity between two vectors (lists of floats)."""
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have same length")
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def euclidean_distance(vec_a, vec_b):
    """Compute Euclidean distance between two vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have same length")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec_a, vec_b)))


def _tokenize(text):
    """Simple whitespace + punctuation tokenizer."""
    return re.findall(r'\b\w+\b', text.lower())


def bag_of_words(text, vocab=None):
    """Convert text to a bag-of-words vector."""
    tokens = _tokenize(text)
    counts = Counter(tokens)
    if vocab is None:
        vocab = sorted(counts.keys())
    return [counts.get(w, 0) for w in vocab], vocab


def text_similarity(text_a, text_b):
    """Compute cosine similarity between two texts using bag-of-words."""
    tokens_a = Counter(_tokenize(text_a))
    tokens_b = Counter(_tokenize(text_b))
    all_words = sorted(set(tokens_a.keys()) | set(tokens_b.keys()))
    vec_a = [tokens_a.get(w, 0) for w in all_words]
    vec_b = [tokens_b.get(w, 0) for w in all_words]
    return cosine_similarity(vec_a, vec_b)


class EmbeddingStore:
    """Simple in-memory vector store for embeddings."""

    def __init__(self):
        self._items = []

    def add(self, key, vector):
        self._items.append({"key": key, "vector": vector})

    def search(self, query_vector, top_k=5):
        scored = []
        for item in self._items:
            try:
                sim = cosine_similarity(query_vector, item["vector"])
                scored.append({"key": item["key"], "similarity": sim})
            except ValueError:
                continue
        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:top_k]

    @property
    def size(self):
        return len(self._items)

    def clear(self):
        self._items.clear()


def pairwise_similarity(vectors):
    """Compute pairwise cosine similarity matrix for a list of vectors."""
    n = len(vectors)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            sim = cosine_similarity(vectors[i], vectors[j])
            matrix[i][j] = sim
            matrix[j][i] = sim
    return matrix
