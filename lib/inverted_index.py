import pickle
import sys
import os
from lib.tokenizer import tokenize
from collections import Counter
import math
from lib.constants import BM25_K1, BM25_B

class InvertedIndex:
    def __init__(self):
        self.index = {}
        self.doc_map = {}
        self.term_frequencies = {}
        self.doc_lengths = {}
        self.doc_lengths_path = os.path.join("cache", "doc_lengths.pkl")

    def __add_document(self, doc_id, text):
        tokens = tokenize(text)
        self.doc_lengths[doc_id] = len(tokens)
        self.term_frequencies[doc_id] = Counter(tokens)
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)

    def __get_avg_doc_length(self):
        if not self.doc_lengths:
            return 0.0
        total_length = sum(self.doc_lengths.values())
        return total_length / len(self.doc_lengths)
    def get_tf(self, doc_id, term):
        tokens = tokenize(term)
        if len(tokens) > 1:
            raise ValueError(f"Expected a single token, got {len(tokens)}: {tokens}")
        if len(tokens) == 0:
            return 0
        term = tokens[0]
        if term not in self.term_frequencies.get(doc_id, {}):
            return 0
        return self.term_frequencies[doc_id][term]
    def get_idf(self, term):
        tokens = tokenize(term)
        if len(tokens) != 1:
            raise ValueError(f"Expected a single token, got {len(tokens)}: {tokens}")
        token = tokens[0]
        total_docs = len(self.doc_map)
        matching_docs = len(self.index[token])
        return math.log((total_docs + 1) / (matching_docs + 1))
    def get_tf_idf(self, doc_id, term):
        tf = self.get_tf(doc_id, term)
        idf = self.get_idf(term)
        return tf * idf
    def get_bm25_idf(self, term: str) -> float:
        tokens = tokenize(term)
        if len(tokens) == 0:
            return 0.0
        if len(tokens) > 1:
            raise ValueError(f"Expected a single token but got {len(tokens)}: {tokens}")
        token = tokens[0]
        n = len(self.doc_map)
        doc_list = self.index.get(token, set())
        df = len(doc_list)
        if df == 0:
            return 0.0
        IDF = math.log((n - df + 0.5) / (df + 0.5) + 1)
        return IDF
    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B):
        length_norm = 1 - b + b * (self.doc_lengths[doc_id] / self.__get_avg_doc_length())
        tf = self.get_tf(doc_id, term)
        TF = (tf * (k1+1) / (tf + k1 * length_norm))
        return TF
    
    def bm25(self, doc_id, term):
        idf = self.get_bm25_idf(term)
        tf = self.get_bm25_tf(doc_id, term)
        bm25_score = idf * tf
        return bm25_score

    def bm25_search(self, query, limit=5):
        query_tokens = tokenize(query)
        scores = {}
        for token in query_tokens:
            doc_ids = self.get_documents(token)
            for doc_id in doc_ids:
                if doc_id not in scores:
                    scores[doc_id] = 0.0
                bm_25_tf = self.get_bm25_tf(doc_id, token)
                idf = self.get_bm25_idf(token)
                scores[doc_id] += bm_25_tf * idf
        sorted_docs = sorted(scores.items(), key=lambda x:x[1], reverse=True)
        results = []
        for doc_id, score in sorted_docs[:limit]:
            results.append((self.doc_map[doc_id], score))
        return results
                

    def get_documents(self, term):
        term = term.lower()
        return sorted(self.index.get(term, set()))

    def build(self, documents):
        for m in documents:
            doc_id = m["id"]
            self.doc_map[doc_id] = m
            self.__add_document(doc_id, f"{m['title']} {m['description']}")
    
    def save(self):
        os.makedirs("cache", exist_ok=True)
        with open("cache/index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open("cache/docmap.pkl", "wb") as f:
            pickle.dump(self.doc_map, f)
        with open("cache/term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open(self.doc_lengths_path, "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self):
        with open("cache/index.pkl", "rb") as f:
            self.index = pickle.load(f)
        with open("cache/docmap.pkl", "rb") as f:
            self.doc_map = pickle.load(f)
        with open("cache/term_frequencies.pkl", "rb") as f:
            self.term_frequencies = pickle.load(f)
        with open(self.doc_lengths_path, "rb") as f:
            self.doc_lengths = pickle.load(f)
        if not self.index or not self.doc_map:
            raise ValueError("Failed to load index or document map.")
    