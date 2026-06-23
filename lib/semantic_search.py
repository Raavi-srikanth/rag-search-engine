from sentence_transformers import SentenceTransformer
import numpy as np
import json
import os
import re
from lib.search_utils import format_search_result, SCORE_PRECISION

class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.documents = None
        self.document_map = {}
    def generate_embedding(self, text):
        if not text or text.isspace():
            raise ValueError("Input text cannot be empty or whitespace.")
        embedding = self.model.encode([text])
        return embedding[0]
    
    def build_embeddings(self, documents):
        self.documents = documents
        for doc in documents:
            self.document_map[doc['id']] = doc
        movie_strings = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.embeddings = self.model.encode(movie_strings, show_progress_bar=True)

        os.makedirs("cache", exist_ok=True)
        np.save("cache/movie_embeddings.npy", self.embeddings)

        return self.embeddings
    
    def load_or_create_embeddings(self, documents):
        self.documents = documents
        for doc in documents:
            self.document_map[doc['id']] = doc
        if os.path.exists("cache/movie_embeddings.npy"):
            self.embeddings = np.load("cache/movie_embeddings.npy")
            if len(self.embeddings) == len(documents):
                return self.embeddings
        return self.build_embeddings(documents)

    def search(self, query, limit):
        if self.embeddings is None:
            raise ValueError("Embeddings not found. Please build or load embeddings first.")
        query_embedding = self.generate_embedding(query)
        similarities = []
        for i, doc_embedding in enumerate(self.embeddings):
            score = cosine_similarity(query_embedding, doc_embedding)
            similarities.append((score, self.documents[i]))
        similarities.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, doc in similarities[:limit]:
            results.append({
                "score": score,
                "title": doc['title'],
                "description": doc['description']
            })
        return results
        
class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

    def search_chunks(self, query, limit: int = 10):
        query_embedding = self.generate_embedding(query)
        chunk_scores = []
        for i, chunk_embedding in enumerate(self.chunk_embeddings):
            score = cosine_similarity(query_embedding, chunk_embedding)
            metadata = self.chunk_metadata[i]
            chunk_scores.append({
                "chunk_idx" : metadata["chunk_idx"],
                "movie_idx" : metadata['movie_idx'],
                "score" : score
            })
        movie_scores = {}
        for chunk_score in chunk_scores:
            movie_idx = chunk_score['movie_idx']
            if movie_idx not in movie_scores or  chunk_score['score'] > movie_scores[movie_idx]['score']:
                movie_scores[movie_idx] = chunk_score
        sorted_scores = sorted(movie_scores.values(), key=lambda x: x['score'], reverse=True)
        top_scores = sorted_scores[:limit]

        results = []
        for item in top_scores:
            doc = self.documents[item['movie_idx']]
            result = format_search_result(
                doc_id=doc['id'],
                title=doc['title'],
                document=doc['description'][:100],
                score=item['score'],
                metadata={"chunk_idx" : item['chunk_idx']}
            )
            results.append(result)
        return results


    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        for doc in documents:
            self.document_map[doc['id']] = doc

        all_chunks = []
        chunk_metadata = []
        for movie_idx, doc in enumerate(documents):
            description = doc.get('description', '')
            if not description:
                continue
            chunks = semantic_chunk(description, max_chunk_size=4, overlap=1)
            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                chunk_metadata.append({
                    "movie_idx" : movie_idx,
                    "chunk_idx" : chunk_idx,
                    "total_chunks" : len(chunks)})
        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunk_metadata = chunk_metadata
        os.makedirs("cache", exist_ok=True)
        np.save("cache/chunk_embeddings.npy", self.chunk_embeddings)

        with open("cache/chunk_metadata.json", "w") as f:
            json.dump({"chunks" : chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2)
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        for doc in documents:
            self.document_map[doc['id']] = doc

        if os.path.exists("cache/chunk_embeddings.npy") and os.path.exists("cache/chunk_metadata.json"):
            self.chunk_embeddings = np.load("cache/chunk_embeddings.npy")
            with open("cache/chunk_metadata.json", "r") as f:
                data = json.load(f)
                self.chunk_metadata = data['chunks']
            return self.chunk_embeddings
        return self.build_chunk_embeddings(documents)
def semantic_chunk(text, max_chunk_size=4, overlap=0):
    text = text.strip()
    
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)

    if len(sentences) == 1 and not text.endswith(('.', '!', '?')):
        sentences = [text]

    sentences = [s.strip() for s in sentences]
    sentences = [s for s in sentences if s]
    chunks = []
    size = max_chunk_size - overlap
    if size <= 0:
        raise ValueError("max_chunk_size must be greater than overlap")
    for i in range(0, len(sentences), size):
        chunk = " ".join(sentences[i:i+max_chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks
def embed_text(text):
    ss =SemanticSearch()
    embedding = ss.generate_embedding(text)
    print(f"emdedding text: {text}")
    print(f'first 3 dimensions of embedding: {embedding[:3]}')
    print(f'dimensions: {embedding.shape[0]}')

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)
def load_movies():
    with open("data/movies.json", "r") as f:
        data = json.load(f)
    return data['movies']

def verify_embeddings():
    ss = SemanticSearch()
    with open("data/movies.json", "r") as f:
        data = json.load(f)
    documents = data['movies']
    embeddings = ss.load_or_create_embeddings(documents)
    print(f"No of Documetns: {len(documents)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")

def embed_query_text(query):
    ss = SemanticSearch()
    embeddings = ss.generate_embedding(query)
    print(f'embedding query: {query}')
    print(f'first 3 dimensions of query embedding: {embeddings[:3]}')
    print(f'shape: {embeddings.shape[0]}')

def verify_model():
    ss = SemanticSearch()
    print(f"Model loaded: {ss.model}")
    print(f"Max sequence length: {ss.model.max_seq_length}")
