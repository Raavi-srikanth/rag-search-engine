from PIL import Image
from sentence_transformers import SentenceTransformer
import json
import os
import numpy as np


def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


class MultimodalSearch:
    def __init__(self, documents, model_name="clip-ViT-B-32"):
        self.model = SentenceTransformer(model_name)
        self.documents = documents
        self.texts = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.text_embeddings = self._load_or_create_text_embeddings()

    def _load_or_create_text_embeddings(self):
        cache_path = "cache/clip_text_embeddings.npy"
        if os.path.exists(cache_path):
            embeddings = np.load(cache_path)
            if len(embeddings) == len(self.texts):
                return embeddings

        embeddings = self.model.encode(self.texts, show_progress_bar=True)
        os.makedirs("cache", exist_ok=True)
        np.save(cache_path, embeddings)
        return embeddings

    def embed_image(self, image_path):
        img = Image.open(image_path)
        embedding = self.model.encode([img])
        return embedding[0]

    def search_with_image(self, image_path):
        image_embedding = self.embed_image(image_path)

        scores = []
        for i, text_embedding in enumerate(self.text_embeddings):
            score = cosine_similarity(image_embedding, text_embedding)
            doc = self.documents[i]
            scores.append({
                "id": doc["id"],
                "title": doc["title"],
                "description": doc["description"],
                "score": score
            })

        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:5]


def verify_image_embedding(image_path):
    ms = MultimodalSearch(documents=[])
    embedding = ms.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")


def image_search_command(image_path):
    with open("data/movies.json") as f:
        data = json.load(f)
    documents = data["movies"]

    ms = MultimodalSearch(documents)
    results = ms.search_with_image(image_path)
    return results