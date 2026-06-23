# RAG Search Engine

A full-stack **Retrieval-Augmented Generation (RAG)** search engine built from scratch on a dataset of 5,000 movies. Implements keyword search, semantic search, hybrid search, multimodal image search, and LLM-powered answer generation.

Built as part of the [Boot.dev RAG course](https://www.boot.dev).

---

## Demo

```bash
# Search using keywords
uv run cli/keyword_search_cli.py search "brave scottish warrior"

# Search by meaning
uv run cli/semantic_search_cli.py search "magic spell transformation"

# Hybrid search with LLM reranking
uv run cli/hybrid_search_cli.py rrf-search "family movie about bears" --limit 5 --rerank-method batch

# Search using an image
uv run cli/multimodel_search_cli.py image_search data/paddington.jpeg

# Ask a question and get an AI-generated answer
uv run cli/hybrid_search_cli.py rag "what are some good dinosaur movies?"
```

---

## Features

| Feature | Description |
|---------|-------------|
| **BM25 Keyword Search** | Inverted index with TF-IDF and BM25 scoring |
| **Semantic Search** | Dense embeddings using `all-MiniLM-L6-v2` |
| **Chunked Search** | Long descriptions split into overlapping sentence chunks |
| **Hybrid Search (RRF)** | Reciprocal Rank Fusion combining BM25 + semantic |
| **LLM Reranking** | Individual, batch, and cross-encoder reranking |
| **Multimodal Search** | CLIP-based image-to-text search |
| **RAG Generation** | Gemini-powered answers grounded in retrieved documents |
| **Query Rewriting** | Spelling correction, expansion, and multimodal rewriting |
| **Evaluation** | Precision@K metrics against a golden dataset |

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.14 |
| Package Manager | `uv` |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`, `clip-ViT-B-32`) |
| LLM | Google Gemini API (`gemma-4-31b-it`, `gemini-2.0-flash`) |
| Reranking | `cross-encoder/ms-marco-TinyBERT-L2-v2` |
| Image Processing | Pillow (PIL) |
| Vector Math | NumPy |

---

## Project Structure

```
rag-search-engine/
├── cli/
│   ├── keyword_search_cli.py         # BM25 keyword search commands
│   ├── semantic_search_cli.py        # Semantic + chunked search commands
│   ├── hybrid_search_cli.py          # RRF hybrid search + reranking + RAG
│   ├── multimodel_search_cli.py      # Image-based search commands
│   ├── augmented_generation_cli.py   # RAG generation with citations
│   ├── describe_image_cli.py         # Multimodal query rewriting
│   └── evaluation_cli.py             # Precision@K evaluation
├── lib/
│   ├── inverted_index.py             # BM25 inverted index
│   ├── tokenizer.py                  # Text tokenization + stopwords
│   ├── semantic_search.py            # SemanticSearch + ChunkedSemanticSearch
│   ├── hybrid_search.py              # HybridSearch + RRF + reranking
│   ├── multimodel_search.py          # CLIP multimodal search
│   ├── search_utils.py               # Shared formatting utilities
│   └── constants.py                  # BM25 constants (K1=1.5, B=0.75)
├── data/
│   ├── stopwords.txt                 # Stop words for tokenization
│   ├── paddington.jpeg               # Sample test image
│   ├── dinosaur.jpeg                 # Sample test image
│   └── horror.jpeg                   # Sample test image
├── test_gemini.py                    # Gemini client + query rewriting functions
├── README.md
├── pyproject.toml
└── uv.lock
```

> **Note:** `data/movies.json`, `data/golden_dataset.json`, and `cache/` are excluded from the repo (large files). See Setup below.

---

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/rag-search-engine.git
cd rag-search-engine
```

### 2. Install dependencies
```bash
uv sync
```

### 3. Set up environment variables
```bash
echo "GEMINI_API_KEY=your_gemini_api_key_here" > .env
```

Get your API key from [Google AI Studio](https://aistudio.google.com).

### 4. Download the dataset
```bash
curl -o data/movies.json https://storage.googleapis.com/qvault-webapp-dynamic-assets/course_assets/course-rag-movies.json
```

### 5. Build the indexes (one-time setup)
```bash
# Build keyword inverted index (~30 seconds)
uv run cli/keyword_search_cli.py build

# Build semantic chunk embeddings (~7 minutes on first run, cached after)
uv run cli/semantic_search_cli.py embed_chunks

# Build CLIP text embeddings (~6 minutes on first run, cached after)
uv run cli/multimodel_search_cli.py image_search data/paddington.jpeg
```

All embeddings are saved to `cache/` after the first run — subsequent searches are instant.

---

## Usage

### Keyword Search (BM25)
```bash
uv run cli/keyword_search_cli.py search "brave scottish warrior"
uv run cli/keyword_search_cli.py tf 4651 merida
uv run cli/keyword_search_cli.py idf grizzly
```

### Semantic Search
```bash
uv run cli/semantic_search_cli.py search "magic spell transformation"
uv run cli/semantic_search_cli.py search_chunked "space adventure" --limit 5
```

### Hybrid Search (RRF)
```bash
# Basic RRF
uv run cli/hybrid_search_cli.py rrf-search "family movie about bears" --limit 5

# With LLM batch reranking
uv run cli/hybrid_search_cli.py rrf-search "space adventure" --rerank-method batch

# With cross-encoder reranking (fast, local, no API needed)
uv run cli/hybrid_search_cli.py rrf-search "space adventure" --rerank-method cross_encoder

# With individual LLM scoring
uv run cli/hybrid_search_cli.py rrf-search "space adventure" --rerank-method individual

# With LLM evaluation of results
uv run cli/hybrid_search_cli.py rrf-search "bears in the woods" --evaluate
```

### RAG Generation
```bash
# Natural language answer based on search results
uv run cli/hybrid_search_cli.py rag "what are some good dinosaur movies?"

# Answer with citations
uv run cli/augmented_generation_cli.py citations "space horror movies"
```

### Multimodal Image Search
```bash
# Search using an image
uv run cli/multimodel_search_cli.py image_search data/paddington.jpeg
uv run cli/multimodel_search_cli.py image_search data/dinosaur.jpeg

# Rewrite a text query using an image
uv run cli/describe_image_cli.py --image data/paddington.jpeg --query "bear movie"
```

### Evaluation (Precision@K)
```bash
uv run cli/evaluation_cli.py --limit 5
uv run cli/evaluation_cli.py --limit 10
```

---

## How It Works

### 1. Keyword Search (BM25)

Builds an **inverted index** mapping every token to the documents containing it:

```
index = {
    "brave":    {1, 3, 45, ...},
    "merida":   {1, 4651},
    "scottish": {1},
}
```

Scores documents using the **BM25 formula**:
```
BM25 = BM25_TF × IDF
     = (tf × (k1+1)) / (tf + k1)  ×  log((N+1) / (df+1))
```

### 2. Semantic Search

Encodes movie descriptions into **384-dimensional vectors** using `all-MiniLM-L6-v2`. Long descriptions are **chunked** into 4-sentence windows with 1-sentence overlap to avoid truncation:

```
"A scottish princess. She fights for freedom. Her mother transforms. She must break the spell."
    ↓ chunk(max=4, overlap=1)
chunk 1: "A scottish princess. She fights. Her mother transforms. She must break the spell."
chunk 2: "She must break the spell. ..."  ← overlaps by 1 sentence
```

### 3. Hybrid Search (RRF)

Combines BM25 and semantic results using **Reciprocal Rank Fusion**:

```
RRF_score(doc) = 1/(rank_bm25 + 60) + 1/(rank_semantic + 60)
```

Documents appearing highly in **both** result sets get boosted.

### 4. LLM Reranking

| Method | Speed | How |
|--------|-------|-----|
| `individual` | Slow | One LLM call per document, scores 0-10 |
| `batch` | Fast | One LLM call for all documents, returns ranked JSON |
| `cross_encoder` | Instant | Local model, no API needed |

### 5. Multimodal Search (CLIP)

Uses OpenAI's **CLIP** model which embeds both images and text in the **same 512-dimensional vector space**:

```
Image of a bear → [0.12, -0.45, 0.33, ...]
"Paddington: Deep in the rainforests of Peru..." → [0.11, -0.43, 0.31, ...]
cosine_similarity = 0.722  ← very similar!
```

### 6. RAG Generation

```
Query → RRF Search → Top 5 docs → Gemini prompt → Natural language answer
```

---

## Evaluation Results (Precision@5)

| Query | Precision@5 |
|-------|-------------|
| superhero saves the world | 0.80 |
| wizards and magic | 0.60 |
| car racing | 0.60 |
| talking teddy bear comedy | 0.40 |
| romantic comedy wedding | 0.40 |
| zombie apocalypse | 0.20 |
| cute british bear marmalade | 0.20 |

**Average Precision@5: ~0.45**

---

## Key Concepts

- Inverted index construction and BM25 scoring
- Dense vector embeddings and cosine similarity
- Sentence chunking with overlap for long documents
- Reciprocal Rank Fusion (RRF) for hybrid retrieval
- Cross-encoder vs bi-encoder reranking tradeoffs
- CLIP multimodal embeddings (image + text in same space)
- RAG pipeline design and prompt engineering
- Precision@K evaluation methodology

---

## Environment Variables

```bash
GEMINI_API_KEY=your_gemini_api_key_here
```

---

## License

MIT
