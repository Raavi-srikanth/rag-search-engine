import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import re
import json
import argparse
from lib.semantic_search import verify_model, embed_text, verify_embeddings, embed_query_text, SemanticSearch, ChunkedSemanticSearch, load_movies, semantic_chunk


def main():
    parser = argparse.ArgumentParser(description='Semantic Search CLI')

    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    subparsers.add_parser("verify", help="verify the model is loaded correctly")
    subparsers.add_parser("verify_embeddings", help="verify the embeddings are generated correctly")

    embed_parser = subparsers.add_parser("embed", help="generate embedding for input text")
    embed_parser.add_argument("text", type=str, help="Input text to generate embedding for")

    embed_query_parser = subparsers.add_parser("embed_query", help="generate embedding for query text")
    embed_query_parser.add_argument('query', type=str, help="Query text to generate embedding for")

    search_parser = subparsers.add_parser("search", help="search movies semantically")
    search_parser.add_argument('query', type=str, help='search query')
    search_parser.add_argument('--limit', type=int, default=5, help='number of search results to return')

    chunk_parser = subparsers.add_parser("chunk", help="chunk input text")
    chunk_parser.add_argument("text", type=str, help="Input text to chunk")
    chunk_parser.add_argument("--chunk_size", type=int, default=200, help="Size of each chunk")
    chunk_parser.add_argument("--overlap", type=int, default=0, help="Overlap between chunks")

    semantic_chunk_parser = subparsers.add_parser("semantic_chunk", help='chunk input text semantically')
    semantic_chunk_parser.add_argument("text", type=str, help='input text to chunk semantically')
    semantic_chunk_parser.add_argument("--max-chunk-size", type=int, default=4, help="Size of each chunk")
    semantic_chunk_parser.add_argument("--overlap", type=int, default=0, help="Overlap between chunks")

    subparsers.add_parser("embed_chunks", help='build chunk embeddings for documents')

    search_chunked_parser = subparsers.add_parser("search_chunked", help="search movies semantically using chunked embeddings")
    search_chunked_parser.add_argument("query", type=str, help='Search query')
    search_chunked_parser.add_argument("--limit", type=int, default=5, help="number of results")





    args = parser.parse_args()

    match args.command:
        case "search_chunked":
            css = ChunkedSemanticSearch()
            documents = load_movies()
            css.load_or_create_chunk_embeddings(documents)
            results = css.search_chunks(args.query, args.limit)
            for i, result in enumerate(results, start=1):
                print(f"\n{i}. {result['title']} (Score: {result['score']:.4f})")
                print(f"  {result['document']}...")
            
        case "embed_chunks":
            with open("data/movies.json", "r") as f:
                data = json.load(f)
            css = ChunkedSemanticSearch()
            embeddings = css.load_or_create_chunk_embeddings(data['movies'])
            print(f"Generated {len(embeddings)} chunked embeddings")
        case "semantic_chunk":
            chunks = semantic_chunk(args.text, max_chunk_size=args.max_chunk_size, overlap=args.overlap)
            for i, chunk in enumerate(chunks, start=1):
                print(f"Chunk {i} ({len(chunk)} characters):")
                print(chunk)
                print()

        case "chunk":
            text = args.text.split()
            chunk_size = args.chunk_size
            size = chunk_size - args.overlap
            chunks = []
            for i in range(0, len(text), size):
                chunk = "".join(text[i:i+chunk_size])
                if chunk:
                    chunks.append(chunk)

            for i, chunk in enumerate(chunks, start=1):
                print(f"Chunk {i}: {' '.join(chunk)}")
        case "search":
            ss = SemanticSearch()
            with open("data/movies.json", "r") as f:
                data = json.load(f)
            ss.load_or_create_embeddings(data['movies'])
            results = ss.search(args.query, args.limit)
            for i, result in enumerate(results, start=1):
                print(f"{i}. {result['title']} (Score: {result['score']:.4f})")
                print(f" Description: {result['description'][:200]}...")
                print()
        case "verify":
            verify_model()
        case "embed":
            embed_text(args.text)
        case "embed_query":
            embed_query_text(args.query)
        case "verify_embeddings":
            verify_embeddings()
        case  _:
            parser.print_help()


if __name__ == "__main__":
    main()