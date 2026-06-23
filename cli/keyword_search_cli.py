#!/usr/bin/env python3

import sys
import os
sys.path.append("..")
import string
import argparse
import json
from nltk.stem import PorterStemmer
from lib.tokenizer import tokenize
from lib.inverted_index import InvertedIndex
from lib.constants import BM25_K1, BM25_B



with open("data/movies.json", "r") as f:
    movies = json.load(f)





def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    subparsers.add_parser("build", help="Build the inverted index")

    tf_parser = subparsers.add_parser("tf", help="Get term frequency ")
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term to look up")

    idx_parser = subparsers.add_parser("idf", help="calculate IDF for a term")
    idx_parser.add_argument("term", type=str, help="Term to calculate IDF for")

    tf_idf_parser = subparsers.add_parser("tfidf", help="Get TF-IDF for a term in a document")
    tf_idf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_idf_parser.add_argument("term", type=str, help="Term to look up")

    bm25_idf_parser = subparsers.add_parser("bm25idf", help='calculate BM25 IDF for a term')
    bm25_idf_parser.add_argument("term", type=str, help="Term to calculate BM25 IDF for")

    bm25_tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF for a term in a document")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF for")
    bm25_tf_parser.add_argument("k1", type=float, nargs='?', default=BM25_K1, help="Tunable bm25 k1 parameter (default: 1.5)")
    bm25_tf_parser.add_argument("b", type=float, nargs='?', default=BM25_B, help="Tunable bm25 b parameter (default: 0.75)")

    bm25search_parser = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring")
    bm25search_parser.add_argument("query", type=str, help="Search query")
    args = parser.parse_args()

    match args.command:
        case "build":
            index = InvertedIndex()
            index.build(movies["movies"])
            index.save()
        case "search":
            # print the search query here
            print("Searching for:", args.query)
            try:
                search_index = InvertedIndex()
                search_index.load()
            except Exception as e:
                print("Failed to load index. Please run 'build' command first.")
                return
            query_tokens = tokenize(args.query)
            result = []
            for query_token in query_tokens:
                if len(result) >= 5:
                    break
                doc_ids = search_index.get_documents(query_token)
                for doc_id in doc_ids:
                    if len(result) >= 5:
                        break
                    movie = search_index.doc_map.get(doc_id)
                    if movie not in result:
                        result.append(movie)
            result = sorted(result, key=lambda x: x['id'])
            for i, movie in enumerate(result[:5], start=1):
                print(f"{i}. {movie['title']} ({movie['id']})")
        case "tf":
            search_index = InvertedIndex()
            try:
                search_index.load()
            except Exception as e:
                print("Failed to load index. Please run 'build' command first.")
                return
            tf = search_index.get_tf(args.doc_id, args.term)
            print(tf)
        case "idf":
            search_index = InvertedIndex()
            try:
                search_index.load()
            except Exception as e:
                print("Failed to load index. Please run 'build' command first.")
                return
            idf =  search_index.get_idf(args.term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        case "tfidf":
            search_index = InvertedIndex()

            try:
                search_index.load()
            except Exception as e:
                print("Failed to load index. Please run 'build' command first.")
                return
            tf_idf = search_index.get_tf_idf(args.doc_id, args.term)
            print(f"TF-IDF of term '{args.term}' in document '{args.doc_id}' : {tf_idf:.2f}")
        case "bm25idf":
            search_index = InvertedIndex()
            try:
                search_index.load()
            except Exception as e:
                print("Failed to load index. Please run 'build' command first.")
                return
            bm25_idf = search_index.get_bm25_idf(args.term)
            print(f"BM25 IDF score of '{args.term}' : '{bm25_idf:.2f}'")
        case "bm25tf":
            search_index = InvertedIndex()
            try:
                search_index.load()
            except Exception as e:
                print("Failed to load index. Please run 'build' command first.")
                return
            bm25_tf = search_index.get_bm25_tf(args.doc_id, args.term, args.k1, args.b)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}' : '{bm25_tf:.2f}'")
        case "bm25search":
            search_index = InvertedIndex()
            try:
                search_index.load()
            except Exception as e:
                print("Failed to load index. Please run 'build' command first.")
                return
            results = search_index.bm25_search(args.query)
            for i, (movie, score) in enumerate(results, start=1):
                print(f"{i}. {movie['title']} -  Score: {score:.2f}")
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()