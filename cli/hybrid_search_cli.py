import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from lib.hybrid_search import HybridSearch, normalize_scores, hybrid_score, cross_encoder_rerank
from lib.semantic_search import load_movies
import test_gemini

def main():
    parser = argparse.ArgumentParser(description="Hybrid Search cli")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize the bm 25 score")
    normalize_parser.add_argument("values", type=float, nargs="+", help="The bm 25 scores to normalize")

    weighted_search_parser = subparsers.add_parser("weighted-search", help="Perform a weighted search")
    weighted_search_parser.add_argument("query", type=str, help="The search query")
    weighted_search_parser.add_argument("--alpha", type=float, default=0.5, help="To balance the importance of bm25 and semantic scores (default: 0.5)")
    weighted_search_parser.add_argument("--limit", type=int, default=5, help="The number of search results to return (default: 5)")

    rrf_search_parser = subparsers.add_parser("rrf-search", help='Performing a Reciprocal Rank Fusion search')
    rrf_search_parser.add_argument("query", type=str, help="The search query")
    rrf_search_parser.add_argument("-k", type=int, default=60, help='constant to control the results')
    rrf_search_parser.add_argument("--limit", type=int, default=5, help='Number of results to return')
    rrf_search_parser.add_argument('--evaluate', action='store_true', help='Evaluate the search results against a golden dataset')
    rrf_search_parser.add_argument(
        "--enhance", 
        type=str,
        choices=['spell', 'rewrite', 'expand'],
        help='Query Enhancement method',
    )
    rrf_search_parser.add_argument(
        "--rerank-method",
        type=str,
        choices=['individual', 'batch', 'cross-encoder'],
        help='Reranking method to apply after fusion',

    )

    args = parser.parse_args()

    match args.command:
        case "rrf-search":
            if args.enhance == 'expand':
                METHOD = 'Query Expansion'
                QUERY = args.query
                ENHANCED_QUERY = test_gemini.expand_query(args.query)
                print(f"Enhanced query ({METHOD}): '{QUERY}' -> '{ENHANCED_QUERY}'\n")

            if args.enhance == 'rewrite':
                METHOD = "Query Rewriting"
                QUERY = args.query
                ENHANCED_QUERY = test_gemini.rewrite_query(args.query)
                print(f"Enhanced query ({METHOD}): '{QUERY}' -> '{ENHANCED_QUERY}'\n")

            if args.enhance == 'spell':
                METHOD = "Spelling Correction"
                QUERY = args.query
                ENHANCED_QUERY = test_gemini.correct_spelling(args.query)
                print(f"Enhanced query ({METHOD}): '{QUERY}' -> '{ENHANCED_QUERY}'\n")

            documents = load_movies()
            hs = HybridSearch(documents)
            fetch_limit = args.limit

            if args.rerank_method in ['individual', 'batch', 'cross-encoder']:
                fetch_limit = args.limit * 2
            results = hs.rrf_search(args.query, args.k, fetch_limit)
            if args.evaluate:
                test_gemini.evaluate_results(args.query, results)


            if args.rerank_method == "individual":
                results = test_gemini.rerank_individual(args.query, results)
                results = results[:args.limit]
                print(f"\nReciprocal Rank Fusion Results for '{args.query}' (k=60):\n")
                for i, result in enumerate(results, start=1):
                    print(f"{i}. {result['title']}")
                    print(f"   Re-rank Score: {result['llm_score']:.1f}")
                    print(f"   RRF Score: {result['score']:.3f}")
                    print(f"   BM25 Rank: {result['bm25_rank']}, Semantic Rank: {result['semantic_rank']}")
                    print(f"   {result['doc']}...")
                    print()

            elif args.rerank_method == "batch":
                results = test_gemini.rerank_batch(args.query, results, args.limit)
                print(f"\nBatch Re-rank Results for '{args.query}' (k=70):\n")
                for i, result in enumerate(results, start=1):
                    print(f"{i}. {result['title']}")
                    print(f"  Re-rank Score: {result['llm_rank']:.1f}")
                    print(f"  RRF Score: {result['score']:.3f}")
                    print(f" BM25 Rank: {result['bm25_rank']}, Semantic Rank: {result['semantic_rank']}")
                    print(f"  {result['doc']}...")

            elif args.rerank_method == "cross-encoder":
                results = cross_encoder_rerank(args.query, results)
                results = results[:args.limit]
                print(results)
                print(f"\nCross-Encoder Re-rank Results for '{args.query}' (k=60):\n")
                for i, result in enumerate(results, start=1):
                    print(f"{i}. {result['title']}")
                    print(f" Re-rank Score: {result['cross_encoder_score']:.3f}")
                    print(f" RRF Score: {result['score']:.3f}")
                    print(f" BM25 Rank: {result['bm25_rank']}, Semantic Rank: {result['semantic_rank']}")
                    print(f" {result['doc']}...")
        
            else:
                results = results[:args.limit]
                print(f"\nReciprocal Rank Fusion Results for '{args.query}' (k=70):\n")
                for i, result in enumerate(results, start=1):
                    print(f"{i}. {result['title']}")
                    print(f"   RRF Score: {result['score']:.3f}")
                    print(f"   BM25 Rank: {result['bm25_rank']}, Semantic Rank: {result['semantic_rank']}")
                    print(f"   {result['doc']}...")
                    print()

        case "weighted-search":
            documents = load_movies()
            hs = HybridSearch(documents)
            results = hs.weighted_search(args.query, args.alpha, args.limit)
            for i, result in enumerate(results, start=1):
                print(f"\n{i}. {result['title']} (score: {result['score']:.4f})")
                print(f" BM25: {result['bm25_score']} | Semantic: {result['semantic_score']}")
                print(f" {result['doc']} ")
            
        case _:
            parser.print_help()
if __name__ == "__main__":
    main()