import argparse
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
 
import json
from dotenv import load_dotenv
from lib.hybrid_search import HybridSearch, cross_encoder_rerank
from lib.semantic_search import load_movies


load_dotenv()

def main():
    parser = argparse.ArgumentParser(description='Search Evaluation CLI')
    parser.add_argument(
        '--limit',
        type=int,
        default=5,
        help='Number of results to evaluate (default: 5)'
    )

    args = parser.parse_args()
    limit = args.limit

    documents = load_movies()
    hs =  HybridSearch(documents)

    print(f" K={limit}\n")

    with open('data/golden_dataset.json') as f:
        golden_dataset = json.load(f)

    for test_case in golden_dataset['test_cases']:
        query = test_case["query"]
        relevant_titles = set(test_case["relevant_docs"])
        results = hs.rrf_search(query, k=60, limit=50)
        results.sort(key=lambda x: x['score'], reverse=True)

        results = results[:args.limit]

        retrived_titles = [r['title'] for r in results]

        retrived_relevant = sum(1 for title in retrived_titles if title in relevant_titles)
        precision = retrived_relevant / args.limit if args.limit > 0 else 0.0

        recall = retrived_relevant / len(relevant_titles) if relevant_titles else 0.0

        F1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        print(f"Query: {query}")
        print(f"precision@{limit}: {precision:.4f}")
        print(f"Recall@{limit}: {recall:.4f}")
        print(f"F1@{limit}: {F1:.4f}")
        print(f"Retrived: {retrived_titles}")
        print(f"Relevant: {relevant_titles}")
        print()






if __name__ == "__main__":
    main()