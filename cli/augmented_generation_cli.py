import argparse
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.hybrid_search import HybridSearch
from lib.semantic_search import load_movies
import test_gemini

def main():
    parser = argparse.ArgumentParser(description='Retrieval Augmented Generation CLI')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    rag_parser = subparsers.add_parser('rag', help='Perform Retrieval Augmented Generation')
    rag_parser.add_argument('query', type=str, help='The search query')

    question_parser = subparsers.add_parser('question', help='ask a question and get an answer based on the retrieved documents')
    question_parser.add_argument('question', type=str, help='The question to ask')
    question_parser.add_argument('--limit', default=5, type=int, help='Limit the number of retrieved documents')

    args = parser.parse_args()

    match args.command:
        case 'question':
            documents = load_movies()
            hs = HybridSearch(documents)
            results = hs.rrf_search(args.question, k=60, limit=args.limit)
            print(f"Search Results:")
            for result in results:
                print(f"- {result['title']}")
            augmented_answer = test_gemini.answer_the_user_question(args.question, results)
            print(f"Answer:\n{augmented_answer}")
        case 'rag':
            query = args.query
            documents = load_movies()
            hs = HybridSearch(documents)
            results = hs.rrf_search(query, k=60, limit=5)
            augmented_results = test_gemini.augment_results(query, results)
            print(f" Search Results:")
            for result in results:
                print(f"- {result['title']}")
            print(f"\nRAG Response:")
            print(augmented_results)


        case _:
            parser.print_help()

if __name__ == "__main__":
    main()