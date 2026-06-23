import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
from lib.multimodel_search import verify_image_embedding, image_search_command


def main():
    parser = argparse.ArgumentParser(description='Multimodel Search CLI')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    verify_parser = subparsers.add_parser('verify-image-embedding', help='Verify image embedding')
    verify_parser.add_argument('image_path', type=str, help='Path to the image file')

    image_search_parser = subparsers.add_parser('image-search', help='Search movies using images')
    image_search_parser.add_argument('image_path', type=str, help='Path to the image file')

    args = parser.parse_args()

    match args.command:
        case 'image-search':
            results = image_search_command(args.image_path)
            print("Top 5 search results:")
            for i, result in enumerate(results, start=1):
                print(f" {i}, Title: {result['title']} (Similarity: {result['score']:.3f}):")
                print(f"Description: {result['description'][:100]}...")  # Print first 100 characters of description
                print()
        case 'verify-image-embedding':
            verify_image_embedding(args.image_path)
        case _:
            parser.print_help()
if __name__ == "__main__":
    main()
    