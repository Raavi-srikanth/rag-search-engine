import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import mimetypes
from google import genai
from google.genai import types

def main():
    parser = argparse.ArgumentParser(description="Multimodal Query Rewriting CLI")
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    parser.add_argument("--query", type=str, required=True, help="Text query to rewrite")

    args = parser.parse_args()

    # determine mime type
    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"
    mime = mime.replace("image/jpg", "image/jpeg")

    
    # read image bytes
    with open(args.image, "rb") as f:
        img = f.read()

    # set up gemini client
    from test_gemini import client

    system_prompt = """Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
- Synthesize visual and textual information
- Focus on movie-specific details (actors, scenes, style, etc.)
- Return only the rewritten query, without any additional commentary"""

    parts = [
        system_prompt,
        types.Part.from_bytes(data=img, mime_type=mime),
        args.query.strip(),
    ]

    response = client.models.generate_content(
        model='gemma-4-31b-it',
        contents=parts
    )

    print(f"Rewritten query: {response.text.strip()}")
    if response.usage_metadata is not None:
        print(f"Total tokens:    {response.usage_metadata.total_token_count}")

if __name__ == "__main__":
    main()