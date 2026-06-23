import os
from dotenv import load_dotenv
from google import genai
import time
import json


load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY environment variable not set")

client = genai.Client(api_key=api_key)

def correct_spelling(query):
    response = client.models.generate_content(
        model="gemma-4-31b-it",
        contents = f"""Fix any spelling errors in the user-provided movie search query below.
Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
Preserve punctuation and capitalization unless a change is required for a typo fix.
If there are no spelling errors, or if you're unsure, output the original query unchanged.
Output only the final query text, nothing else. If a user mistyped a word like 'ber' instead of 'bar' and 'baer' instead of 'bear', correct those. 
User query: "{query}"
"""
)

    return response.text


def rewrite_query(query):
    response = client.models.generate_content(
        model="gemma-4-31b-it",
        contents = """Rewrite the user-provided movie search query to be a highly effective, keyword-rich search string.

Instead of trying to guess a specific movie title, break the user's request down into searchable attributes like genre, plot elements, mood, and tropes. 

Rules:
- Strip out generic conversational filler (e.g., "the movie with", "a film about").
- Do not include specific movie titles unless the user explicitly named one.
- Keep it under 6 keywords.
- Separate terms cleanly.
- Focus heavily on words like "parent", "child", "sibling", "generational", "comedy" or "household" when "family" is mentioned.
- Avoid terms like "psychology", "sexuality", "romance" when "family", or "child" is mentioned, unless the user explicitly asks for those themes.
- Avoid general romantic terms like "relationships" or "dating" unless the user explicitly asks for romance.

Examples:
- "that bear movie where leo gets attacked" -> "wilderness survival bear attack drama"
- "movie about bear in london with marmalade" -> "family comedy talking bear london"
- "the movie with family emotions" -> "family drama emotional relationships psychology"

User query: "{user_query}"
""".format(user_query=query)
    )

    return response.text

def expand_query(query):
    response = client.models.generate_content(
        model='gemma-4-31b-it',
        contents=f"""Expand the user-provided movie search query below with related terms.

Add synonyms and related concepts that might appear in movie descriptions.
Keep expansions relevant and focused.
Output only the additional terms; they will be appended to the original query.

Examples:
- "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
- "action movie with bear" -> "action thriller bear chase fight adventure"
- "comedy with bear" -> "comedy funny bear humor lighthearted"

User query: "{query}"
"""
    )
    return response.text

def rerank_individual(query, results):
    for doc in results:
        prompt = f"""Rate how well this movie matches the search query.

Query: "{query}"
Movie: {doc.get("title", "")} - {doc.get("document", "")}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Output ONLY the number in your response, no other text or explanation.

Score:
"""
        response = client.models.generate_content(
            model='gemma-4-31b-it',
            contents=prompt
    )

        try:
            llm_score = float(response.text.strip())
        except ValueError:
            llm_score = 0.0
    
        doc['llm_score'] = llm_score
        time.sleep(3)  # To avoid hitting rate limits
    
    results.sort(key=lambda x: x["llm_score"], reverse=True)
    return results

def rerank_batch(query, results, limit):
    print(f"Re-ranking top {len(results)} results using batch method...")
    
    # build document list string
    doc_list_str = "\n".join([
        f"ID: {r['id']} | Title: {r['title']} | {r['doc']}"
        for r in results
    ])
    
    prompt = f"""Rank the movies listed below by relevance to the following search query.

Query: "{query}"

Movies:
{doc_list_str}

Return the movie IDs in order of relevance, best match first.

Your response must be a raw JSON array of integers.
Do not wrap the JSON in Markdown. Do not use a ```json code block.
Do not include any explanatory text.

For example:
[75, 12, 34, 2, 1]

Ranking:"""

    response = client.models.generate_content(
        model='gemma-4-31b-it',
        contents=prompt
    )

    try:
        text = response.text.strip()
        text = text.replace("```json", "").replace("```", "").strip()
        ranked_ids = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        print("Failed to parse LLM response, returning original order")
        return results[:limit]

    # map id → result
    id_to_result = {r["id"]: r for r in results}

    # reorder results based on ranked_ids
    reranked = []
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in id_to_result:
            result = id_to_result[doc_id]
            result["llm_rank"] = rank
            reranked.append(result)

    return reranked[:limit]

def evaluate_results(query, results):
    formatted_results = [
        f"{i+1}. {r['title']} - {r.get('document', '')}"
        for i, r in enumerate(results)
    ]
    
    prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:

Query: "{query}"

Results:
{chr(10).join(formatted_results)}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers other than 0, 1, 2, or 3.

Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

[2, 0, 3, 2, 0, 1]"""

    response = client.models.generate_content(
        model='gemma-4-31b-it',
        contents=prompt
    )

    try:
        text = response.text.strip()
        text = text.replace("```json", "").replace("```", "").strip()
        scores = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        scores = [0] * len(results)

    print()
    for i, result in enumerate(results):
        score = scores[i] if i < len(scores) else 0
        print(f"{i+1}. {result['title']}: {score}/3")

def augment_results(query, results):
    response = client.models.generate_content(
        model='gemma-4-31b-it',
        contents=f"""Answer the query below and give information based on the provided documents which has movie titles and descriptions.

The answer should be tailored to users of Hoopla, a movie streaming service.
If not enough information is available to provide a good answer, say so, but give the best answer possible while citing
the sources available.

Query: {query}

Documents:
{results}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources in the format [1], [2], etc. when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the provided documents, say "I don't have enough information"
- Be direct and informative
- Do not include asteriks for names of the movies, just give the title in plain text
- List all the citations at the end with Citation as the heading

Answer:"""
    )

    return response.text

def answer_the_user_question(question, results):
    response = client.models.generate_content(
        model='gemma-4-31b-it',
        contents=f"""Answer the user's question based on the provided movies that are available on Hoopla, a streaming service.

Question: {question}

Documents:
{results}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""
    )

    return response.text
