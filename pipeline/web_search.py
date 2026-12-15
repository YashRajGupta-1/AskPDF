import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()  # ensures .env works both under uvicorn and when run via python -m pipeline.web_search


def search_web(query: str, max_results: int = 10, keep_results: int = 4) -> list[dict]:
    """
    Search with Tavily, rerank the snippets, return the best chunk dicts.
    """
    api_key = os.environ.get("TAVILY_API_KEY", "")
    if not api_key:
        print("[web_search] TAVILY_API_KEY is missing")
        return []
    try:
        resp = TavilyClient(api_key=api_key).search(
            query, max_results=max_results, search_depth="basic"
        )
    except Exception as e:
        print(f"[web_search] Tavily error: {e}")
        return []

    chunks = []
    for item in resp.get("results", []):
        body = (item.get("content") or "").strip()
        if not body:
            continue
        chunks.append({
            "text": body,
            "page": 0,
            "source": "web",
            "title": (item.get("title") or "").strip(),
            "link": (item.get("url") or "").strip(),
        })

    if not chunks:
        return []

    # rerank snippets so only the most relevant ones reach the grader
    try:
        from pipeline.rerank import rerank
        return rerank(query, chunks, k=min(keep_results, len(chunks)))
    except Exception as e:
        print(f"[web_search] rerank failed, using raw order: {e}")
        return chunks[:keep_results]


if __name__ == "__main__":
    sample = search_web("what is the petrol price in delhi today?")
    for idx, item in enumerate(sample, 1):
        print(f"{idx}. {item['title']} -> {item['link']}")
        print(f"   score={item.get('score')}  {item['text'][:140]}...")