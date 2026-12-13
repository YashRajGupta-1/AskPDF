import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()  # ensures .env works both under uvicorn and when run via python -m pipeline.web_search


def search_web(query: str, max_results: int = 5) -> list[dict]:
    """
    Search with Tavily and return normalized chunk dicts with 'link' preserved.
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
            "source": "web",
            "title": (item.get("title") or "").strip(),
            "link": (item.get("url") or "").strip(),
        })
    return chunks


if __name__ == "__main__":
    sample = search_web("what is the petrol price in delhi today?", max_results=3)
    for idx, item in enumerate(sample, 1):
        print(f"{idx}. {item['title']} -> {item['link']}")
        print(f"   {item['text'][:140]}...")
