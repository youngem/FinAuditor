"""
Serper Search Tool
Provides web search capability via Serper API
"""
import logging
from typing import List, Dict
import requests

logger = logging.getLogger(__name__)


class SerperSearchTool:
    """
    Lightweight wrapper around Serper search API with key rotation.
    """

    def __init__(self, api_keys: list, base_url: str = "https://google.serper.dev/search"):
        self.keys = [key.strip() for key in (api_keys or []) if key.strip()]
        self.base_url = base_url or "https://google.serper.dev/search"
        self.index = 0

        if self.keys:
            logger.info("SerperSearchTool initialized with %d API keys", len(self.keys))
        else:
            logger.warning("SerperSearchTool disabled (no API keys provided)")

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Execute a web search query using Serper.

        Args:
            query: Search query text
            top_k: Maximum number of organic results to return

        Returns:
            List of dictionaries with title, link, snippet
        """
        if not self.keys:
            raise RuntimeError("Serper API keys not configured")

        if not query:
            return []

        payload = {"q": query, "num": top_k}

        for _ in range(len(self.keys)):
            api_key = self.keys[self.index]
            headers = {
                "X-API-KEY": api_key,
                "Content-Type": "application/json"
            }
            try:
                response = requests.post(
                    self.base_url,
                    headers=headers,
                    json=payload,
                    timeout=20
                )
                response.raise_for_status()
                data = response.json()
                return self._parse_results(data, top_k)
            except Exception as exc:
                logger.warning("Serper key %s failed (%s). Trying next key.", api_key[:6], exc)
                self.index = (self.index + 1) % len(self.keys)
                continue

        raise RuntimeError("All Serper API keys failed. Please refresh SERPER_API_KEYS.")

    def _parse_results(self, data: dict, top_k: int) -> List[Dict]:
        organic = data.get("organic", [])
        results = []

        for item in organic[:top_k]:
            results.append({
                "title": item.get("title", "Untitled"),
                "link": item.get("link", ""),
                "snippet": item.get("snippet", ""),
                "position": item.get("position", 0),
                "source": item.get("source", "")
            })

        return results


if __name__ == "__main__":
    from config import APIConfig

    tool = SerperSearchTool(
        api_keys=APIConfig.SERPER_API_KEYS,
        base_url=APIConfig.SERPER_URL
    )

    if tool.keys:
        print("Testing web search...")
        try:
            results = tool.search("Apple stock price 2024", top_k=3)
            for r in results:
                print(f"\n{r['title']}")
                print(f"  {r['snippet'][:100]}...")
        except Exception as e:
            print(f"Search failed: {e}")
    else:
        print("No API keys configured")
