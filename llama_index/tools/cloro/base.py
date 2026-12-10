"""cloro tool spec: live Google and Bing results and AI search engine answers."""

import os
from typing import Any

import httpx
from llama_index.core.schema import Document
from llama_index.core.tools.tool_spec.base import BaseToolSpec

CLORO_API_BASE = "https://api.cloro.dev"
USER_AGENT = "llama-index-tools-cloro"

# Bing Search and Bing AI Mode refuse a query longer than this after URL encoding.
BING_PROMPT_LIMIT = 3500


class CloroError(RuntimeError):
    """The cloro API returned an error or a response that cannot be read."""


def _is_direct_link(url: Any) -> bool:
    """Return True for an http(s) link that is not a Google redirect or search page."""
    return (
        isinstance(url, str)
        and url.startswith(("http://", "https://"))
        and "google.com/goto" not in url
        and "google.com/search" not in url
    )


def _encoded_length(prompt: str) -> int:
    from urllib.parse import quote

    return len(quote(prompt.strip(), safe="-_.!~*'()").replace("%20", "+"))


class CloroToolSpec(BaseToolSpec):
    """
    cloro tool spec.

    Live Google and Bing search results with the optional AI Overview, and the answers that Google AI Mode,
    Bing AI Mode, ChatGPT, Gemini and Meta AI give to a prompt, with the sources they cite. Each call
    loads the live page for the country you choose and uses cloro credits.
    """

    spec_functions = [
        "google_search",
        "bing_search",
        "google_ai_mode",
        "bing_ai_mode",
        "chatgpt",
        "gemini",
        "meta_ai",
    ]

    def __init__(
        self,
        api_key: str | None = None,
        country: str = "US",
        timeout: float = 180.0,
        include_ai_overview: bool = False,
        include_ads: bool = False,
    ) -> None:
        """
        Initialize with parameters.

        Args:
            api_key: cloro API key. Defaults to the CLORO_API_KEY environment variable.
            country: ISO 3166-1 alpha-2 country code for the search location.
            timeout: Request timeout in seconds. An AI answer can take 15 to 60 seconds.
            include_ai_overview: Make google_search and bing_search also return the AI Overview and
                its sources, as the first Document. Costs 2 more credits per search.
            include_ads: Make google_search and bing_search also return the ads on the page, after the
                organic results. Costs no more credits.

        """
        api_key = api_key or os.environ.get("CLORO_API_KEY")
        if not api_key:
            raise ValueError("Set CLORO_API_KEY or pass api_key. Get a key at https://dashboard.cloro.com")
        self.api_key = api_key
        self.country = country
        self.timeout = timeout
        self.include_ai_overview = include_ai_overview
        self.include_ads = include_ads

    def google_search(self, query: str, max_results: int = 10, country: str | None = None) -> list[Document]:
        """
        Search Google and return the organic results of the first results page.

        When the tool spec has include_ai_overview turned on, it also returns the Google AI Overview.
        When it has include_ads turned on, it also returns the ads on the page.

        Args:
            query: The search query.
            max_results: The maximum number of results to return.
            country: Optional ISO 3166-1 alpha-2 country code, for example "GB".

        Returns:
            One Document per result. The text has the title, the URL and the snippet. With the AI
            Overview turned on, the first Document is the AI Overview, followed by its sources.
            With the ads turned on, one more Document per ad. Its text starts with "Ad:".

        """
        return self._search("google", "/v1/monitor/google", query, max_results, country)

    def bing_search(self, query: str, max_results: int = 10, country: str | None = None) -> list[Document]:
        """
        Search Bing and return the organic results of the first results page.

        When the tool spec has include_ai_overview turned on, it also returns the Bing AI Overview.
        When it has include_ads turned on, it also returns the ads on the page.

        Args:
            query: The search query. At most 3,500 characters after URL encoding.
            max_results: The maximum number of results to return.
            country: Optional ISO 3166-1 alpha-2 country code, for example "GB". It sets the Bing market.

        Returns:
            One Document per result. The text has the title, the URL and the snippet. With the AI
            Overview turned on, the first Document is the AI Overview, followed by its sources.
            With the ads turned on, one more Document per ad. Its text starts with "Ad:".

        """
        if _encoded_length(query) > BING_PROMPT_LIMIT:
            raise ValueError(
                "The query is too long for Bing Search: at most 3,500 characters after "
                "URL encoding. Non-Latin scripts allow fewer characters."
            )
        return self._search("bing", "/v1/monitor/bing", query, max_results, country)

    def _search(self, engine: str, path: str, query: str, max_results: int, country: str | None) -> list[Document]:
        payload: dict[str, Any] = {"query": query, "country": (country or self.country).upper()}
        if self.include_ai_overview:
            payload["include"] = {"aioverview": True}
        result = self._post(path, payload)
        organic = [
            item
            for item in result.get("organicResults") or []
            if isinstance(item, dict) and _is_direct_link(item.get("link"))
        ][:max_results]
        documents = [
            Document(
                text=f"{item.get('title') or ''}\n{item['link']}\n{item.get('snippet') or ''}".strip(),
                metadata={
                    "title": item.get("title") or "",
                    "url": item["link"],
                    "position": item.get("position"),
                },
            )
            for item in organic
        ]
        if self.include_ads:
            documents += [
                self._ad_document(f"{engine}_ad", ad) for ad in result.get("ads") or [] if isinstance(ad, dict)
            ]
        overview = result.get("aioverview")
        if self.include_ai_overview and isinstance(overview, dict) and overview.get("text"):
            documents.insert(0, self._with_sources(f"{engine}_ai_overview", query, overview["text"], overview))
        return documents

    @staticmethod
    def _ad_document(engine: str, ad: dict[str, Any]) -> Document:
        # Every field of an ad can be absent.
        price = ad.get("price")
        metadata = {
            "title": ad.get("title"),
            "url": ad.get("url") if _is_direct_link(ad.get("url")) else None,
            "position": ad.get("position"),
            "block_position": ad.get("blockPosition"),
            "type": ad.get("type"),
            "price": price.get("raw") if isinstance(price, dict) else None,
            "store": ad.get("store"),
        }
        metadata = {key: value for key, value in metadata.items() if value}
        lines = [f"Ad: {metadata.get('title', '')}".strip(), metadata.get("url"), ad.get("description")]
        lines += [metadata.get("price"), metadata.get("store")]
        return Document(text="\n".join(line for line in lines if line), metadata={"engine": engine, **metadata})

    def google_ai_mode(self, prompt: str, country: str | None = None) -> list[Document]:
        """
        Ask Google AI Mode a question and return its answer with the cited sources.

        Args:
            prompt: The question to ask.
            country: Optional ISO 3166-1 alpha-2 country code, for example "GB".

        Returns:
            One Document with the answer as Markdown, followed by its sources.

        """
        return self._answer("google_ai_mode", "/v1/monitor/aimode", prompt, country)

    def bing_ai_mode(self, prompt: str, country: str | None = None) -> list[Document]:
        """
        Ask Bing AI Mode (Copilot Search in Bing) a question and return its answer with the cited sources.

        Args:
            prompt: The question to ask. At most 3,500 characters after URL encoding.
            country: Optional ISO 3166-1 alpha-2 country code, for example "GB".

        Returns:
            One Document with the answer as Markdown, followed by its sources.

        """
        if _encoded_length(prompt) > BING_PROMPT_LIMIT:
            raise ValueError(
                "The prompt is too long for Bing AI Mode: at most 3,500 characters after "
                "URL encoding. Non-Latin scripts allow fewer characters."
            )
        return self._answer("bing_ai_mode", "/v1/monitor/bing/aimode", prompt, country)

    def chatgpt(self, prompt: str, country: str | None = None) -> list[Document]:
        """
        Ask ChatGPT a question and return the answer it shows users, with the cited sources.

        Args:
            prompt: The question to ask.
            country: Optional ISO 3166-1 alpha-2 country code, for example "GB".

        Returns:
            One Document with the answer as Markdown, followed by its sources.

        """
        return self._answer("chatgpt", "/v1/monitor/chatgpt", prompt, country)

    def gemini(self, prompt: str, country: str | None = None) -> list[Document]:
        """
        Ask Gemini a question and return its answer with the cited sources.

        Args:
            prompt: The question to ask.
            country: Optional ISO 3166-1 alpha-2 country code, for example "GB".

        Returns:
            One Document with the answer as Markdown, followed by its sources.

        """
        return self._answer("gemini", "/v1/monitor/gemini", prompt, country)

    def meta_ai(self, prompt: str, country: str | None = None) -> list[Document]:
        """
        Ask Meta AI a question and return its answer with the cited sources.

        Args:
            prompt: The question to ask. At most 10,000 characters.
            country: Optional ISO 3166-1 alpha-2 country code, for example "GB". CN and RU are not available.

        Returns:
            One Document with the answer as Markdown, followed by its sources.

        """
        return self._answer("meta_ai", "/v1/monitor/meta-ai", prompt, country)

    def _answer(self, engine: str, path: str, prompt: str, country: str | None) -> list[Document]:
        result = self._post(
            path,
            {
                "prompt": prompt,
                "country": (country or self.country).upper(),
                "include": {"markdown": True},
            },
        )
        answer = result.get("markdown") or result.get("text") or ""
        return [self._with_sources(engine, prompt, answer, result)]

    @staticmethod
    def _with_sources(engine: str, prompt: str, answer: str, result: dict[str, Any]) -> Document:
        sources: list[dict[str, Any]] = []
        for source in result.get("sources") or []:
            url = source.get("url") if isinstance(source, dict) else None
            if _is_direct_link(url) and url not in [s["url"] for s in sources]:
                sources.append({"title": source.get("label") or "", "url": url})
        text = answer
        if sources:
            text += "\n\nSources:\n" + "\n".join(
                f"- {s['title']}: {s['url']}" if s["title"] else f"- {s['url']}" for s in sources
            )
        return Document(text=text, metadata={"engine": engine, "prompt": prompt, "sources": sources})

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = httpx.post(
                f"{CLORO_API_BASE}{path}",
                json=payload,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": USER_AGENT,
                },
                timeout=self.timeout,
            )
        except httpx.HTTPError as error:
            raise CloroError(f"Request to cloro {path} failed: {error}") from error
        try:
            data = response.json()
        except ValueError:
            data = None
        if response.is_error or not isinstance(data, dict) or not data.get("success"):
            error = data.get("error") if isinstance(data, dict) else None
            code = error.get("code") if isinstance(error, dict) else None
            message = error.get("message") if isinstance(error, dict) else None
            raise CloroError(
                f"cloro {path} returned HTTP {response.status_code}: {code or 'no error code'} {message or ''}".strip()
            )
        result = data.get("result")
        if not isinstance(result, dict):
            raise CloroError(f"cloro {path} returned no result.")
        return result
