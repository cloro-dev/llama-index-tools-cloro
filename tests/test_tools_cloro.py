from unittest.mock import patch

import httpx
import pytest
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from llama_index.tools.cloro import CloroError, CloroToolSpec


def _response(status: int, body: dict) -> httpx.Response:
    return httpx.Response(status, json=body, request=httpx.Request("POST", "https://api.cloro.dev"))


GOOGLE = {
    "success": True,
    "result": {
        "organicResults": [
            {"position": 1, "title": "First", "link": "https://example.com/a", "snippet": "A."},
            {"position": 2, "title": "Unresolved", "link": "", "snippet": "No link."},
            {"position": 3, "title": "Redirect", "link": "https://www.google.com/goto?x=1", "snippet": "R."},
            {"position": 4, "title": "Second", "link": "https://example.org/b", "snippet": "B."},
        ],
        "aioverview": {"text": "An overview.", "sources": [{"label": "Src", "url": "https://example.net"}]},
    },
}

ANSWER = {
    "success": True,
    "result": {
        "text": "Plain.",
        "markdown": "**Answer.**",
        "sources": [
            {"position": 1, "label": "Source", "url": "https://example.com"},
            {"position": 2, "label": "Again", "url": "https://example.com"},
            {"position": 3, "label": "Search page", "url": "https://www.google.com/search?q=x"},
        ],
    },
}


def test_class():
    assert BaseToolSpec in CloroToolSpec.__mro__
    assert CloroToolSpec.spec_functions == [
        "google_search",
        "bing_search",
        "google_ai_mode",
        "bing_ai_mode",
        "chatgpt",
        "gemini",
        "meta_ai",
    ]


def test_tool_list():
    tools = CloroToolSpec(api_key="k").to_tool_list()
    assert [t.metadata.name for t in tools] == CloroToolSpec.spec_functions


def test_key_from_env(monkeypatch):
    monkeypatch.setenv("CLORO_API_KEY", "env-key")
    assert CloroToolSpec().api_key == "env-key"


def test_missing_key(monkeypatch):
    monkeypatch.delenv("CLORO_API_KEY", raising=False)
    with pytest.raises(ValueError, match="CLORO_API_KEY"):
        CloroToolSpec()


@patch("llama_index.tools.cloro.base.httpx.post")
def test_google_search(post):
    post.return_value = _response(200, GOOGLE)
    docs = CloroToolSpec(api_key="k").google_search("serp api", max_results=5, country="de")

    url = post.call_args.args[0]
    kwargs = post.call_args.kwargs
    assert url == "https://api.cloro.dev/v1/monitor/google"
    assert kwargs["json"] == {"query": "serp api", "country": "DE"}
    assert kwargs["headers"]["Authorization"] == "Bearer k"
    assert [d.metadata["url"] for d in docs] == ["https://example.com/a", "https://example.org/b"]
    assert docs[0].text == "First\nhttps://example.com/a\nA."


@patch("llama_index.tools.cloro.base.httpx.post")
def test_google_search_with_ai_overview(post):
    post.return_value = _response(200, GOOGLE)
    docs = CloroToolSpec(api_key="k", include_ai_overview=True).google_search("q", max_results=1)

    assert post.call_args.kwargs["json"] == {"query": "q", "country": "US", "include": {"aioverview": True}}
    assert len(docs) == 2
    assert docs[0].text == "An overview.\n\nSources:\n- Src: https://example.net"
    assert docs[0].metadata["engine"] == "google_ai_overview"
    assert docs[1].metadata["url"] == "https://example.com/a"


@patch("llama_index.tools.cloro.base.httpx.post")
def test_google_search_max_results(post):
    post.return_value = _response(200, GOOGLE)
    assert len(CloroToolSpec(api_key="k").google_search("q", max_results=1)) == 1


@patch("llama_index.tools.cloro.base.httpx.post")
def test_bing_search(post):
    post.return_value = _response(200, GOOGLE)
    docs = CloroToolSpec(api_key="k").bing_search("serp api", max_results=5, country="gb")

    assert post.call_args.args[0] == "https://api.cloro.dev/v1/monitor/bing"
    assert post.call_args.kwargs["json"] == {"query": "serp api", "country": "GB"}
    assert [d.metadata["url"] for d in docs] == ["https://example.com/a", "https://example.org/b"]


@patch("llama_index.tools.cloro.base.httpx.post")
def test_bing_search_with_ai_overview(post):
    post.return_value = _response(200, GOOGLE)
    docs = CloroToolSpec(api_key="k", include_ai_overview=True).bing_search("q", max_results=1)

    assert post.call_args.kwargs["json"] == {"query": "q", "country": "US", "include": {"aioverview": True}}
    assert len(docs) == 2
    assert docs[0].metadata["engine"] == "bing_ai_overview"
    assert docs[1].metadata["url"] == "https://example.com/a"


@patch("llama_index.tools.cloro.base.httpx.post")
def test_bing_search_query_too_long(post):
    with pytest.raises(ValueError, match="too long for Bing Search"):
        CloroToolSpec(api_key="k").bing_search("中" * 600)
    post.assert_not_called()


ADS = [
    {
        "position": 1,
        "blockPosition": "top",
        "type": "RESULT",
        "title": "Wok Sale",
        "url": "https://shop.example/woks",
        "page": 1,
        "description": "Carbon steel woks.",
    },
    {
        "position": 1,
        "blockPosition": "rhs",
        "type": "SHOPPING_CARD",
        "title": "14 in Wok",
        "url": "https://shop.example/wok-14",
        "page": 1,
        "price": {"value": 29, "currency": "$", "raw": "$29.00"},
        "store": "Shop",
    },
    {},
]
WITH_ADS = {"success": True, "result": {**GOOGLE["result"], "ads": ADS}}


@pytest.mark.parametrize("engine", ["google", "bing"])
@patch("llama_index.tools.cloro.base.httpx.post")
def test_search_with_ads(post, engine):
    post.return_value = _response(200, WITH_ADS)
    docs = getattr(CloroToolSpec(api_key="k", include_ads=True), f"{engine}_search")("wok", max_results=1)

    assert post.call_args.kwargs["json"] == {"query": "wok", "country": "US"}
    assert len(docs) == 4
    assert docs[1].text == "Ad: Wok Sale\nhttps://shop.example/woks\nCarbon steel woks."
    assert docs[1].metadata == {
        "engine": f"{engine}_ad",
        "title": "Wok Sale",
        "url": "https://shop.example/woks",
        "position": 1,
        "block_position": "top",
        "type": "RESULT",
    }
    assert docs[2].text == "Ad: 14 in Wok\nhttps://shop.example/wok-14\n$29.00\nShop"
    assert docs[2].metadata["price"] == "$29.00"
    assert docs[3].metadata == {"engine": f"{engine}_ad"}


@patch("llama_index.tools.cloro.base.httpx.post")
def test_search_ads_off_by_default(post):
    post.return_value = _response(200, WITH_ADS)
    docs = CloroToolSpec(api_key="k").bing_search("wok")
    assert [d.metadata["url"] for d in docs] == ["https://example.com/a", "https://example.org/b"]


@patch("llama_index.tools.cloro.base.httpx.post")
def test_search_include_ads_without_ads(post):
    post.return_value = _response(200, GOOGLE)
    assert len(CloroToolSpec(api_key="k", include_ads=True).bing_search("wok")) == 2


@pytest.mark.parametrize(
    ("method", "path", "engine"),
    [
        ("google_ai_mode", "/v1/monitor/aimode", "google_ai_mode"),
        ("bing_ai_mode", "/v1/monitor/bing/aimode", "bing_ai_mode"),
        ("chatgpt", "/v1/monitor/chatgpt", "chatgpt"),
        ("gemini", "/v1/monitor/gemini", "gemini"),
        ("meta_ai", "/v1/monitor/meta-ai", "meta_ai"),
    ],
)
@patch("llama_index.tools.cloro.base.httpx.post")
def test_answers(post, method, path, engine):
    post.return_value = _response(200, ANSWER)
    docs = getattr(CloroToolSpec(api_key="k", country="gb"), method)("What is a SERP?")

    assert post.call_args.args[0] == f"https://api.cloro.dev{path}"
    assert post.call_args.kwargs["json"] == {
        "prompt": "What is a SERP?",
        "country": "GB",
        "include": {"markdown": True},
    }
    assert len(docs) == 1
    assert docs[0].text == "**Answer.**\n\nSources:\n- Source: https://example.com"
    assert docs[0].metadata["engine"] == engine
    assert docs[0].metadata["sources"] == [{"title": "Source", "url": "https://example.com"}]


@patch("llama_index.tools.cloro.base.httpx.post")
def test_bing_prompt_too_long(post):
    # 600 CJK characters are 5,400 characters once URL-encoded.
    with pytest.raises(ValueError, match="too long for Bing AI Mode"):
        CloroToolSpec(api_key="k").bing_ai_mode("中" * 600)
    post.assert_not_called()


@patch("llama_index.tools.cloro.base.httpx.post")
def test_api_error(post):
    post.return_value = _response(
        402, {"success": False, "error": {"code": "INSUFFICIENT_CREDITS", "message": "Not enough credits"}}
    )
    with pytest.raises(CloroError, match="402: INSUFFICIENT_CREDITS Not enough credits"):
        CloroToolSpec(api_key="k").gemini("hi")


@patch("llama_index.tools.cloro.base.httpx.post")
def test_network_error(post):
    post.side_effect = httpx.ConnectError("down")
    with pytest.raises(CloroError, match="failed"):
        CloroToolSpec(api_key="k").chatgpt("hi")
