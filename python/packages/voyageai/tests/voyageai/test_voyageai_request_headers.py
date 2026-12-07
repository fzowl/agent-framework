# Copyright (c) Microsoft. All rights reserved.

"""The HTTP headers a Voyage AI request carries, checked on the wire.

The clients talk to a local HTTP server, so these tests see the headers the SDK really sends.
"""

import importlib.metadata
from collections.abc import AsyncIterator
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from multidict import CIMultiDict
from voyageai.client_async import AsyncClient

from agent_framework_voyageai import VoyageAIContextualizedEmbeddingClient, VoyageAIEmbeddingClient

PACKAGE_VERSION = importlib.metadata.version("agent-framework-voyageai")


class Recorder:
    """A local stand-in for the Voyage AI API that records every request."""

    def __init__(self) -> None:
        self.requests: list[tuple[CIMultiDict[str], dict[str, Any]]] = []

    async def handle(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append((CIMultiDict(request.headers), body))
        if request.path.endswith("/contextualizedembeddings"):
            return web.json_response({
                "object": "list",
                "model": body["model"],
                "data": [
                    {"object": "list", "index": 0, "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}]}
                ],
                "usage": {"total_tokens": 3},
            })
        return web.json_response({
            "object": "list",
            "model": body["model"],
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
            "usage": {"total_tokens": 3},
        })


@pytest.fixture(autouse=True)
def _no_tokenizer_download(monkeypatch: pytest.MonkeyPatch) -> None:
    # Token counting loads a tokenizer from the Hugging Face Hub; the headers do not depend on it.
    monkeypatch.setattr(AsyncClient, "count_tokens", lambda self, texts, model: 1)  # pyright: ignore[reportUnknownLambdaType]
    for name in (
        "VOYAGE_API_KEY",
        "VOYAGE_EMBEDDING_MODEL",
        "VOYAGE_CONTEXTUALIZED_EMBEDDING_MODEL",
        "VOYAGE_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
async def api() -> AsyncIterator[tuple[Recorder, str]]:
    recorder = Recorder()
    app = web.Application()
    app.router.add_post("/{tail:.*}", recorder.handle)
    server = TestServer(app)
    await server.start_server()
    try:
        yield recorder, str(server.make_url("/v1")).rstrip("/")
    finally:
        await server.close()


def assert_voyage_headers(headers: CIMultiDict[str], body: dict[str, Any], model: str) -> None:
    assert headers.getall("X-Voyage-Model") == [model]
    assert body["model"] == model
    assert headers.getall("X-Voyage-Wrapper") == [f"agent-framework-voyageai/{PACKAGE_VERSION}"]
    # The SDK keeps its own identity in User-Agent; the integration is not hidden behind a custom one.
    assert headers["User-Agent"].startswith("voyageai-python/")


async def test_embedding_request_carries_model_and_wrapper(api: tuple[Recorder, str]) -> None:
    recorder, base_url = api
    client = VoyageAIEmbeddingClient(model="voyage-4", api_key="key", base_url=base_url)

    await client.get_embeddings(["hello"])

    ((headers, body),) = recorder.requests
    assert_voyage_headers(headers, body, "voyage-4")


async def test_every_split_request_carries_its_own_model_header(
    api: tuple[Recorder, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder, base_url = api
    # Each input counts as 200K tokens, so every one needs its own request.
    monkeypatch.setattr(AsyncClient, "count_tokens", lambda self, texts, model: 200_000)  # pyright: ignore[reportUnknownLambdaType]
    client = VoyageAIEmbeddingClient(model="voyage-4-large", api_key="key", base_url=base_url)

    await client.get_embeddings(["a", "b"])

    assert len(recorder.requests) == 2
    for headers, body in recorder.requests:
        assert_voyage_headers(headers, body, "voyage-4-large")


async def test_contextualized_request_carries_model_and_wrapper(api: tuple[Recorder, str]) -> None:
    recorder, base_url = api
    client = VoyageAIContextualizedEmbeddingClient(model="voyage-context-4", api_key="key", base_url=base_url)

    await client.get_contextualized_embeddings(["a document"], options={"input_type": "document"})

    ((headers, body),) = recorder.requests
    assert_voyage_headers(headers, body, "voyage-context-4")
