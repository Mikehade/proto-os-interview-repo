"""
Unit tests for OpenRouterLLMService.

The OpenRouterClient is mocked via AsyncMock so no HTTP calls are made.
Tests verify correct translation between domain schemas and OpenRouter
wire-format models.
"""
import pytest
from unittest.mock import AsyncMock, patch

from integrations.openrouter.exceptions import OpenRouterAPIError, OpenRouterAuthError
from integrations.openrouter.models import (
    ChatCompletionChunk,
    ChatCompletionChoice,
    ChatCompletionResponse,
    CreditsResponse,
    DeltaContent,
    GenerationResponse,
    MessageParam,
    ModelEndpoint,
    ModelEndpointsResponse,
    ModelInfo,
    ModelsResponse,
    StreamChoice,
    UsageStats,
)
from src.core.llm.schemas import ChatMessage, ChatRequest, StreamChunk
from src.infrastructure.services.llm import OpenRouterLLMService


def _make_chat_request(
    model="openai/gpt-4o",
    content="Hello",
    response_schema=None,
    extra=None,
):
    return ChatRequest(
        model=model,
        messages=[ChatMessage(role="user", content=content)],
        response_schema=response_schema,
        extra=extra or {},
    )


def _make_or_response(content="Hi!", finish_reason="stop"):
    return ChatCompletionResponse(
        id="gen-1",
        model="openai/gpt-4o",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=MessageParam(role="assistant", content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=UsageStats(prompt_tokens=5, completion_tokens=3, total_tokens=8),
    )


def _make_stream_chunk(content, finish_reason=None):
    return ChatCompletionChunk(
        id="chunk-1",
        model="openai/gpt-4o",
        choices=[
            StreamChoice(
                index=0,
                delta=DeltaContent(content=content),
                finish_reason=finish_reason,
            )
        ],
    )


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

class TestOpenRouterLLMServiceInitialization:
    """Test suite for service initialization."""

    def test_stores_injected_client(self, mock_openrouter_client):
        """Should store the injected client."""
        service = OpenRouterLLMService(client=mock_openrouter_client)
        assert service._client is mock_openrouter_client


# ---------------------------------------------------------------------------
# _build_request (static helper)
# ---------------------------------------------------------------------------

class TestBuildRequest:
    """Test suite for the internal _build_request helper."""

    def test_maps_messages_correctly(self):
        request = _make_chat_request(content="Test")
        result = OpenRouterLLMService._build_request(request, stream=False)
        assert result.messages[0].role == "user"
        assert result.messages[0].content == "Test"

    def test_sets_stream_flag(self):
        request = _make_chat_request()
        assert OpenRouterLLMService._build_request(request, stream=True).stream is True
        assert OpenRouterLLMService._build_request(request, stream=False).stream is False

    def test_builds_response_format_when_schema_provided(self):
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
        request = _make_chat_request(response_schema=schema)
        result = OpenRouterLLMService._build_request(request, stream=False)
        assert result.response_format is not None
        assert result.response_format["type"] == "json_schema"
        assert result.response_format["json_schema"]["schema"] == schema
        assert result.response_format["json_schema"]["strict"] is True

    def test_response_format_is_none_when_no_schema(self):
        request = _make_chat_request()
        result = OpenRouterLLMService._build_request(request, stream=False)
        assert result.response_format is None

    def test_passes_extra_body(self):
        request = _make_chat_request(extra={"top_k": 50})
        result = OpenRouterLLMService._build_request(request, stream=False)
        assert result.extra_body == {"top_k": 50}

    def test_extra_body_is_none_when_empty_extra(self):
        request = _make_chat_request(extra={})
        result = OpenRouterLLMService._build_request(request, stream=False)
        assert result.extra_body is None


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------

class TestOpenRouterLLMServiceChat:
    """Test suite for the chat method."""

    @pytest.mark.asyncio
    async def test_returns_chat_response(self, llm_service, mock_openrouter_client):
        """Should map OpenRouter response to domain ChatResponse."""
        mock_openrouter_client.chat_completion.return_value = _make_or_response("Hi!")
        result = await llm_service.chat(_make_chat_request())
        assert result.id == "gen-1"
        assert result.content == "Hi!"
        assert result.finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_maps_usage_stats(self, llm_service, mock_openrouter_client):
        """Should correctly map token usage."""
        mock_openrouter_client.chat_completion.return_value = _make_or_response()
        result = await llm_service.chat(_make_chat_request())
        assert result.prompt_tokens == 5
        assert result.completion_tokens == 3
        assert result.total_tokens == 8

    @pytest.mark.asyncio
    async def test_returns_empty_content_when_no_choices(self, llm_service, mock_openrouter_client):
        """Should return empty string content when choices list is empty."""
        response = ChatCompletionResponse(
            id="gen-empty", model="openai/gpt-4o", choices=[]
        )
        mock_openrouter_client.chat_completion.return_value = response
        result = await llm_service.chat(_make_chat_request())
        assert result.content == ""
        assert result.finish_reason is None

    @pytest.mark.asyncio
    async def test_returns_zero_tokens_when_no_usage(self, llm_service, mock_openrouter_client):
        """Should default token counts to 0 when usage is None."""
        response = ChatCompletionResponse(
            id="gen-1", model="openai/gpt-4o",
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=MessageParam(role="assistant", content="Hi"),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )
        mock_openrouter_client.chat_completion.return_value = response
        result = await llm_service.chat(_make_chat_request())
        assert result.prompt_tokens == 0
        assert result.total_tokens == 0

    @pytest.mark.asyncio
    async def test_raw_contains_response_dump(self, llm_service, mock_openrouter_client):
        """Should include the raw provider response in the result."""
        or_resp = _make_or_response()
        mock_openrouter_client.chat_completion.return_value = or_resp
        result = await llm_service.chat(_make_chat_request())
        assert result.raw == or_resp.model_dump()

    @pytest.mark.asyncio
    async def test_reraises_openrouter_error(self, llm_service, mock_openrouter_client):
        """Should re-raise OpenRouterError without wrapping."""
        mock_openrouter_client.chat_completion.side_effect = OpenRouterAuthError("bad key")
        with pytest.raises(OpenRouterAuthError):
            await llm_service.chat(_make_chat_request())

    @pytest.mark.asyncio
    async def test_reraises_unexpected_exception(self, llm_service, mock_openrouter_client):
        """Should propagate unexpected exceptions."""
        mock_openrouter_client.chat_completion.side_effect = RuntimeError("unexpected")
        with pytest.raises(RuntimeError):
            await llm_service.chat(_make_chat_request())


# ---------------------------------------------------------------------------
# stream
# ---------------------------------------------------------------------------

class TestOpenRouterLLMServiceStream:
    """Test suite for the stream method."""

    async def _collect(self, service, request):
        chunks = []
        async for chunk in service.stream(request):
            chunks.append(chunk)
        return chunks

    def _mock_stream(self, mock_client, raw_chunks):
        async def _gen(*args, **kwargs):
            for c in raw_chunks:
                yield c
        mock_client.stream_chat_completion.return_value = _gen()

    @pytest.mark.asyncio
    async def test_yields_stream_chunks(self, llm_service, mock_openrouter_client):
        """Should yield StreamChunk objects for each SSE event."""
        raw = [_make_stream_chunk("Hello"), _make_stream_chunk(" world", "stop")]
        self._mock_stream(mock_openrouter_client, raw)
        chunks = await self._collect(llm_service, _make_chat_request())
        # 2 content chunks + 1 final sentinel
        assert len(chunks) == 3
        assert chunks[0].delta == "Hello"
        assert chunks[1].delta == " world"

    @pytest.mark.asyncio
    async def test_final_chunk_has_is_final_true(self, llm_service, mock_openrouter_client):
        """Last yielded chunk should have is_final=True."""
        raw = [_make_stream_chunk("Hi", "stop")]
        self._mock_stream(mock_openrouter_client, raw)
        chunks = await self._collect(llm_service, _make_chat_request())
        assert chunks[-1].is_final is True

    @pytest.mark.asyncio
    async def test_final_chunk_has_empty_delta(self, llm_service, mock_openrouter_client):
        """Sentinel final chunk should have empty delta."""
        raw = [_make_stream_chunk("Hi", "stop")]
        self._mock_stream(mock_openrouter_client, raw)
        chunks = await self._collect(llm_service, _make_chat_request())
        assert chunks[-1].delta == ""

    @pytest.mark.asyncio
    async def test_non_final_chunks_have_is_final_false(self, llm_service, mock_openrouter_client):
        """All but last chunk should have is_final=False."""
        raw = [_make_stream_chunk("A"), _make_stream_chunk("B", "stop")]
        self._mock_stream(mock_openrouter_client, raw)
        chunks = await self._collect(llm_service, _make_chat_request())
        for chunk in chunks[:-1]:
            assert chunk.is_final is False

    @pytest.mark.asyncio
    async def test_handles_empty_stream(self, llm_service, mock_openrouter_client):
        """Should yield nothing when the stream is empty."""
        self._mock_stream(mock_openrouter_client, [])
        chunks = await self._collect(llm_service, _make_chat_request())
        assert chunks == []

    @pytest.mark.asyncio
    async def test_handles_null_delta_content(self, llm_service, mock_openrouter_client):
        """Should treat null delta content as empty string."""
        chunk = ChatCompletionChunk(
            id="c1", model="openai/gpt-4o",
            choices=[StreamChoice(index=0, delta=DeltaContent(content=None))]
        )
        self._mock_stream(mock_openrouter_client, [chunk])
        chunks = await self._collect(llm_service, _make_chat_request())
        assert chunks[0].delta == ""

    @pytest.mark.asyncio
    async def test_reraises_openrouter_error(self, llm_service, mock_openrouter_client):
        async def _raise(*args, **kwargs):
            raise OpenRouterAPIError("stream error")
            yield  # make it an async generator
        mock_openrouter_client.stream_chat_completion = _raise
        with pytest.raises(OpenRouterAPIError):
            await self._collect(llm_service, _make_chat_request())


# ---------------------------------------------------------------------------
# list_models
# ---------------------------------------------------------------------------

class TestOpenRouterLLMServiceListModels:
    """Test suite for list_models method."""

    @pytest.mark.asyncio
    async def test_returns_list_of_dicts(self, llm_service, mock_openrouter_client, models_response_payload):
        mock_openrouter_client.list_models.return_value = models_response_payload
        result = await llm_service.list_models()
        assert isinstance(result, list)
        assert result[0]["id"] == "openai/gpt-4o"

    @pytest.mark.asyncio
    async def test_returns_empty_list_when_no_models(self, llm_service, mock_openrouter_client):
        mock_openrouter_client.list_models.return_value = ModelsResponse(data=[])
        result = await llm_service.list_models()
        assert result == []



# ---------------------------------------------------------------------------
# get_generation
# ---------------------------------------------------------------------------

class TestOpenRouterLLMServiceGetGeneration:
    """Test suite for get_generation method."""

    @pytest.mark.asyncio
    async def test_returns_dict(self, llm_service, mock_openrouter_client, generation_response_payload):
        mock_openrouter_client.get_generation.return_value = generation_response_payload
        result = await llm_service.get_generation("gen-abc123")
        assert isinstance(result, dict)
        assert result["id"] == "gen-abc123"
        assert result["total_cost"] == 0.0012

    @pytest.mark.asyncio
    async def test_passes_generation_id_to_client(self, llm_service, mock_openrouter_client, generation_response_payload):
        mock_openrouter_client.get_generation.return_value = generation_response_payload
        await llm_service.get_generation("gen-abc123")
        mock_openrouter_client.get_generation.assert_called_once_with("gen-abc123")


# ---------------------------------------------------------------------------
# get_credits
# ---------------------------------------------------------------------------

class TestOpenRouterLLMServiceGetCredits:
    """Test suite for get_credits method."""

    @pytest.mark.asyncio
    async def test_returns_dict(self, llm_service, mock_openrouter_client, credits_response_payload):
        mock_openrouter_client.get_credits.return_value = credits_response_payload
        result = await llm_service.get_credits()
        assert isinstance(result, dict)
        assert result["remaining_credits"] == 94.5

    @pytest.mark.asyncio
    async def test_reraises_openrouter_error(self, llm_service, mock_openrouter_client):
        mock_openrouter_client.get_credits.side_effect = OpenRouterAPIError("error")
        with pytest.raises(OpenRouterAPIError):
            await llm_service.get_credits()