import asyncio
import pytest
from unittest.mock import MagicMock, AsyncMock

from neatlogs.core import LLMSpan, LLMTracker
from neatlogs.stream_wrapper import NeatlogsStreamWrapper, NeatlogsAsyncStreamWrapper
from neatlogs.event_handlers.openai import OpenAIHandler
from neatlogs.event_handlers.base import BaseEventHandler

# --- Mock Choices and Deltas ---
class MockDelta:
    def __init__(self, content):
        self.content = content

class MockChoice:
    def __init__(self, content, finish_reason=None):
        self.delta = MockDelta(content)
        self.finish_reason = finish_reason

class MockUsage:
    def __init__(self, prompt_tokens, completion_tokens, total_tokens=None):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens

class MockChunk:
    def __init__(self, id, model, content, finish_reason=None, usage=None):
        self.id = id
        self.model = model
        self.choices = [MockChoice(content, finish_reason)] if content is not None else []
        self.usage = usage

# --- Synchronous Stream Mock ---
class MockSyncStream:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.closed = False

    def __next__(self):
        return next(self.chunks)

    def close(self):
        self.closed = True

# --- Asynchronous Stream Mock ---
class MockAsyncStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.index = 0
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.index < len(self.chunks):
            chunk = self.chunks[self.index]
            self.index += 1
            return chunk
        raise StopAsyncIteration

    async def close(self):
        self.closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
        return False

# --- Unit Tests ---

def test_sync_stream_wrapper_attributes_and_finalization():
    # Setup
    span = MagicMock(spec=LLMSpan)
    span.prompt_tokens = 0
    span.completion_tokens = 0
    span.total_tokens = 0
    span.model = "gpt-4"
    span.completion = ""
    
    tracker = MagicMock(spec=LLMTracker)
    
    # Mock global tracker retrieval
    from neatlogs import core
    core._global_tracker = tracker

    chunks = [
        MockChunk("chatcmpl-1", "gpt-4", "Hello"),
        MockChunk("chatcmpl-1", "gpt-4", " world"),
        MockChunk("chatcmpl-1", "gpt-4", None, finish_reason="stop", usage=MockUsage(10, 5, 15))
    ]
    
    raw_stream = MockSyncStream(chunks)
    wrapper = NeatlogsStreamWrapper(raw_stream, span, {"model": "gpt-4"})
    
    # Test attribute forwarding
    assert wrapper.closed is False
    wrapper.close()
    assert wrapper.closed is True
    
    # Consume stream
    collected = []
    for chunk in wrapper:
        collected.append(chunk)
        
    assert len(collected) == 3
    assert span.completion == "Hello world"
    assert span.prompt_tokens == 10
    assert span.completion_tokens == 5
    assert span.total_tokens == 15
    
    # Ensure end_llm_span is called exactly once
    tracker.end_llm_span.assert_called_once_with(span, success=True)
    
    # Clean up global tracker
    core._global_tracker = None

@pytest.mark.asyncio
async def test_async_stream_wrapper_iteration_and_finalization():
    # Setup
    span = MagicMock(spec=LLMSpan)
    span.prompt_tokens = 0
    span.completion_tokens = 0
    span.total_tokens = 0
    span.model = "gpt-4"
    span.completion = ""
    
    tracker = MagicMock(spec=LLMTracker)
    
    from neatlogs import core
    core._global_tracker = tracker

    chunks = [
        MockChunk("chatcmpl-2", "gpt-4", "Asynchronous"),
        MockChunk("chatcmpl-2", "gpt-4", " streaming"),
        MockChunk("chatcmpl-2", "gpt-4", " works!"),
        MockChunk("chatcmpl-2", "gpt-4", None, finish_reason="stop", usage=MockUsage(20, 10, 30))
    ]
    
    raw_stream = MockAsyncStream(chunks)
    wrapper = NeatlogsAsyncStreamWrapper(raw_stream, span, {"model": "gpt-4"})
    
    # Test attribute delegation
    assert wrapper.closed is False
    await wrapper.close()
    assert wrapper.closed is True
    
    # Reset stream for reading
    raw_stream.index = 0
    
    # Consume async stream
    collected = []
    async for chunk in wrapper:
        collected.append(chunk)
        
    assert len(collected) == 4
    assert span.completion == "Asynchronous streaming works!"
    assert span.prompt_tokens == 20
    assert span.completion_tokens == 10
    assert span.total_tokens == 30
    
    # Ensure end_llm_span is called exactly once
    tracker.end_llm_span.assert_called_once_with(span, success=True)
    
    core._global_tracker = None

@pytest.mark.asyncio
async def test_async_stream_wrapper_context_manager():
    # Setup
    span = MagicMock(spec=LLMSpan)
    span.prompt_tokens = 0
    span.completion_tokens = 0
    span.total_tokens = 0
    span.model = "gpt-4"
    span.completion = ""
    
    tracker = MagicMock(spec=LLMTracker)
    
    from neatlogs import core
    core._global_tracker = tracker

    chunks = [
        MockChunk("chatcmpl-3", "gpt-4", "With context manager"),
        MockChunk("chatcmpl-3", "gpt-4", None, finish_reason="stop", usage=MockUsage(15, 3, 18))
    ]
    
    raw_stream = MockAsyncStream(chunks)
    
    async with NeatlogsAsyncStreamWrapper(raw_stream, span, {"model": "gpt-4"}) as stream:
        assert stream.closed is False
        collected = []
        async for chunk in stream:
            collected.append(chunk)
            
    assert len(collected) == 2
    assert span.completion == "With context manager"
    assert span.prompt_tokens == 15
    assert span.completion_tokens == 3
    assert span.total_tokens == 18
    
    # Verify double finalization guard: should still be called EXACTLY once
    tracker.end_llm_span.assert_called_once_with(span, success=True)
    
    core._global_tracker = None

@pytest.mark.asyncio
async def test_async_stream_wrapper_exceptions():
    # Setup
    span = MagicMock(spec=LLMSpan)
    tracker = MagicMock(spec=LLMTracker)
    
    from neatlogs import core
    core._global_tracker = tracker

    # Stream that throws an error mid-way
    class ExceptionStream:
        def __aiter__(self):
            return self
        async def __anext__(self):
            raise ValueError("Stream connection lost")

    raw_stream = ExceptionStream()
    wrapper = NeatlogsAsyncStreamWrapper(raw_stream, span, {"model": "gpt-4"})
    
    with pytest.raises(ValueError) as exc:
        async for _ in wrapper:
            pass
            
    assert str(exc.value) == "Stream connection lost"
    tracker.end_llm_span.assert_called_once_with(span, success=False, error=exc.value)
    
    core._global_tracker = None

# --- Integration and Method Routing Tests ---

@pytest.mark.asyncio
async def test_base_event_handler_routing_and_awaiting():
    # Verify wrap_method delegates async methods to wrap_async_method and awaits async stream wrapping.
    tracker = MagicMock(spec=LLMTracker)
    handler = OpenAIHandler(tracker)
    
    # 1. Test Sync Method
    def dummy_sync_method(*args, **kwargs):
        return "sync response"
        
    wrapped_sync = handler.wrap_method(dummy_sync_method, "openai")
    res_sync = wrapped_sync(model="gpt-4")
    assert res_sync == "sync response"
    
    # 2. Test Async Method
    async def dummy_async_method(*args, **kwargs):
        return "async response"
        
    wrapped_async = handler.wrap_method(dummy_async_method, "openai")
    res_async = await wrapped_async(model="gpt-4")
    assert res_async == "async response"
    
    # 3. Test Async Streaming Method Awaiting
    async def dummy_async_stream_method(*args, **kwargs):
        return MockAsyncStream([MockChunk("id", "gpt-4", "chunk")])
        
    wrapped_async_stream = handler.wrap_method(dummy_async_stream_method, "openai")
    
    # Call the wrapped method with stream=True
    # Inside base.py:
    # `return await self.wrap_async_stream_method(original_method, provider)(*args, **kwargs)`
    # This should return a NeatlogsAsyncStreamWrapper directly, not a coroutine.
    stream_wrapper = await wrapped_async_stream(model="gpt-4", stream=True)
    
    assert isinstance(stream_wrapper, NeatlogsAsyncStreamWrapper)
    
    # Consume it
    chunks = []
    async for chunk in stream_wrapper:
        chunks.append(chunk)
        
    assert len(chunks) == 1
    assert chunks[0].choices[0].delta.content == "chunk"
