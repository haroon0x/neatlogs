"""
Neatlogs stream wrapper implementation.
"""

import time
import logging
from typing import Any, Iterator

from .core import LLMSpan


class NeatlogsStreamWrapper:
    """Wrapper for streaming responses."""

    def __init__(self, stream: Any, span: LLMSpan, request_kwargs: dict, context_token: Any = None):
        self._stream = stream
        self._span = span
        self._request_kwargs = request_kwargs
        self._context_token = context_token
        self._start_time = time.time()
        self._first_token_time = None
        self._chunk_count = 0
        self._content_chunks = []
        self._finish_reason = None
        self._model = None
        self._response_id = None
        self._usage = None
        self._tool_calls = {}
        self._finalized = False

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        try:
            chunk = next(self._stream)
            self._process_chunk(chunk)
            return chunk
        except StopIteration:
            self._finalize_stream()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._finalize_stream()
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def _process_chunk(self, chunk: Any) -> None:
        self._chunk_count += 1
        if self._first_token_time is None and hasattr(chunk, 'choices') and chunk.choices:
            if any(choice.delta.content for choice in chunk.choices if hasattr(choice.delta, 'content')):
                self._first_token_time = time.time()

        if hasattr(chunk, 'id') and chunk.id and not self._response_id:
            self._response_id = chunk.id

        if hasattr(chunk, 'model') and chunk.model and not self._model:
            self._model = chunk.model

        if hasattr(chunk, 'usage') and chunk.usage:
            self._usage = chunk.usage

        if hasattr(chunk, 'choices') and chunk.choices:
            for choice in chunk.choices:
                if hasattr(choice, 'delta') and choice.delta:
                    if hasattr(choice.delta, 'content') and choice.delta.content:
                        self._content_chunks.append(choice.delta.content)
                    if hasattr(choice.delta, 'tool_calls') and choice.delta.tool_calls:
                        for tool_call in choice.delta.tool_calls:
                            idx = tool_call.index
                            if idx not in self._tool_calls:
                                self._tool_calls[idx] = {
                                    "id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                            if tool_call.id:
                                self._tool_calls[idx]['id'] = tool_call.id
                            if tool_call.function:
                                if tool_call.function.name:
                                    self._tool_calls[idx]['function']['name'] = tool_call.function.name
                                if tool_call.function.arguments:
                                    self._tool_calls[idx]['function']['arguments'] += tool_call.function.arguments
                if hasattr(choice, 'finish_reason') and choice.finish_reason:
                    self._finish_reason = choice.finish_reason

    def _finalize_stream(self) -> None:
        if self._finalized:
            return
        self._finalized = True

        from .core import current_span_id_context, get_tracker
        full_content = "".join(self._content_chunks)
        self._span.completion = full_content
        
        if self._usage:
            self._span.prompt_tokens = getattr(self._usage, 'prompt_tokens', 0)
            self._span.completion_tokens = getattr(self._usage, 'completion_tokens', 0)
            self._span.total_tokens = getattr(self._usage, 'total_tokens', 0) or (self._span.prompt_tokens + self._span.completion_tokens)
        else:
            self._span.completion_tokens = len(full_content.split())
            self._span.total_tokens = self._span.prompt_tokens + self._span.completion_tokens

        from .token_counting import estimate_cost
        self._span.cost = estimate_cost(
            self._span.model or "unknown", 
            self._span.prompt_tokens, 
            self._span.completion_tokens
        )

        if self._context_token:
            current_span_id_context.reset(self._context_token)
            
        tracker = get_tracker()
        if tracker:
            tracker.end_llm_span(self._span, success=True)
        else:
            self._span.end(success=True)


class NeatlogsAsyncStreamWrapper:
    """Asynchronous wrapper for tracking and recording LLM streaming telemetry."""

    def __init__(self, async_stream: Any, span: LLMSpan, request_kwargs: dict, context_token: Any = None):
        self._async_stream = async_stream
        self._span = span
        self._request_kwargs = request_kwargs
        self._context_token = context_token
        self._start_time = time.time()
        self._first_token_time = None
        self._chunk_count = 0
        self._content_chunks = []
        self._finish_reason = None
        self._model = None
        self._response_id = None
        self._usage = None
        self._tool_calls = {}
        self._finalized = False

    def __aiter__(self):
        return self

    async def __anext__(self) -> Any:
        from .core import current_span_id_context, get_tracker
        try:
            chunk = await self._async_stream.__anext__()
            self._process_chunk(chunk)
            return chunk
        except StopAsyncIteration:
            await self._finalize_stream()
            raise
        except Exception as e:
            if self._context_token:
                current_span_id_context.reset(self._context_token)
            tracker = get_tracker()
            if tracker:
                tracker.end_llm_span(self._span, success=False, error=e)
            else:
                self._span.end(success=False, error=e)
            raise

    async def __aenter__(self):
        if hasattr(self._async_stream, '__aenter__'):
            await self._async_stream.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if hasattr(self._async_stream, '__aexit__'):
            await self._async_stream.__aexit__(exc_type, exc_val, exc_tb)
        await self._finalize_stream()
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._async_stream, name)

    def _process_chunk(self, chunk: Any) -> None:
        self._chunk_count += 1
        if self._first_token_time is None and hasattr(chunk, 'choices') and chunk.choices:
            if any(choice.delta.content for choice in chunk.choices if hasattr(choice.delta, 'content')):
                self._first_token_time = time.time()

        if hasattr(chunk, 'id') and chunk.id and not self._response_id:
            self._response_id = chunk.id

        if hasattr(chunk, 'model') and chunk.model and not self._model:
            self._model = chunk.model

        if hasattr(chunk, 'usage') and chunk.usage:
            self._usage = chunk.usage

        if hasattr(chunk, 'choices') and chunk.choices:
            for choice in chunk.choices:
                if hasattr(choice, 'delta') and choice.delta:
                    if hasattr(choice.delta, 'content') and choice.delta.content:
                        self._content_chunks.append(choice.delta.content)
                    if hasattr(choice.delta, 'tool_calls') and choice.delta.tool_calls:
                        for tool_call in choice.delta.tool_calls:
                            idx = tool_call.index
                            if idx not in self._tool_calls:
                                self._tool_calls[idx] = {
                                    "id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                            if tool_call.id:
                                self._tool_calls[idx]['id'] = tool_call.id
                            if tool_call.function:
                                if tool_call.function.name:
                                    self._tool_calls[idx]['function']['name'] = tool_call.function.name
                                if tool_call.function.arguments:
                                    self._tool_calls[idx]['function']['arguments'] += tool_call.function.arguments
                if hasattr(choice, 'finish_reason') and choice.finish_reason:
                    self._finish_reason = choice.finish_reason

    async def _finalize_stream(self) -> None:
        if self._finalized:
            return
        self._finalized = True

        from .core import current_span_id_context, get_tracker
        try:
            full_content = "".join(self._content_chunks)
            self._span.completion = full_content
            
            if self._usage:
                self._span.prompt_tokens = getattr(self._usage, 'prompt_tokens', 0)
                self._span.completion_tokens = getattr(self._usage, 'completion_tokens', 0)
                self._span.total_tokens = getattr(self._usage, 'total_tokens', 0) or (self._span.prompt_tokens + self._span.completion_tokens)
            else:
                self._span.completion_tokens = len(full_content.split())
                self._span.total_tokens = self._span.prompt_tokens + self._span.completion_tokens
                
            from .token_counting import estimate_cost
            self._span.cost = estimate_cost(
                self._span.model or "unknown", 
                self._span.prompt_tokens, 
                self._span.completion_tokens
            )
            
            if self._context_token:
                current_span_id_context.reset(self._context_token)
            
            tracker = get_tracker()
            if tracker:
                tracker.end_llm_span(self._span, success=True)
            else:
                self._span.end(success=True)
        except Exception as e:
            logging.warning(f"Failed to finalize async stream span: {e}")
