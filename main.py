"""
MLX-LM OpenAI API Compatible Server
A FastAPI server providing OpenAI-compatible endpoints for MLX language models on Apple Silicon
"""

import os
import time
import uuid
from typing import List, Optional, Union, AsyncIterator
from datetime import datetime
import json
import asyncio

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import uvicorn
import mlx.core as mx
from mlx_lm import load, generate, stream_generate


# Pydantic models for OpenAI API compatibility
class Message(BaseModel):
    role: str
    content: str


class CompletionRequest(BaseModel):
    model: str
    prompt: Union[str, List[str]]
    max_tokens: Optional[int] = 100
    temperature: Optional[float] = 0.8
    top_p: Optional[float] = 0.95
    n: Optional[int] = 1
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = 0.0
    frequency_penalty: Optional[float] = 0.0
    best_of: Optional[int] = 1
    logit_bias: Optional[dict] = None
    user: Optional[str] = None
    echo: Optional[bool] = False


class CompletionChoice(BaseModel):
    text: str
    index: int
    logprobs: Optional[dict] = None
    finish_reason: Optional[str] = None


class CompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{uuid.uuid4()}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionChoice]
    usage: CompletionUsage
    system_fingerprint: Optional[str] = None


class Model(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "mlx"
    permission: list = []
    root: str
    parent: Optional[str] = None


class ModelsResponse(BaseModel):
    object: str = "list"
    data: List[Model]


# Global variables for model management
app = FastAPI(title="MLX-LM OpenAI Compatible API Server")
model = None
tokenizer = None
model_id = None

# Add CORS middleware for browser compatibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_model(model_name: str):
    """Load an MLX model and tokenizer"""
    global model, tokenizer, model_id
    try:
        print(f"Loading model: {model_name}")
        model, tokenizer = load(model_name)
        model_id = model_name
        print(f"Model {model_name} loaded successfully")
        return True
    except Exception as e:
        print(f"Error loading model {model_name}: {str(e)}")
        return False


def count_tokens(text: str) -> int:
    """Approximate token count (simple estimation)"""
    if tokenizer:
        return len(tokenizer.encode(text))
    # Fallback to approximate calculation
    return len(text.split()) * 4 // 3


@app.on_event("startup")
async def startup_event():
    """Load model on startup if MODEL_ID environment variable is set"""
    model_name = os.environ.get("MODEL_ID", "mlx-community/Llama-3.2-3B-Instruct-4bit")
    if not load_model(model_name):
        print(f"Warning: Failed to load default model {model_name}")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "MLX-LM OpenAI Compatible API Server",
        "endpoints": {"models": "/v1/models", "completions": "/v1/completions"},
        "current_model": model_id,
    }


@app.get("/v1/models", response_model=ModelsResponse)
async def list_models():
    """List available models (OpenAI compatible)"""
    if model_id is None:
        return ModelsResponse(data=[])

    return ModelsResponse(
        data=[Model(id=model_id, created=int(time.time()), root=model_id, parent=None)]
    )


async def generate_stream(
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stop: Optional[Union[str, List[str]]] = None,
) -> AsyncIterator[str]:
    """Generate streaming response"""
    try:
        completion_id = f"cmpl-{uuid.uuid4()}"
        created = int(time.time())

        # Generate tokens using stream_generate
        generated_text = ""
        for response in stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            temp=temperature,
            top_p=top_p,
        ):
            # Get the new text (difference from previous)
            new_text = response.text[len(generated_text) :]
            generated_text = response.text

            # Check for stop sequences
            if stop:
                stop_list = [stop] if isinstance(stop, str) else stop
                for stop_seq in stop_list:
                    if stop_seq in new_text:
                        new_text = new_text.split(stop_seq)[0]
                        # Send final chunk
                        if new_text:
                            chunk = {
                                "id": completion_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_id,
                                "choices": [
                                    {
                                        "text": new_text,
                                        "index": 0,
                                        "logprobs": None,
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                        # Send stop chunk
                        stop_chunk = {
                            "id": completion_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "text": "",
                                    "index": 0,
                                    "logprobs": None,
                                    "finish_reason": "stop",
                                }
                            ],
                        }
                        yield f"data: {json.dumps(stop_chunk)}\n\n"
                        yield "data: [DONE]\n\n"
                        return

            # Send chunk
            if new_text:
                chunk = {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "text": new_text,
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                await asyncio.sleep(0)  # Allow other tasks to run

        # Send final chunk with finish_reason
        final_chunk = {
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": model_id,
            "choices": [
                {"text": "", "index": 0, "logprobs": None, "finish_reason": "length"}
            ],
        }
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    except Exception as e:
        error_chunk = {
            "error": {
                "message": str(e),
                "type": "generation_error",
                "param": None,
                "code": None,
            }
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"


@app.post("/v1/completions", response_model=Union[CompletionResponse, None])
async def create_completion(request: CompletionRequest):
    """Create a completion (OpenAI compatible)"""

    # Check if model is loaded
    if model is None or tokenizer is None:
        # Try to load the requested model
        if not load_model(request.model):
            raise HTTPException(
                status_code=404,
                detail=f"Model {request.model} not found or could not be loaded",
            )

    # Validate model matches if already loaded
    if request.model != model_id:
        # Try to load the requested model
        if not load_model(request.model):
            raise HTTPException(
                status_code=404,
                detail=f"Model {request.model} not found. Currently loaded: {model_id}",
            )

    # Handle prompt (can be string or list of strings)
    if isinstance(request.prompt, list):
        # For multiple prompts, we'll process the first one
        # Full batch processing would require more complex handling
        prompt = request.prompt[0] if request.prompt else ""
    else:
        prompt = request.prompt

    # Add echo support
    original_prompt = prompt if request.echo else ""

    # Handle streaming response
    if request.stream:
        return StreamingResponse(
            generate_stream(
                prompt=prompt,
                max_tokens=request.max_tokens or 100,
                temperature=request.temperature or 0.8,
                top_p=request.top_p or 0.95,
                stop=request.stop,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming response
    try:
        # Generate completion
        generated_text = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=request.max_tokens or 100,
            temp=request.temperature or 0.8,
            top_p=request.top_p or 0.95,
            verbose=False,
        )

        # Handle stop sequences
        if request.stop:
            stop_list = (
                [request.stop] if isinstance(request.stop, str) else request.stop
            )
            for stop_seq in stop_list:
                if stop_seq in generated_text:
                    generated_text = generated_text.split(stop_seq)[0]
                    break

        # Add original prompt if echo is enabled
        full_text = original_prompt + generated_text

        # Calculate usage
        prompt_tokens = count_tokens(prompt)
        completion_tokens = count_tokens(generated_text)

        # Create response
        return CompletionResponse(
            model=model_id,
            choices=[
                CompletionChoice(
                    text=full_text,
                    index=0,
                    finish_reason=(
                        "stop"
                        if request.stop
                        and any(
                            s in generated_text
                            for s in (
                                [request.stop]
                                if isinstance(request.stop, str)
                                else request.stop
                            )
                        )
                        else "length"
                    ),
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "current_model": model_id,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MLX-LM OpenAI Compatible API Server")
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("MODEL_ID", "mlx-community/Llama-3.2-3B-Instruct-4bit"),
        help="Model ID to load (e.g., mlx-community/Llama-3.2-3B-Instruct-4bit)",
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0", help="Host to bind the server to"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Port to bind the server to"
    )
    parser.add_argument(
        "--reload", action="store_true", help="Enable auto-reload for development"
    )

    args = parser.parse_args()

    # Set model ID in environment for startup
    os.environ["MODEL_ID"] = args.model

    # Run the server
    uvicorn.run("main:app", host=args.host, port=args.port, reload=args.reload)
