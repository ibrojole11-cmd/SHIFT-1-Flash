from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.concurrency import run_in_threadpool

from backend.schemas import ConversationCreate, ConversationRename, GenerateRequest, GenerationSettingsUpdate, MessageCreate
from backend.storage import ChatStore
from inference import GenerationSettings, InferenceEngine


logging.basicConfig(level=os.getenv("SHIFT1_LOG_LEVEL", "INFO"))
logger = logging.getLogger("shift1.api")
data_dir = Path(os.getenv("SHIFT1_DATA_DIR", "./data")).expanduser()
store = ChatStore(os.getenv("SHIFT1_CHAT_DB", str(data_dir / "conversations.sqlite3")))
engine = InferenceEngine(
    os.getenv("SHIFT1_CHECKPOINT"), os.getenv("SHIFT1_TOKENIZER"),
)
generation_lock = threading.Lock()
auth_scheme = HTTPBearer(auto_error=False)

app = FastAPI(title="SHIFT-1-Flash API", version="0.1.0")
origins = [item.strip() for item in os.getenv("SHIFT1_CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",") if item.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                   allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
                   allow_headers=["Authorization", "Content-Type"])


def require_api_key(credentials: HTTPAuthorizationCredentials | None = Depends(auth_scheme)):
    expected = os.getenv("SHIFT1_API_KEY")
    if not expected:
        return
    if credentials is None or credentials.credentials != expected:
        raise HTTPException(status_code=401, detail="valid bearer token required")


def _settings(request: GenerateRequest | None = None) -> GenerationSettings:
    saved = store.get_setting("generation", {})
    values = {
        "temperature": getattr(request, "temperature", saved.get("temperature", 0.8)),
        "top_p": getattr(request, "top_p", saved.get("top_p", 0.9)),
        "top_k": getattr(request, "top_k", saved.get("top_k", 50)),
        "repetition_penalty": getattr(request, "repetition_penalty", saved.get("repetition_penalty", 1.05)),
        "max_new_tokens": getattr(request, "max_new_tokens", saved.get("max_new_tokens", 256)),
        "stop_sequences": getattr(request, "stop_sequences", saved.get("stop_sequences", [])),
    }
    return GenerationSettings(**values)


def _ensure_model() -> None:
    if not engine.available:
        raise HTTPException(status_code=503, detail={
            "error": "model_unavailable",
            "message": "No SHIFT-1-Flash checkpoint is loaded. Set SHIFT1_CHECKPOINT to a trained local checkpoint and load it.",
            "model": engine.status(),
        })


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    logger.info("%s %s %s request_id=%s", request.method, request.url.path, response.status_code, request_id)
    return response


@app.get("/health")
async def health():
    return {"status": "ok", "model_available": engine.available}


@app.get("/model", dependencies=[Depends(require_api_key)])
@app.get("/model/info", dependencies=[Depends(require_api_key)])
async def model_info():
    return engine.model_info()


@app.post("/model/load", dependencies=[Depends(require_api_key)])
async def load_model():
    try:
        return await run_in_threadpool(engine.load)
    except Exception as exc:
        engine.error = str(exc)
        raise HTTPException(status_code=503, detail={"error": "model_load_failed", "message": str(exc)}) from exc


@app.post("/generate", dependencies=[Depends(require_api_key)])
async def generate(body: GenerateRequest):
    _ensure_model()
    settings = _settings(body)
    try:
        assert engine.model is not None
        settings.validate(engine.model.config.vocab_size, engine.model.config.max_seq_len)
        with generation_lock:
            text = await run_in_threadpool(engine.generate, body.prompt, settings)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("generation failed")
        raise HTTPException(status_code=500, detail="generation failed") from exc
    return {"text": text, "model": "SHIFT-1-Flash", "training_step": engine.metadata.get("step")}


def _sse_response(prompt: str, settings: GenerationSettings, conversation_id: str | None = None):
    assert engine.model is not None and engine.tokenizer is not None
    try:
        settings.validate(engine.model.config.vocab_size, engine.model.config.max_seq_len)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    def events():
        accumulated = ""
        try:
            with generation_lock:
                for delta in engine.stream(prompt, settings):
                    accumulated += delta
                    payload = json.dumps({"delta": delta, "text": accumulated}, ensure_ascii=False)
                    yield f"data: {payload}\n\n"
            if conversation_id:
                store.add_message(conversation_id, "assistant", accumulated)
            yield "data: [DONE]\n\n"
        except GeneratorExit:
            raise
        except Exception:
            logger.exception("streaming generation failed")
            yield "event: error\ndata: {\"error\":\"generation_failed\"}\n\n"
        finally:
            if conversation_id and accumulated:
                current = store.get_conversation(conversation_id)
                if current and (not current["messages"] or current["messages"][-1]["role"] != "assistant"):
                    store.add_message(conversation_id, "assistant", accumulated)
    return StreamingResponse(events(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no",
    })


@app.post("/generate/stream", dependencies=[Depends(require_api_key)])
async def generate_stream(body: GenerateRequest):
    _ensure_model()
    return _sse_response(body.prompt, _settings(body))


@app.get("/tokenizer", dependencies=[Depends(require_api_key)])
async def tokenizer_info():
    if engine.tokenizer is None:
        return {"available": False, "message": "Load a local SHIFT-1 checkpoint and tokenizer."}
    return {"available": True, "vocab_size": engine.tokenizer.vocab_size,
            "special_tokens": engine.tokenizer.special_tokens, "type": "UTF-8 byte-level BPE"}


@app.get("/training/status", dependencies=[Depends(require_api_key)])
async def training_status():
    metrics_path = Path(os.getenv("SHIFT1_METRICS", str((engine.checkpoint_path.parent if engine.checkpoint_path else Path(".")) / "training_metrics.jsonl")))
    latest = None
    if metrics_path.is_file():
        try:
            for line in metrics_path.read_text(encoding="utf-8").splitlines()[-50:]:
                if line.strip():
                    latest = json.loads(line)
        except (OSError, json.JSONDecodeError):
            logger.exception("could not read training metrics")
    return {"checkpoint": engine.status(), "latest_metrics": latest, "metrics_path": str(metrics_path)}


@app.get("/evaluation/results", dependencies=[Depends(require_api_key)])
async def evaluation_results():
    path = Path(os.getenv("SHIFT1_EVALUATION_RESULTS", "./evaluation/results.json"))
    if not path.is_file():
        return {"available": False, "results": None, "message": "No measured evaluation results are available yet."}
    return {"available": True, "results": json.loads(path.read_text(encoding="utf-8"))}


@app.get("/settings", dependencies=[Depends(require_api_key)])
async def get_settings():
    return store.get_setting("generation", asdict(GenerationSettings()))


@app.patch("/settings", dependencies=[Depends(require_api_key)])
async def update_settings(body: GenerationSettingsUpdate):
    current = store.get_setting("generation", asdict(GenerationSettings()))
    values = {key: value for key, value in body.model_dump(exclude_unset=True).items() if value is not None}
    current.update(values)
    settings = GenerationSettings(**current)
    if engine.model is not None:
        try:
            settings.validate(engine.model.config.vocab_size, engine.model.config.max_seq_len)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    store.set_setting("generation", current)
    return current


@app.get("/conversations", dependencies=[Depends(require_api_key)])
async def conversations():
    return store.list_conversations()


@app.post("/conversations", dependencies=[Depends(require_api_key)])
async def create_conversation(body: ConversationCreate):
    return store.create_conversation(body.title)


@app.get("/conversations/{conversation_id}", dependencies=[Depends(require_api_key)])
async def get_conversation(conversation_id: str):
    result = store.get_conversation(conversation_id)
    if result is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    return result


@app.patch("/conversations/{conversation_id}", dependencies=[Depends(require_api_key)])
async def rename_conversation(conversation_id: str, body: ConversationRename):
    result = store.rename_conversation(conversation_id, body.title)
    if result is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    return result


@app.delete("/conversations/{conversation_id}", status_code=204, dependencies=[Depends(require_api_key)])
async def delete_conversation(conversation_id: str):
    if not store.delete_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="conversation not found")
    return Response(status_code=204)


@app.post("/conversations/{conversation_id}/messages/stream", dependencies=[Depends(require_api_key)])
async def conversation_message_stream(conversation_id: str, body: MessageCreate):
    _ensure_model()
    conversation = store.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    user_message = store.add_message(conversation_id, "user", body.prompt)
    assert user_message is not None
    context = conversation["messages"][-18:] + [user_message]
    lines = ["<|system|>\nYou are SHIFT-1-Flash. Answer accurately and say when you do not know."]
    lines.extend(f"<|{message['role']}|>\n{message['content']}" for message in context)
    lines.append("<|assistant|>\n")
    return _sse_response("\n".join(lines), _settings(body), conversation_id)


@app.post("/conversations/{conversation_id}/regenerate/stream", dependencies=[Depends(require_api_key)])
async def regenerate_conversation_message(conversation_id: str):
    _ensure_model()
    conversation = store.delete_last_assistant(conversation_id)
    if conversation is None:
        if store.get_conversation(conversation_id) is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        raise HTTPException(status_code=409, detail="there is no assistant response to regenerate")
    if not conversation["messages"] or conversation["messages"][-1]["role"] != "user":
        raise HTTPException(status_code=409, detail="the last turn has no user message")
    lines = ["<|system|>\nYou are SHIFT-1-Flash. Answer accurately and say when you do not know."]
    lines.extend(f"<|{message['role']}|>\n{message['content']}" for message in conversation["messages"][-19:])
    lines.append("<|assistant|>\n")
    return _sse_response("\n".join(lines), _settings(None), conversation_id)


FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"


@app.get("/", include_in_schema=False)
async def frontend_index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
