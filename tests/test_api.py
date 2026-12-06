import os
from pathlib import Path
import tempfile
import uuid

os.environ.setdefault("SHIFT1_CHAT_DB", str(Path(tempfile.gettempdir()) / f"shift1-tests-{uuid.uuid4().hex}.sqlite3"))

from fastapi.testclient import TestClient

from backend.app import app, engine, store


def test_health_and_model_unavailable_is_explicit():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok", "model_available": False}
    result = client.post("/generate", json={"prompt": "hello"})
    assert result.status_code == 503
    assert result.json()["detail"]["error"] == "model_unavailable"
    assert engine.available is False


def test_conversations_are_persistent_and_isolated():
    client = TestClient(app)
    first = client.post("/conversations", json={"title": "First"}).json()
    second = client.post("/conversations", json={"title": "Second"}).json()
    store.add_message(first["id"], "user", "private to first")
    fetched_first = client.get(f"/conversations/{first['id']}").json()
    fetched_second = client.get(f"/conversations/{second['id']}").json()
    assert fetched_first["messages"][0]["content"] == "private to first"
    assert fetched_second["messages"] == []
    assert client.delete(f"/conversations/{first['id']}").status_code == 204


def test_frontend_is_served_from_local_backend():
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "SHIFT-1-Flash" in response.text
