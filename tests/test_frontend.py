from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_frontend_has_streaming_and_safe_markdown_hooks():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    assert "messages/stream" in script
    assert "DOMPurify.sanitize" in script
    assert "Copy code" in script
    assert 'id="stop-generation"' in html
    assert 'id="evaluation-modal"' in html
