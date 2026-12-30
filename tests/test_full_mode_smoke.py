"""Real full-mode startup on a tiny synthetic index; not a corpus benchmark."""
import json

import numpy as np
from fastapi.testclient import TestClient

from app.config import CONFIG
from app.main import app
from app.retrieval.embeddings import Embedder
from ingestion.chunk import Chunk


def test_full_mode_index_startup_and_cited_answer(monkeypatch, tmp_path):
    # No secrets/provider calls even if this machine has credentials configured.
    monkeypatch.setenv("MANDO_MODE", "full")
    monkeypatch.setattr(CONFIG, "index_dir", str(tmp_path))
    for attr in ("sarvam_api_key", "llm_api_key", "elevenlabs_api_key",
                 "external_llm_api_key"):
        monkeypatch.setattr(CONFIG, attr, None)
    text = "A corporation is a legal entity with the ability to own property and enter into contracts."
    chunk = Chunk("fixture-1", text, text, "passage", "fixed", 1, 0,
                  "en", True, "fixture-parent")
    embedder = Embedder("e5-small")
    np.save(tmp_path / "dense.npy", embedder.encode_passages([text]))
    (tmp_path / "chunks.jsonl").write_text(json.dumps(chunk.as_dict())+"\n", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "model": "e5-small", "dim": 384, "n_chunks": 1}), encoding="utf-8")
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        data = client.post("/api/text/query", json={
            "query": "What is a corporation?", "language": "en"}).json()
        assert not data["guardrail"]["refused"], data
        assert data["guardrail"]["grounded"] and data["answer_origin"] == "corpus"
        assert data["sources"] and "corporation" in data["answer"].lower()

