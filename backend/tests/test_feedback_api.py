"""
Unit test for Chat Feedback API:
Verifies POST /api/feedback and GET /api/feedback/stats.
"""

import sys
import json
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_submit_chat_feedback(client):
    # 1. Submit Like feedback
    res = client.post("/api/feedback", json={
        "message_id": "test-msg-101",
        "rating": "like",
        "question": "What is the average time in hospital?",
        "reply": "Average stay is 4.3 days.",
        "route": "analytics",
        "active_file": "admissions.csv"
    })
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "success"
    assert data["rating"] == "like"

    # 2. Submit Dislike feedback
    res_dislike = client.post("/api/feedback", json={
        "message_id": "test-msg-102",
        "rating": "dislike",
        "question": "Explain protocol",
        "reply": "Not found.",
        "route": "knowledge_base",
        "active_file": "admissions.csv"
    })
    assert res_dislike.status_code == 200
    data_dislike = res_dislike.get_json()
    assert data_dislike["status"] == "success"
    assert data_dislike["rating"] == "dislike"

    # 3. Check stats endpoint
    res_stats = client.get("/api/feedback/stats")
    assert res_stats.status_code == 200
    stats = res_stats.get_json()
    assert stats["total"] >= 2
    assert stats["likes"] >= 1
    assert stats["dislikes"] >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
