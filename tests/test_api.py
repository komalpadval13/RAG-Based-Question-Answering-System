import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "1.0.0"}

# Note: More comprehensive tests for /upload and /query would require mocking
# the LLM and VectorStore to avoid long runtimes during tests.
