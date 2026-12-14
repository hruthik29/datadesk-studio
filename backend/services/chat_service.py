import os
import json
import urllib.error
import urllib.request
def generate_with_ollama(question, rag_context):
    """
    Generate a response using Ollama.

    Args:
        question (str): The user's question.
        rag_context (str): The context provided by RAG.

    Returns:
        str: The generated response."""
    if os.environ.get("DATADESK_USE_OLLAMA", "").lower() not in {"1", "true", "yes"}:
        return None

    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=0.25):
            pass
    except (OSError, urllib.error.URLError, urllib.error.HTTPError):
        return None

    model_candidates = [
        os.environ.get("DATADESK_OLLAMA_MODEL", "qwen3.5:4b"),
        "llama3.2",
    ]
    generation_timeout = float(os.environ.get("DATADESK_OLLAMA_TIMEOUT", "20"))
    prompt = (
        "You are DataDesk's AI assistant for a classroom data systems demo. "
        "Answer using only the provided context. If the context is insufficient, say what data is missing. "
        "Keep answers clear, concise, and grounded in the dataset.\n\n"
        f"{rag_context}\n\n"
        f"User question: {question}"
    )

    for model in dict.fromkeys(model_candidates):
        try:
            body = json.dumps({
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.2},
            }).encode("utf-8")
            request_obj = urllib.request.Request(
                f"{base_url}/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request_obj, timeout=generation_timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            answer = str(payload.get("response", "")).strip()
            if answer:
                return f"{answer}\n\n_Local LLM: {model}. Context source: DataDesk RAG pipeline._"
        except (OSError, urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
            continue

    return None