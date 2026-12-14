import json
import urllib.error
import urllib.request

from services.prompt_templates import NOT_FOUND_RESPONSE


class LLMService:
    def __init__(self, base_url, primary_model, fallback_model, timeout=60):
        self.base_url = base_url.rstrip("/")
        self.models = list(dict.fromkeys([primary_model, fallback_model]))
        self.timeout = timeout

    def health(self):
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=1.0) as response:
                payload = json.loads(response.read().decode("utf-8"))
            available = [item.get("name") for item in payload.get("models", [])]
            return {"available": True, "models": available}
        except (OSError, urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
            return {"available": False, "models": []}

    def generate(self, prompt):
        for model in self._candidate_models():
            try:
                payload = self._request(model, prompt, stream=False)
                answer = str(payload.get("response", "")).strip()
                if answer:
                    return answer, model
            except (OSError, urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
                continue
        return NOT_FOUND_RESPONSE, None

    def stream(self, prompt):
        for model in self._candidate_models():
            try:
                request_object = self._build_request(model, prompt, stream=True)
                with urllib.request.urlopen(request_object, timeout=self.timeout) as response:
                    emitted = False
                    for line in response:
                        if not line.strip():
                            continue
                        payload = json.loads(line.decode("utf-8"))
                        token = str(payload.get("response", ""))
                        if token:
                            emitted = True
                            yield {"token": token, "model": model}
                        if payload.get("done"):
                            return
                    if emitted:
                        return
            except (OSError, urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
                continue
        yield {"token": NOT_FOUND_RESPONSE, "model": None}

    def _candidate_models(self):
        health = self.health()
        if not health["available"]:
            return self.models
        available = set(health["models"])
        installed = [model for model in self.models if model in available]
        return installed or self.models

    def _request(self, model, prompt, stream=False):
        request_object = self._build_request(model, prompt, stream)
        with urllib.request.urlopen(request_object, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _build_request(self, model, prompt, stream):
        body = json.dumps({
            "model": model,
            "prompt": prompt,
            "stream": stream,
            "think": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 512,
            },
        }).encode("utf-8")
        return urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
