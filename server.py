"""
Local HTTP wrapper so n8n can call the research agent.

Run (in its own terminal, venv active):
    python server.py
Then n8n's HTTP Request node posts one app per call to http://127.0.0.1:8000/research

Quick test from PowerShell:
    Invoke-RestMethod http://127.0.0.1:8000/health
"""
import json
import os
import sys
import threading
import time

from flask import Flask, jsonify, request

import research_agent as ra

if not os.getenv("TAVILY_API_KEY") or not ra.llm_chain():
    sys.exit("Missing keys. Put TAVILY_API_KEY and MISTRAL_API_KEY (and/or GEMINI_API_KEY) in the .env file in this folder.")

from tavily import TavilyClient

tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
gemini = None
if os.getenv("GEMINI_API_KEY"):
    from google import genai
    gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MIN_SECONDS_PER_APP = float(os.getenv("MIN_SECONDS_PER_APP", "4"))  # keeps Gemini free-tier rate limits happy
RESULTS_FILE = ra.OUT / "raw.json"
_lock = threading.Lock()

app = Flask(__name__)


def save(rec: dict) -> None:
    """Merge one record into results/raw.json (keyed by id)."""
    with _lock:
        existing = {}
        if RESULTS_FILE.exists():
            existing = {r["id"]: r for r in json.loads(RESULTS_FILE.read_text(encoding="utf-8"))}
        existing[rec["id"]] = rec
        RESULTS_FILE.write_text(
            json.dumps(sorted(existing.values(), key=lambda r: r["id"]), indent=2), encoding="utf-8"
        )


@app.get("/health")
def health():
    return jsonify({"ok": True, "llm_chain": [f"{p}/{m}" for p, m in ra.llm_chain()]})


@app.post("/research")
def research():
    payload = request.get_json(force=True, silent=True) or {}
    missing = [k for k in ("id", "name", "category", "hint") if k not in payload]
    if missing:
        return jsonify({"error": f"missing fields: {missing}"}), 400
    payload["id"] = int(payload["id"])
    started = time.time()
    print(f"[research] {payload['id']} {payload['name']}", flush=True)
    rec = ra.research_app(payload, tavily, gemini, refresh=bool(payload.get("refresh")))
    save(rec)
    elapsed = time.time() - started
    if elapsed < MIN_SECONDS_PER_APP:
        time.sleep(MIN_SECONDS_PER_APP - elapsed)
    print(f"[done] {payload['name']}  access={rec.get('access_model')}  grounded={rec.get('grounded_ratio')}  "
          f"llm={rec.get('llm_provider')}/{rec.get('llm_model')}  needs_human={rec.get('needs_human')}", flush=True)
    return jsonify(rec)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, threaded=False)