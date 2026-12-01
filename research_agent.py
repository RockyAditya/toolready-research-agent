"""
Research agent v1: search -> collect sources -> LLM extraction -> grounding check.

Usage (from this folder, after creating .env from .env.example):
    python research_agent.py --ids 1,2,3      # try 3 apps first
    python research_agent.py --limit 10       # first 10 apps
    python research_agent.py --all            # all 100 apps
    python research_agent.py --ids 5 --refresh   # re-run search for an app
    python research_agent.py --retry-failed   # re-run apps whose record has an error

Outputs:
    cache/<id>.json   the exact source text the LLM saw (reused on re-runs, used for verification)
    results/raw.json  one record per app, merged across runs
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent
CACHE = ROOT / "cache"
OUT = ROOT / "results"
CACHE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-small-2603")  # pinned: "-latest" had 0 requests/min on the free tier
MISTRAL_FALLBACK_MODEL = os.getenv("MISTRAL_FALLBACK_MODEL", "open-mistral-nemo")
MISTRAL_TPM = int(os.getenv("MISTRAL_TPM", "18000"))  # free tier allows 20,000 tokens/min per model; keep a margin
SOURCE_CHAR_BUDGET = int(os.getenv("SOURCE_CHAR_BUDGET", "16000"))  # chars of source text sent per app
MAX_PAGES = 8              # sources sent to the LLM per app
MAX_CHARS_PER_PAGE = 5000  # raw page text kept per source
KEY_FIELDS = ["auth_methods", "access_model", "api_style", "existing_mcp", "buildable_today"]

SCHEMA = """{
  "one_liner": "what the app does, max 20 words",
  "auth_methods": ["OAuth2" | "API key" | "Basic" | "Bearer token" | "JWT" | "other"],
  "auth_notes": "short detail, e.g. scopes, token type, app registration needed",
  "access_model": "self_serve_free" | "self_serve_trial" | "paid_plan_required" | "admin_approval" | "partner_gated" | "contact_sales" | "no_public_api" | "unknown",
  "access_notes": "how a developer gets credentials, and any gate",
  "api_style": ["REST" | "GraphQL" | "SOAP" | "SDK/CLI only" | "none" | "unknown"],
  "api_breadth": "broad" | "moderate" | "narrow" | "unknown",
  "api_docs_url": "official API docs URL or null",
  "existing_mcp": "yes" | "no" | "unknown",
  "mcp_detail": "MCP server name/URL or null",
  "buildable_today": "yes" | "partial" | "no" | "unknown",
  "main_blocker": "short phrase, or null if none",
  "evidence": [{"field": "auth_methods", "url": "one of the source URLs", "quote": "verbatim text copied from that source, max 25 words"}],
  "confidence": "high" | "medium" | "low",
  "missing_info": ["things the sources did not cover"]
}"""

RULES = """You are a research analyst deciding whether an app can become an AI-agent toolkit.
Rules:
1. Use ONLY the sources provided below. Do not use prior knowledge.
2. If the sources do not clearly state something, answer "unknown" (or null). A wrong answer is worse than "unknown".
3. Every claim for auth_methods, access_model, api_style, existing_mcp and buildable_today needs at least one evidence item.
   Each quote must be copied VERBATIM from the source text, and the url must be one of the provided source URLs.
4. Prefer sources marked official_domain_match=true. If a claim is supported only by third-party sources, lower the confidence.
5. access_model: "self_serve_free" only if sources show a developer can get credentials without payment or approval.
   Use "paid_plan_required", "admin_approval", "partner_gated" or "contact_sales" only if the sources say so.
6. buildable_today: "yes" = public API and credentials obtainable self-serve (free or trial);
   "partial" = API exists but with major limits (paid plan, approval for some scopes, narrow coverage);
   "no" = no public API, or partner / contact-sales gated. Put the main reason in main_blocker.
Return ONLY a JSON object with exactly this shape:
"""


# ---------- helpers ----------
def hint_domain(hint: str) -> str:
    m = re.match(r"\s*([a-z0-9.-]+\.[a-z]{2,})", hint.lower())
    return m.group(1) if m else ""


def root_domain(url_or_host: str) -> str:
    host = re.sub(r"^https?://", "", url_or_host).split("/")[0].split(":")[0]
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (s or "").lower())).strip()


def build_queries(app: dict) -> list:
    name, d = app["name"], hint_domain(app["hint"])
    return [
        f"{name} API documentation authentication OAuth API key {d}".strip(),
        f"{name} API access get API key free trial pricing requirements approval",
        f"{name} MCP server",
    ]


# ---------- step 1: gather sources ----------
def gather_sources(app: dict, tavily, refresh: bool = False) -> list:
    cache_file = CACHE / f"{app['id']}.json"
    if cache_file.exists() and not refresh:
        return json.loads(cache_file.read_text(encoding="utf-8"))

    hd = hint_domain(app["hint"])
    root = root_domain(hd) if hd else ""
    seen, sources = set(), []
    for q in build_queries(app):
        try:
            res = tavily.search(query=q, search_depth="basic", max_results=5, include_raw_content="markdown")
        except Exception as e:
            print(f"  search failed for '{q}': {type(e).__name__}: {str(e)[:100]}")
            continue
        for r in res.get("results", []):
            url = r.get("url")
            if not url or url in seen:
                continue
            seen.add(url)
            snippet = r.get("content") or ""
            raw = (r.get("raw_content") or "")[:MAX_CHARS_PER_PAGE]
            sources.append({
                "url": url,
                "title": r.get("title", ""),
                "text": (snippet + "\n\n" + raw).strip(),
                "official_domain_match": bool(root) and root_domain(url) == root,
            })
    # official-domain sources first, then the rest
    sources.sort(key=lambda s: not s["official_domain_match"])
    sources = sources[:MAX_PAGES]
    cache_file.write_text(json.dumps(sources, indent=1), encoding="utf-8")
    return sources


# ---------- step 2: LLM extraction ----------
class BadKey(Exception):
    """The provider rejected the API key (401): retrying will not help."""


class ModelNotAllowed(Exception):
    """This model is not available on the current plan (403): drop this model only."""


class RateLimited(Exception):
    """429: too many requests or tokens right now. Wait and retry."""

    def __init__(self, msg, retry_after=0.0):
        super().__init__(msg)
        self.retry_after = retry_after


KEYWORDS = [
    "oauth", "api key", "api-key", "apikey", "token", "authenticat", "authoriz", "bearer", "basic auth", "scope",
    "self-serve", "self serve", "free", "trial", "pricing", "paid", "plan", "enterprise", "approval", "approved",
    "partner", "contact sales", "request access", "waitlist", "mcp", "rest", "graphql", "rate limit",
    "developer account", "sandbox", "credentials", "admin",
]


def select_relevant(text: str, budget: int) -> str:
    """Keep the paragraphs that mention auth / access / API / MCP keywords, within a character budget."""
    if len(text) <= budget:
        return text
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    scored = []
    for i, p in enumerate(paras):
        pl = p.lower()
        scored.append((sum(1 for k in KEYWORDS if k in pl), i, p[:600]))
    chosen, used = [], 0
    for score, i, p in sorted(scored, key=lambda x: (-x[0], x[1])):
        if score == 0:
            break
        if used + len(p) > budget:
            continue
        chosen.append((i, p))
        used += len(p)
    return "\n".join(p for _, p in sorted(chosen)) if chosen else text[:budget]


_windows: dict = {}  # model -> [(timestamp, estimated_tokens)] for the last 60 seconds


def wait_for_token_budget(model: str, est_tokens: int) -> None:
    """Sleep until sending est_tokens keeps this model under its tokens-per-minute limit."""
    while True:
        now = time.time()
        win = [(t, n) for t, n in _windows.get(model, []) if now - t < 60]
        _windows[model] = win
        if not win or sum(n for _, n in win) + est_tokens <= MISTRAL_TPM:
            win.append((now, est_tokens))
            return
        time.sleep(max(1.0, 60 - (now - win[0][0]) + 0.5))


def llm_chain() -> list:
    """Ordered (provider, model) pairs to try. Mistral first if its key exists, Gemini as backup."""
    chain = []
    if os.getenv("MISTRAL_API_KEY"):
        chain.append(("mistral", MISTRAL_MODEL))
        if MISTRAL_FALLBACK_MODEL:
            chain.append(("mistral", MISTRAL_FALLBACK_MODEL))
    if os.getenv("GEMINI_API_KEY"):
        chain.append(("gemini", GEMINI_MODEL))
    return chain


def call_mistral(prompt: str, model: str) -> dict:
    import requests

    r = requests.post(
        "https://api.mistral.ai/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['MISTRAL_API_KEY']}"},
        json={
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=180,
    )
    if r.status_code == 401:
        raise BadKey(f"Mistral rejected the key (401): {r.text[:120]}")
    if r.status_code == 403:
        raise ModelNotAllowed(f"403: {r.text[:120]}")
    if r.status_code == 429:
        hdrs = {k: v for k, v in r.headers.items() if "ratelimit" in k.lower() or k.lower() == "retry-after"}
        try:
            wait = float(r.headers.get("retry-after", 0))
        except ValueError:
            wait = 0.0
        raise RateLimited(f"429: {r.text[:100]} headers={hdrs}", wait)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:120]}")
    return json.loads(r.json()["choices"][0]["message"]["content"])


def call_gemini(gemini, prompt: str, model: str) -> dict:
    from google.genai import types

    resp = gemini.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
    )
    return json.loads(resp.text)


def build_prompt(app: dict, sources: list) -> str:
    per_source = max(1500, SOURCE_CHAR_BUDGET // max(1, len(sources)))
    blocks = []
    for i, s in enumerate(sources, 1):
        text = select_relevant(s["text"], per_source)
        blocks.append(
            f"--- SOURCE {i} ---\nurl: {s['url']}\nofficial_domain_match: {s['official_domain_match']}\n"
            f"text:\n{text}\n"
        )
    return (
        f"{RULES}{SCHEMA}\n\n"
        f"APP: {app['name']}  (category: {app['category']}, website hint: {app['hint']})\n\n"
        + "\n".join(blocks)
    )


def extract(app: dict, sources: list, gemini) -> dict | None:
    prompt = build_prompt(app, sources)
    chain = llm_chain()
    if not chain:
        print("  no LLM key found: set MISTRAL_API_KEY and/or GEMINI_API_KEY in .env")
        return None
    t0 = time.time()
    for attempt in range(10):
        if time.time() - t0 > 240:  # stay under n8n's 300 s request timeout
            print("  giving up on this app: time budget used")
            return None
        provider, model = chain[attempt % len(chain)]
        try:
            if provider == "mistral":
                wait_for_token_budget(model, int(len(prompt) / 3.5) + 1200)  # prompt + expected output
                data = call_mistral(prompt, model)
            else:
                data = call_gemini(gemini, prompt, model)
            if isinstance(data, dict):
                data["llm_provider"] = provider
                data["llm_model"] = model
            return data
        except BadKey as e:
            print(f"  {e}")
            chain = [c for c in chain if c[0] != provider]
            if not chain:
                return None
        except ModelNotAllowed as e:
            print(f"  {provider}/{model} not allowed on this plan, dropping it ({str(e)[:80]})")
            chain = [c for c in chain if c != (provider, model)]
            if not chain:
                return None
        except RateLimited as e:
            wait = min(max(e.retry_after, 8 * (attempt + 1)), 45)
            print(f"  rate limited on {provider}/{model}: {str(e)[:120]}; waiting {wait:.0f}s")
            time.sleep(wait)
        except Exception as e:
            msg = str(e)
            if "PerDay" in msg:  # daily free quota gone: stop wasting requests on this model
                print(f"  daily quota used up on {provider}/{model}, dropping it")
                chain = [c for c in chain if c != (provider, model)]
                if not chain:
                    return None
                continue
            wait = min(4 * (attempt + 1), 30)
            print(f"  LLM error on {provider}/{model} ({type(e).__name__}: {msg[:80]}); retrying in {wait}s")
            time.sleep(wait)
    return None


# ---------- step 3: grounding check (does each quote really appear in the source?) ----------
def ground_check(rec: dict, sources: list) -> dict:
    by_url = {s["url"]: norm(s["text"]) for s in sources}
    evs = [e for e in (rec.get("evidence") or []) if isinstance(e, dict)]
    for e in evs:
        text = by_url.get(e.get("url"))
        q = norm(e.get("quote", ""))
        e["url_in_sources"] = text is not None
        e["quote_found"] = bool(text and q and q in text)
    rec["evidence"] = evs
    rec["grounded_ratio"] = round(sum(e["quote_found"] for e in evs) / len(evs), 2) if evs else 0.0
    return rec


def human_review_reasons(rec: dict) -> list:
    reasons = []
    if rec.get("confidence") != "high":
        reasons.append(f"confidence={rec.get('confidence')}")
    if rec.get("grounded_ratio", 0) < 0.6:
        reasons.append("quotes not found in sources")
    if rec.get("official_sources", 0) == 0:
        reasons.append("no official-domain source")
    for f in KEY_FIELDS:
        if rec.get(f) in (None, "unknown", [], ["unknown"]):
            reasons.append(f"{f} unknown")
    return reasons


# ---------- one app, end to end ----------
def research_app(app: dict, tavily, gemini, refresh: bool = False) -> dict:
    sources = gather_sources(app, tavily, refresh)
    base = {"id": app["id"], "name": app["name"], "category": app["category"], "hint": app["hint"]}
    if not sources:
        return {**base, "error": "no sources found", "needs_human": ["no sources found"]}
    data = extract(app, sources, gemini)
    if not isinstance(data, dict):
        return {**base, "error": "LLM returned no usable JSON", "needs_human": ["LLM failure"]}
    rec = {**data, **base}
    rec = ground_check(rec, sources)
    rec["sources_used"] = [s["url"] for s in sources]
    rec["official_sources"] = sum(s["official_domain_match"] for s in sources)
    rec["researched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rec["needs_human"] = human_review_reasons(rec)
    return rec


# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", help="comma-separated app ids, e.g. 1,2,3")
    ap.add_argument("--limit", type=int, help="first N apps")
    ap.add_argument("--all", action="store_true", help="all apps")
    ap.add_argument("--refresh", action="store_true", help="ignore cached sources")
    ap.add_argument("--retry-failed", action="store_true", help="re-run apps whose saved record has an error")
    ap.add_argument("--sleep", type=float, default=4.0, help="seconds between apps (free-tier rate limits)")
    ap.add_argument("--out", default=str(OUT / "raw.json"))
    args = ap.parse_args()

    if not os.getenv("TAVILY_API_KEY") or not llm_chain():
        sys.exit("Missing keys. Put TAVILY_API_KEY and MISTRAL_API_KEY (and/or GEMINI_API_KEY) in .env.")

    from tavily import TavilyClient

    tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    gemini = None
    if os.getenv("GEMINI_API_KEY"):
        from google import genai
        gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    out_path = Path(args.out)
    results = {r["id"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))} if out_path.exists() else {}

    if args.retry_failed:
        # failed records still carry id/name/category/hint, so apps.json is not needed here
        apps = [{k: r[k] for k in ("id", "name", "category", "hint")} for r in results.values() if r.get("error")]
        if not apps:
            sys.exit("No failed records found in the results file.")
        print(f"Retrying {len(apps)} failed apps: {[a['name'] for a in apps]}")
    else:
        apps = json.loads((ROOT / "apps.json").read_text(encoding="utf-8"))
        if args.ids:
            wanted = {int(x) for x in args.ids.split(",")}
            apps = [a for a in apps if a["id"] in wanted]
        elif args.limit:
            apps = apps[: args.limit]
        elif not args.all:
            sys.exit("Choose --ids, --limit, --all or --retry-failed.")

    for i, app in enumerate(apps, 1):
        print(f"[{i}/{len(apps)}] {app['name']}")
        rec = research_app(app, tavily, gemini, args.refresh)
        results[rec["id"]] = rec
        out_path.write_text(json.dumps(sorted(results.values(), key=lambda r: r["id"]), indent=2), encoding="utf-8")
        flag = f"  needs human: {rec['needs_human']}" if rec.get("needs_human") else ""
        print(f"  access={rec.get('access_model')} auth={rec.get('auth_methods')} buildable={rec.get('buildable_today')} "
              f"grounded={rec.get('grounded_ratio')}{flag}")
        time.sleep(args.sleep)
    print(f"Done. Results in {out_path}")


if __name__ == "__main__":
    main()