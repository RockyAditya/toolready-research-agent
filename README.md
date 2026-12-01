# ToolReady

An agent that checks whether apps are ready to become AI-agent tools. It researched 100 apps for what an AI-agent toolkit needs: auth methods, how a developer gets credentials (self-serve or gated), API surface, existing MCP servers, and whether the app can be built today. Every answer carries a source URL and a verbatim quote, and a grounding check tests whether the quote really appears in the fetched page.

Author: M. Aditya Vardhan ([@RockyAditya](https://github.com/RockyAditya))

- **Case study page:** `index.html` in this repo, live at https://rockyaditya.github.io/toolready-research-agent/
- **Results:** `results/raw.json` (one record per app), `results/analysis.json` and `results/analysis_table.csv` (patterns)

## How it works

```
n8n workflow  ->  server.py (Flask, port 8000)  ->  research_agent.py  ->  results/raw.json
  loops over        one app per request             1. 3 Tavily web searches per app
  100 apps                                          2. LLM fills a JSON record with quotes
                                                    3. grounding check, then needs_human flags
```

| Step | What happens |
|---|---|
| Search | Three Tavily queries per app (auth and docs, access and pricing, MCP). Official-domain pages are ranked first. |
| Extract | Mistral fills a fixed JSON schema using only the fetched sources. Gemini is the fallback. The prompt requires "unknown" when sources are silent. |
| Ground | Each evidence quote is matched against the source text. `grounded_ratio` is the share of quotes found. |
| Flag | An app gets `needs_human` reasons when confidence is not high, quotes are not found, there is no official source, or a key field is unknown. |
| Analyze | `analyze.py` builds the patterns (auth, access by category, blockers, MCP, easy wins). |

## Requirements

- Python 3.10 or newer (tested on 3.12)
- Node.js 20 or newer, only if you run the n8n workflow (tested on 22)
- A Tavily API key, plus a Mistral key and/or a Gemini key (at least one language model key)

## Install

```powershell
git clone https://github.com/RockyAditya/toolready-research-agent
cd toolready-research-agent

python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # macOS or Linux

python -m pip install -r requirements.txt
```

If PowerShell blocks activation with a "running scripts is disabled" error, run this once and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

`requirements.txt` should contain: `google-genai`, `tavily-python`, `python-dotenv`, `pandas`, `requests`, `flask`.

## Configure

Copy the example file and fill in your keys. Never commit `.env`.

```powershell
copy .env.example .env              # macOS or Linux: cp .env.example .env
```

| Variable | Required | Purpose |
|---|---|---|
| `TAVILY_API_KEY` | Yes | Web search |
| `MISTRAL_API_KEY` | One of the two | Primary language model |
| `GEMINI_API_KEY` | One of the two | Backup language model |
| `MISTRAL_MODEL` | No | Primary Mistral model (this project used `open-mistral-nemo`) |
| `MISTRAL_FALLBACK_MODEL` | No | Second Mistral model (this project used `ministral-8b-latest`) |
| `GEMINI_MODEL` | No | Gemini model (this project used `gemini-3.5-flash-lite`) |
| `MISTRAL_TPM` | No | Tokens per minute cap for Mistral, default 18000 |
| `SOURCE_CHAR_BUDGET` | No | Source text sent per app, default 16000 characters |

`.env.example` already sets the three model names above. Keep them if you use free-tier keys: the code's own default for `MISTRAL_MODEL` (`mistral-small-2603`) was not usable on a free Mistral plan when I tested it.

The agent tries Mistral models first and moves to Gemini when a model is rate limited, not allowed on your plan, or out of daily quota.

## Run the agent from the command line

Try three apps first (HubSpot, Slack, GitHub):

```powershell
python research_agent.py --ids 2,21,61
```

| Option | Effect |
|---|---|
| `--ids 1,2,3` | Research only these app ids |
| `--limit 10` | First 10 apps |
| `--all` | All 100 apps |
| `--refresh` | Ignore cached search results and search again |
| `--retry-failed` | Re-run apps whose saved record has an error |
| `--sleep 4` | Seconds to wait between apps (free-tier rate limits) |
| `--out path` | Write to a different results file |

Outputs:

- `cache/<id>.json`: the exact source text the model saw (reused on re-runs, used for the grounding check)
- `results/raw.json`: one record per app, merged across runs. Copy it first if you want to keep an earlier run.

Then build the analysis:

```powershell
python analyze.py
```

This writes `results/analysis.json` and `results/analysis_table.csv`.

## Run the n8n workflow

The workflow loops over all 100 apps and sends one at a time to a small local service, so you run two things: the service and n8n.

**1. Start the Python service** (terminal 1, virtual environment active):

```powershell
python server.py
```

Leave it running. It listens on `http://127.0.0.1:8000`.

**2. Start n8n** (terminal 2):

```powershell
npx n8n
```

Wait for `Editor is now accessible via: http://localhost:5678`, then open that address. The first start asks you to create a local account.

**3. Import the workflow:**

1. In n8n, create a new workflow (**Create workflow**).
2. Open the **⋯** menu at the top right and choose **Import from File**.
3. Select `workflow.json` from this repo.

The workflow has four nodes: Manual Trigger, a Code node that holds the 100 apps, Loop Over Items (batch size 1), and an HTTP Request node that posts each app to `http://127.0.0.1:8000/research` with a 300 second timeout and On Error set to Continue.

**4. Run it:** click **Execute workflow**. A full run of 100 apps took about 45 to 60 minutes on free API tiers. Progress shows in the server terminal as `[research] 12 Intercom` and `[done] ...` lines, and each record is saved to `results/raw.json` as it finishes.

**To test with fewer apps**, change the last line of the Code node to `return apps.slice(0, 3).map(a => ({ json: a }));`, run, then restore `return apps.map(a => ({ json: a }));`.

The workflow has no trigger that needs publishing, so do not click Publish. It runs when you click Execute workflow.

## Check that everything works

**The local service**

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected: `ok` is `True` and a list of the language models it will try. On macOS or Linux: `curl http://127.0.0.1:8000/health`.

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Confirms the service is up |
| `/research` | POST | Research one app. Body: `id`, `name`, `category`, `hint`. Returns the full record. |

Research one app through the service:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/research -Method Post -ContentType "application/json" -Body '{"id":2,"name":"HubSpot","category":"CRM and Sales","hint":"hubspot.com"}'
```

Opening `http://127.0.0.1:8000/` in a browser shows "Not Found". That is normal, because the service has no home page.

**The API keys** (macOS or Linux shown; on Windows use the Python check below or `curl.exe` with your key typed in)

```bash
# Tavily
curl -s -X POST https://api.tavily.com/search \
  -H "Authorization: Bearer $TAVILY_API_KEY" -H "Content-Type: application/json" \
  -d '{"query":"HubSpot API authentication","max_results":1}'

# Mistral (lists models your key can use)
curl -s https://api.mistral.ai/v1/models -H "Authorization: Bearer $MISTRAL_API_KEY"
```

Gemini, or all three keys at once, from Python:

```powershell
python -c "from google import genai; import os; from dotenv import load_dotenv; load_dotenv(); c=genai.Client(api_key=os.environ['GEMINI_API_KEY']); [print(m.name) for m in c.models.list() if 'flash' in m.name]"
```

A model list means the key works. A `401` means the key is wrong or revoked.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| n8n shows `ECONNREFUSED` | `server.py` is not running. Start it first. |
| `401` from a provider | The key is wrong or revoked. Create a new one and update `.env`. Restart `server.py`. |
| `429 rate limited` | Free-tier limit. The agent waits and retries. For Gemini, `PerDay` means the daily quota is used up. |
| `503 high demand` | The model is busy. The agent retries and then tries the next model. |
| `404 model not found` | The model is not open to your account. Change the model name in `.env`. |
| `Missing keys` on start | Set `TAVILY_API_KEY` and at least one of `MISTRAL_API_KEY` or `GEMINI_API_KEY`. |
| An app fails with `LLM failure` | Run `python research_agent.py --retry-failed` once the limit resets. |
| n8n request times out | One app can take up to about 4 minutes in the worst case. The HTTP Request timeout must be 300000 ms. |
| `.env` changes are ignored | `server.py` reads `.env` only at start. Restart it. |

## Verification

The agent's answers were checked by hand on 26 apps: 20 chosen at random (two per category, fixed seed) and the 6 with the weakest quote match. For each app I compared the agent's access model, auth methods, API style, existing MCP and buildability with the vendor's own docs. An auth list counts as correct only on an exact match.

- `results/verification_sheet.csv` holds the agent answer, the hand-checked answer and notes with source links for every checked app.
- `make_sample.py` draws a stratified random sample. `python make_sample.py --round 1` writes `results/verification_round1.csv` with Y/N columns to fill in, and `--round 2` draws a fresh sample that skips earlier rounds.
- `score_sample.py` scores a sheet with those Y/N columns: `python score_sample.py results/verification_round1.csv`.

On the 26 checked apps the agent matched the hand check on access model for 24, buildability for 25, existing MCP for 21, and the exact list of auth methods for 17. It is strong on access and buildability and weak on MCP (it sometimes counts third-party servers as official) and on auth lists (it lists extra methods). A low quote match does not mean a wrong answer: some low-scoring apps matched on access and buildability. Full results and the misses are on the case study page.

`results/raw_pass1.json` is an untouched copy of the first full run, kept as the baseline.

## Project structure

```
.
├── research_agent.py       agent: search, extract, ground, flag (also a command-line tool)
├── server.py               Flask wrapper so n8n can call the agent
├── analyze.py              pattern analysis, writes results/analysis*.{json,csv}
├── make_sample.py          draws the verification sample
├── score_sample.py         scores agent vs hand-checked answers
├── apps.json               the 100 apps (id, name, category, hint)
├── workflow.json           n8n workflow export
├── index.html              the case study page
├── requirements.txt
├── .env.example            variable names and model names, no keys
└── results/
    ├── raw.json            one record per app
    ├── raw_pass1.json      first-run baseline
    ├── analysis.json       patterns
    ├── analysis_table.csv  flat table of all 100 apps
    └── verification_sheet.csv   hand checks with source links
```

The `cache/` folder (fetched page text) is created on the first run and is not committed.

## Known limits

- Results come from a single run per app. The same app can get a different answer on a repeat run with a different model.
- The blocker grouping in `analyze.py` is keyword based. Treat it as a first-pass clustering.
- 74 of the 100 apps were not checked by hand, so the patterns rest on the agent's answers.
- The agent does not browse pages interactively. It reads what Tavily returns.

## Security

Keep `.env` out of version control (it is in `.gitignore`). If a key is ever shown in a screenshot or chat, revoke it and create a new one.