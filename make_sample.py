import json, random
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
recs = [r for r in json.loads((ROOT / "results" / "raw_pass1.json").read_text(encoding="utf-8")) if not r.get("error")]
random.seed(42)

by_cat = {}
for r in recs:
    by_cat.setdefault(r["category"], []).append(r)
random_pick = []
for cat, lst in by_cat.items():
    random_pick += random.sample(lst, min(2, len(lst)))
picked = {r["id"] for r in random_pick}
weak = sorted([r for r in recs if r["id"] not in picked], key=lambda r: r.get("grounded_ratio") or 0)[:6]

def j(v):
    return ", ".join(map(str, v)) if isinstance(v, list) else str(v)

def row(r, group):
    urls = [e.get("url", "") for e in (r.get("evidence") or []) if isinstance(e, dict)]
    return {
        "group": group, "id": r["id"], "name": r["name"], "category": r["category"],
        "agent_access_model": r.get("access_model"), "agent_auth": j(r.get("auth_methods")),
        "agent_api_style": j(r.get("api_style")), "agent_buildable": r.get("buildable_today"),
        "agent_mcp": r.get("existing_mcp"), "agent_docs_url": r.get("api_docs_url"),
        "agent_evidence_urls": " | ".join(dict.fromkeys(urls))[:400], "grounded": r.get("grounded_ratio"),
        "human_access_model": "", "human_auth": "", "human_api_style": "",
        "human_buildable": "", "human_mcp": "", "notes": "",
    }

rows = [row(r, "random") for r in random_pick] + [row(r, "low_grounded") for r in weak]
pd.DataFrame(rows).to_csv(ROOT / "results" / "verification_sheet.csv", index=False, encoding="utf-8-sig")
print(len(rows), "apps written to results/verification_sheet.csv")