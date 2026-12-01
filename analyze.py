"""
Pattern analysis of results/raw.json (the 100 researched apps).

    python analyze.py

Prints the findings and writes results/analysis.json (feeds the case-study page) and results/analysis_table.csv.
Note: blocker grouping is keyword-based, so treat it as a first-pass clustering and sanity-check the buckets.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(errors="replace")
ROOT = Path(__file__).parent
RAW = ROOT / "results" / "raw.json"
records = json.loads(RAW.read_text(encoding="utf-8"))

SELF_SERVE = {"self_serve_free", "self_serve_trial"}
GATED = {"paid_plan_required", "admin_approval", "partner_gated", "contact_sales", "no_public_api"}
OUTREACH = {"admin_approval", "partner_gated", "contact_sales"}

BLOCKER_RULES = [
    ("No public API", ["no public api", "no api", "no official api", "does not provide", "no documented", "not available"]),
    ("Partnership / contact sales", ["partner", "contact sales", "sales", "request access"]),
    ("Vendor approval / app review", ["approval", "approve", "review", "developer token", "whitelist", "allowlist", "waitlist", "apply", "application"]),
    ("Paid plan required", ["paid", "subscription", "pricing", "upgrade", "premium", "enterprise", "plan"]),
    ("Unclear / limited docs", ["unclear", "limited", "undocumented", "not documented", "narrow", "incomplete", "unknown"]),
    ("Rate limits / quotas", ["rate limit", "quota"]),
]


def as_list(v):
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v]
    return [str(v)]


def canon_auth(a):
    t = a.lower().strip()
    if t in ("", "unknown", "none", "n/a"):
        return None
    if "oauth" in t:
        return "OAuth2"
    if any(k in t for k in ("api key", "api-key", "apikey", "api_key")):
        return "API key"
    if "bearer" in t or "token" in t:
        return "Token (bearer / PAT)"
    if "basic" in t:
        return "Basic"
    if "jwt" in t:
        return "JWT"
    return "Other"


def blocker_bucket(text):
    t = (text or "").lower().strip()
    if not t or t in ("none", "null", "n/a"):
        return "None noted"
    for name, words in BLOCKER_RULES:
        if any(w in t for w in words):
            return name
    return "Other"


rows = []
for r in records:
    if r.get("error"):
        rows.append({"id": r["id"], "name": r["name"], "category": r["category"], "errored": True})
        continue
    access = str(r.get("access_model") or "unknown")
    auths = sorted({c for c in (canon_auth(a) for a in as_list(r.get("auth_methods"))) if c})
    rows.append({
        "id": r["id"], "name": r["name"], "category": r["category"], "errored": False,
        "access_model": access, "self_serve": access in SELF_SERVE, "gated": access in GATED,
        "outreach": access in OUTREACH or str(r.get("buildable_today")) == "no",
        "buildable": str(r.get("buildable_today") or "unknown"),
        "auth": auths, "auth_combo": " + ".join(auths) if auths else "unknown",
        "api_style": [a for a in as_list(r.get("api_style")) if a],
        "mcp": str(r.get("existing_mcp") or "unknown"),
        "blocker": blocker_bucket(r.get("main_blocker")),
        "grounded": r.get("grounded_ratio"),
        "flags": as_list(r.get("needs_human")),
        "model": f"{r.get('llm_provider')}/{r.get('llm_model')}",
    })
df = pd.DataFrame(rows)
ok = df[~df["errored"]].copy()
n = len(ok)
pct = lambda x: round(100 * x / n, 1) if n else 0.0

out = {"apps_total": len(df), "apps_errored": int(df["errored"].sum()), "apps_analyzed": n}
out["flagged_needs_human"] = int((ok["flags"].str.len() > 0).sum())
out["mean_grounded_ratio"] = round(float(pd.to_numeric(ok["grounded"], errors="coerce").mean()), 2)
out["models_used"] = ok["model"].value_counts().to_dict()
flag_reasons = Counter(x.split("=")[0] if x.startswith("confidence") else x for fl in ok["flags"] for x in fl)
out["top_flag_reasons"] = dict(flag_reasons.most_common(8))

auth_counts = Counter(a for lst in ok["auth"] for a in lst)
out["auth_support"] = {k: {"apps": v, "pct": pct(v)} for k, v in auth_counts.most_common()}
out["auth_combos"] = ok["auth_combo"].value_counts().head(8).to_dict()

out["access_model"] = {k: {"apps": int(v), "pct": pct(v)} for k, v in ok["access_model"].value_counts().items()}
out["self_serve_pct"] = pct(int(ok["self_serve"].sum()))
out["gated_pct"] = pct(int(ok["gated"].sum()))
out["access_by_category"] = {c: g["access_model"].value_counts().to_dict() for c, g in ok.groupby("category")}
out["self_serve_pct_by_category"] = {c: round(100 * g["self_serve"].mean(), 0) for c, g in ok.groupby("category")}
out["buildable"] = {k: {"apps": int(v), "pct": pct(v)} for k, v in ok["buildable"].value_counts().items()}
out["buildable_by_category"] = {c: g["buildable"].value_counts().to_dict() for c, g in ok.groupby("category")}

styles = Counter(s for lst in ok["api_style"] for s in lst)
out["api_style"] = dict(styles.most_common())
out["mcp"] = ok["mcp"].value_counts().to_dict()
out["apps_with_mcp"] = ok.loc[ok["mcp"] == "yes", "name"].tolist()

not_yes = ok[ok["buildable"] != "yes"]
out["blockers"] = not_yes["blocker"].value_counts().to_dict()
out["blocker_examples"] = {b: g["name"].head(5).tolist() for b, g in not_yes.groupby("blocker")}

easy = ok[(ok["buildable"] == "yes") & ok["self_serve"] & (ok["flags"].str.len() == 0)]
out["easy_wins"] = easy["name"].tolist()
out["easy_wins_by_category"] = easy["category"].value_counts().to_dict()
out["needs_outreach"] = ok.loc[ok["outreach"], "name"].tolist()
out["needs_outreach_by_category"] = ok.loc[ok["outreach"], "category"].value_counts().to_dict()
out["flagged_apps"] = ok.loc[ok["flags"].str.len() > 0, "name"].tolist()
out["errored_apps"] = df.loc[df["errored"], "name"].tolist()

(ROOT / "results" / "analysis.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
ok.drop(columns=["flags"]).assign(flags=ok["flags"].apply("; ".join)).to_csv(ROOT / "results" / "analysis_table.csv", index=False, encoding="utf-8-sig")

# ---- readable summary ----
print(f"Apps: {out['apps_total']} total, {n} analyzed, {out['apps_errored']} errored, {out['flagged_needs_human']} flagged needs_human")
print(f"Models used: {out['models_used']}   mean grounded ratio: {out['mean_grounded_ratio']}")
print("\nAUTH (apps supporting each method)")
for k, v in out["auth_support"].items():
    print(f"  {k:<22} {v['apps']:>3}  ({v['pct']}%)")
print("  most common combos:", out["auth_combos"])
print("\nACCESS MODEL")
for k, v in out["access_model"].items():
    print(f"  {k:<22} {v['apps']:>3}  ({v['pct']}%)")
print(f"  self-serve (free or trial): {out['self_serve_pct']}%   gated: {out['gated_pct']}%")
print("\nSELF-SERVE % BY CATEGORY")
for c, v in sorted(out["self_serve_pct_by_category"].items(), key=lambda x: -x[1]):
    print(f"  {c:<38} {v:>4.0f}%")
print("\nBUILDABLE TODAY")
for k, v in out["buildable"].items():
    print(f"  {k:<10} {v['apps']:>3}  ({v['pct']}%)")
print("\nMOST COMMON BLOCKERS (apps not 'yes')")
for k, v in out["blockers"].items():
    print(f"  {k:<30} {v:>3}   e.g. {out['blocker_examples'].get(k)}")
print(f"\nAPI styles: {out['api_style']}")
print(f"Existing MCP: {out['mcp']}  -> {out['apps_with_mcp']}")
print(f"\nEASY WINS ({len(out['easy_wins'])}): {out['easy_wins']}")
print(f"NEEDS OUTREACH ({len(out['needs_outreach'])}): {out['needs_outreach']}")
print("\nSaved results/analysis.json and results/analysis_table.csv")