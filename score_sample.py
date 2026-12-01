import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
df = pd.read_csv(ROOT / "results" / "verification_sheet.csv").fillna("")
df = df[df["human_access_model"].astype(str).str.strip() != ""].copy()

def canon_auth(a):
    t = a.lower().strip()
    if t in ("", "unknown", "none", "n/a"):
        return None
    if "oauth" in t: return "OAuth2"
    if "api key" in t or "api-key" in t or "apikey" in t: return "API key"
    if "bearer" in t or "token" in t: return "Token"
    if "basic" in t: return "Basic"
    if "jwt" in t: return "JWT"
    return "Other"

def split(v):
    return [x.strip() for x in re.split(r"[,;|]", str(v)) if x.strip()]

def auth_set(v):
    return {c for c in (canon_auth(x) for x in split(v)) if c}

def style_set(v):
    out = set()
    for x in split(v):
        x = re.sub(r"\(.*?\)", "", x).strip().lower()
        if x: out.add(x)
    return out

def one(v):
    return str(v).strip().lower()

fields = {
    "access_model": lambda a, h: ("ok" if one(a) == one(h) else "miss"),
    "buildable": lambda a, h: ("ok" if one(a) == one(h) else "miss"),
    "mcp": lambda a, h: ("ok" if one(a) == one(h) else "miss"),
    "auth": lambda a, h: ("ok" if auth_set(a) == auth_set(h) else ("partial" if auth_set(a) & auth_set(h) else "miss")),
    "api_style": lambda a, h: ("ok" if style_set(a) == style_set(h) else ("partial" if style_set(a) & style_set(h) else "miss")),
}
src = {"access_model": ("agent_access_model", "human_access_model"),
       "buildable": ("agent_buildable", "human_buildable"),
       "mcp": ("agent_mcp", "human_mcp"),
       "auth": ("agent_auth", "human_auth"),
       "api_style": ("agent_api_style", "human_api_style")}

for f, fn in fields.items():
    a, h = src[f]
    df["r_" + f] = [fn(x, y) for x, y in zip(df[a], df[h])]

def report(sub, title):
    print(f"\n== {title} ({len(sub)} apps) ==")
    for f in fields:
        c = sub["r_" + f].value_counts()
        ok, part, tot = c.get("ok", 0), c.get("partial", 0), len(sub)
        print(f"  {f:<13} strict {ok/tot:5.0%}   lenient {(ok+part)/tot:5.0%}")

report(df, "ALL CHECKED")
report(df[df["group"] == "random"], "RANDOM SAMPLE (honest estimate)")
report(df[df["group"] == "low_grounded"], "LOW-GROUNDED GROUP")

print("\nMISSES")
for _, r in df.iterrows():
    for f in fields:
        if r["r_" + f] == "miss":
            a, h = src[f]
            print(f"  {r['name']:<24} {f:<13} agent={r[a]!s:<28} human={r[h]}")
df.to_csv(ROOT / "results" / "verification_scored.csv", index=False, encoding="utf-8-sig")