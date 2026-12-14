import re
import json
import os
import hashlib
from langchain_core.messages import SystemMessage, HumanMessage

from src.state import AgentState
from src.schemas import SearchPlan
from src.llm import structured_call, get_llm
from src.tools import search_jobs

MIN_POSTINGS = 30      # below this, evidence is too thin to analyse confidently
MAX_RETRIES = 2        # PDF: broaden at most twice
MAX_PAGES = 2          # 50 postings per page; keeps API calls low
MAX_VARIANTS = 2
ALLOWED_ARGS = {"what", "where", "country", "page", "max_days_old"}
SENIORITY = {"senior", "junior", "lead", "sr", "jr", "principal", "staff",
             "associate", "entry", "level", "i", "ii", "iii"}

_CACHE_DIR = ".cache"

PLAN_PROMPT = """You plan a job-postings search for a market analysis.
Return: 1-2 title_variants (how employers actually write this title),
location (city/region only, no country), country_code (one of: gb us at au be br
ca ch de es fr in it mx nl nz pl sg za), max_days_old (default 30) and
target_postings (default 100). Use the user's answers to fix the role and location."""


def _plan_cache_path(role: str, location: str) -> str:
    key = hashlib.md5(
        f"{role.lower().strip()}|{location.lower().strip()}".encode()
    ).hexdigest()[:12]
    return os.path.join(_CACHE_DIR, f"plan_{key}.json")


def load_cached_plan(role: str, location: str):
    p = _plan_cache_path(role, location)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def save_cached_plan(role: str, location: str, plan: dict):
    os.makedirs(_CACHE_DIR, exist_ok=True)
    with open(_plan_cache_path(role, location), "w") as f:
        json.dump(plan, f)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]+", text.lower())


def is_relevant(title: str, variants: list[str]) -> bool:
    t = set(_tokens(title))
    for v in variants:
        words = [w for w in _tokens(v) if w not in SENIORITY] or _tokens(v)
        need = max(1, (len(words) + 1) // 2)
        if sum(w in t for w in words) >= need:
            return True
    return False


def dedupe(postings: list[dict]) -> list[dict]:
    seen_ids, seen_keys, out = set(), set(), []
    for p in postings:
        key = (p["title"].lower().strip(), p["company"].lower().strip(),
               p["location"].lower().strip())
        if p["id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        out.append(p)
    return out


def plan_search(state: AgentState):
    role, location = state["role"], state["location"]

    cached = load_cached_plan(role, location)
    if cached:
        return {"plan": cached,
                "notes": [f"Search plan loaded from cache: {cached}"]}

    qa = "\n".join(f"Q: {r['questions']} A: {r['answer']}"
                   for r in state.get("qa", [])) or "none"
    msg = (f"Role: {role}\nLocation: {location}\n"
           f"Details: {state.get('details')}\nClarifications: {qa}")
    plan = structured_call(SearchPlan, [SystemMessage(PLAN_PROMPT), HumanMessage(msg)])
    d = plan.model_dump()
    d["title_variants"] = d["title_variants"][:MAX_VARIANTS]

    save_cached_plan(role, location, d)
    return {"plan": d, "notes": [f"Search plan: {d}"]}


def fetch_postings(state: AgentState):
    plan = state["plan"]
    notes, errors = [], []
    calls = []
    try:
        llm = get_llm().bind_tools([search_jobs])
        resp = llm.invoke([
            SystemMessage("Call the search_jobs tool once per title variant, page 1, "
                          "using exactly the location, country and max_days_old from the plan."),
            HumanMessage(str(plan)),
        ])
        calls = resp.tool_calls or []
    except Exception as e:
        notes.append(f"Model tool-calling failed ({e}); used the plan directly.")
    if not calls:
        calls = [{"name": "search_jobs", "args": {
            "what": v, "where": plan["location"], "country": plan["country_code"],
            "max_days_old": plan["max_days_old"]}} for v in plan["title_variants"]]

    collected = list(state.get("postings", []))
    for call in calls[:MAX_VARIANTS]:
        args = {k: v for k, v in call["args"].items() if k in ALLOWED_ARGS}
        for page in range(1, MAX_PAGES + 1):
            args["page"] = page
            res = search_jobs.invoke(args)
            if res["error"]:
                errors.append(f"'{args.get('what')}' page {page}: {res['error']}")
                break
            collected += res["postings"]
            if len(res["postings"]) < 50 or page * 50 >= plan["target_postings"]:
                break

    unique = dedupe(collected)
    relevant = [p for p in unique if is_relevant(p["title"], plan["title_variants"])]
    notes.append(f"Fetched {len(collected)} raw, {len(unique)} unique, "
                 f"{len(relevant)} relevant postings.")
    notes += [f"API issue: {e}" for e in errors]
    return {"postings": relevant, "notes": notes}


def route_after_fetch(state: AgentState):
    if len(state.get("postings", [])) >= MIN_POSTINGS or \
       state.get("fetch_retries", 0) >= MAX_RETRIES:
        return "analyse"
    return "broaden"


def broaden_search(state: AgentState):
    plan = dict(state["plan"])
    n = state.get("fetch_retries", 0) + 1
    stripped = []
    for v in plan["title_variants"]:
        words = [w for w in v.split() if w.lower() not in SENIORITY] or v.split()
        stripped.append(" ".join(words))
    if n == 1:
        plan["max_days_old"] = 90
        plan["title_variants"] = list(dict.fromkeys(stripped))[:MAX_VARIANTS]
        note = "Broadened (retry 1): window 90 days, seniority words removed from titles."
    else:
        plan["max_days_old"] = 180
        plan["title_variants"] = list(dict.fromkeys(
            " ".join(v.split()[-2:]) for v in stripped))[:MAX_VARIANTS]
        note = "Broadened (retry 2): window 180 days, titles reduced to core words."
    return {"plan": plan, "fetch_retries": n, "notes": [note]}