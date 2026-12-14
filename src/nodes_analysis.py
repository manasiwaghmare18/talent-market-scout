from src.nodes_fetch import MIN_POSTINGS
import re
from collections import Counter
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.types import Send

from src.state import AgentState
from src.schemas import BatchSkills
from src.llm import structured_call
from src.stats import compute_stats

BATCH_SIZE = 20

ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "msexcel": "Excel",
    "microsoftexcel": "Excel", "excel": "Excel", "powerbi": "Power BI",
    "mysql": "MySQL", "sqlserver": "SQL Server", "mssql": "SQL Server",
    "js": "JavaScript", "javascript": "JavaScript", "nodejs": "Node.js",
    "node": "Node.js", "gcp": "Google Cloud", "googlecloud": "Google Cloud",
    "aws": "AWS", "amazonwebservices": "AWS", "ml": "Machine Learning",
    "machinelearning": "Machine Learning", "sql": "SQL", "python": "Python",
    "tableau": "Tableau", "r": "R", "looker": "Looker", "bigquery": "BigQuery",
        "dataanalytics": "Data Analysis", "dataanalysis": "Data Analysis",
    "bi": "Business Intelligence", "businessintelligence": "Business Intelligence",
    "etl": "ETL", "pyspark": "PySpark", "powerbi": "Power BI",
        "datamodelling": "Data Modeling", "datamodeling": "Data Modeling",
    "analytics": "Data Analysis", "dataanalytics": "Data Analysis",
    "datapipelines": "Data Pipelines", "datapipeline": "Data Pipelines",
    "microsoftazure": "Azure", "azure": "Azure",
    "ms power bi": "Power BI", "sqlserver": "SQL Server",
    "plsql": "PL/SQL", "gcp": "Google Cloud",
}

GENERIC = {"dataanalysis", "dataengineering", "datascience", "analytics",
           "dataanalytics", "businessintelligence"}

SKILL_PROMPT = """Extract the skills each job posting asks for.
For EVERY posting id given, return up to 12 skills: tools, technologies,
methods and key competencies. Use ONE canonical spelling (PostgreSQL not Postgres,
Power BI not PowerBI). Only include skills mentioned in that posting's text.
Do not invent skills. Return the id exactly as given. Prefer concrete tools and technologies (SQL, Python, Power BI, Tableau, Excel, Spark, dbt) over generic phrases like "data analysis"."""


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", s.lower())



def prepare_analysis(state: AgentState):
    import statistics
    lens = [len(p["description"]) for p in state.get("postings", [])]
    print("Median description length:", statistics.median(lens) if lens else 0)
    n = len(state.get("postings", []))
    notes = [f"Analysing {n} postings in batches of {BATCH_SIZE}."]
    if n < MIN_POSTINGS:
        notes.append(f"Only {n} relevant postings after {state.get('fetch_retries', 0)} "
                     "broadening retries; findings are low confidence.")
    return {"notes": notes}

def fan_out(state: AgentState):
    posts = state.get("postings", [])
    if not posts:
        return "merge_analysis"
    batches = [posts[i:i + BATCH_SIZE] for i in range(0, len(posts), BATCH_SIZE)]
    return [Send("analyse_batch", {"batch": b, "idx": i}) for i, b in enumerate(batches)]


import time

def analyse_batch(payload: dict):
    batch, idx = payload["batch"], payload["idx"]
    text = "\n\n".join(f"ID: {p['id']}\nTitle: {p['title']}\nText: {p['description'][:500]}"
                       for p in batch)
    last_err = None
    for attempt in range(3):
        try:
            res = structured_call(BatchSkills, [SystemMessage(SKILL_PROMPT), HumanMessage(text)])
            valid = {p["id"] for p in batch}
            per_post = {r.id: r.skills for r in res.postings if r.id in valid}
            return {"batch_results": [{"idx": idx, "ok": True, "size": len(batch), "skills": per_post}]}
        except Exception as e:
            last_err = e
            time.sleep(5 * (attempt + 1))
    return {"batch_results": [{"idx": idx, "ok": False, "size": len(batch), "skills": {}}],
            "notes": [f"Skill extraction failed for batch {idx}: {last_err}"]}


def merge_analysis(state: AgentState):
    posts = state.get("postings", [])
    country = state.get("plan", {}).get("country_code", "in")
    stats = compute_stats(posts, country)

    counter, display, with_skills = Counter(), {}, 0
    failed = 0
    for br in state.get("batch_results", []):
        if not br["ok"]:
            failed += 1
        for pid, skills in br["skills"].items():
            keys = set()
            for s in skills:
                k = _key(s)
                if not k:
                    continue
                canon = ALIASES.get(k, s.strip())
                k2 = _key(canon)
                display.setdefault(k2, canon)
                if k2 not in GENERIC:
                    keys.add(k2)
            if keys:
                with_skills += 1
            counter.update(keys)          # once per posting

    n = max(with_skills, 1)
    stats["skills"] = {
        "postings_with_skills": with_skills,
        "top": [{"skill": display[k], "postings": c, "share": round(c / n, 3)}
                for k, c in counter.most_common(12)],
    }
    stats["batches"] = {"total": len(state.get("batch_results", [])), "failed": failed}
    return {"analysis": stats}