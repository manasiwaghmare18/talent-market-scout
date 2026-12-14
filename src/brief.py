import json, os, re
from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage

from src.state import AgentState
from src.llm import structured_call

Level = Literal["high", "medium", "low", "insufficient"]


class Narrative(BaseModel):
    summary: str = Field(description="3-4 sentence plain-language summary using ONLY the given numbers")
    caveats: list[str] = Field(description="Up to 3 limitations of this data")


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    posting_count: int
    hiring_outlook: str
    outlook_basis: str
    median_age_days: float | None
    posted_last_7_days: int
    top_employers: list[tuple[str, int]]
    compensation: dict
    top_skills: list[dict]
    confidence: dict[str, Level]
    summary: str
    caveats: list[str]
    notes: list[str] = []
    files: list[str] = []


def _confidence(a: dict) -> dict:
    n = a["n_postings"]
    pay_n = a["compensation"]["postings_with_pay"]
    demand = "high" if n >= 60 else "medium" if n >= 30 else "low"
    comp = ("insufficient" if pay_n < 3 else "low" if pay_n < 8
            else "medium" if pay_n < 20 else "high")
    coverage = a["skills"]["postings_with_skills"] / n if n else 0
    if a["batches"]["failed"] or coverage < 0.5:
        skills = "low"
    elif coverage < 0.8 or n < 30:
        skills = "medium"
    else:
        skills = "medium"   # capped: job-board descriptions are often truncated
    return {"demand": demand, "compensation": comp, "skills": skills}

def _outlook(a: dict) -> tuple[str, str]:
    n, last7 = a["n_postings"], a["demand"]["posted_last_7_days"]
    share = last7 / n if n else 0
    label = "strong" if share >= 0.45 else "steady" if share >= 0.25 else "cooling"
    basis = (f"{last7} of {n} postings ({share:.0%}) were posted in the last 7 days of a "
             "30-day window; an even spread would be about 23%. This is a heuristic.")
    return label, basis


def _narrative(facts: dict) -> Narrative:
    prompt = ("You write a short labour-market brief. Use ONLY the facts provided. "
              "Do not invent numbers. If compensation confidence is 'insufficient', "
              "say pay data is too sparse to report a range. Mention confidence levels.")
    try:
        return structured_call(Narrative, [SystemMessage(prompt),
                               HumanMessage(json.dumps(facts, default=str))])
    except Exception:
        return Narrative(
            summary=(f"{facts['n_postings']} recent postings were found. "
                     f"Hiring outlook looks {facts['hiring_outlook']}."),
            caveats=["Narrative generation failed; figures are computed directly from postings."])


def _markdown(b: MarketBrief) -> str:
    c = b.compensation
    pay = (f"{c['median']:,} {c['currency']}/yr (p25 {c['p25']:,}, p75 {c['p75']:,})"
           if c.get("median") and c.get("p25") else
           f"Median {c['median']:,} {c['currency']}/yr" if c.get("median")
           else "Not enough pay data to report")
    lines = [f"# Market brief: {b.role} in {b.location}",
             f"_Generated {b.generated_at}_", "", b.summary, "",
             "## Demand",
             f"- Postings analysed: {b.posting_count} (confidence: {b.confidence['demand']})",
             f"- Median posting age: {b.median_age_days} days; {b.posted_last_7_days} posted in last 7 days",
             f"- Hiring outlook: **{b.hiring_outlook}**. {b.outlook_basis}",
             "- Top employers: " + ", ".join(f"{e} ({k})" for e, k in b.top_employers),
             "", "## Compensation",
             f"- {pay}",
             f"- Based on {c['postings_with_pay']} postings with pay ({c['disclosure_share']:.0%}); "
             f"confidence: {b.confidence['compensation']}",
             "", f"## Top skills (confidence: {b.confidence['skills']})"]
    lines += [f"- {s['skill']}: {s['postings']} postings ({s['share']:.0%})" for s in b.top_skills]
    lines += ["", "## Caveats"] + [f"- {x}" for x in b.caveats]
    return "\n".join(lines) + "\n"


def build_brief(state: AgentState):
    a = state["analysis"]
    conf = _confidence(a)
    outlook, basis = _outlook(a)
    comp = dict(a["compensation"])
    if conf["compensation"] == "insufficient":
        comp["median"] = comp["p25"] = comp["p75"] = None

    facts = {"role": state["role"], "location": state["location"],
             "n_postings": a["n_postings"], "hiring_outlook": outlook,
             "outlook_basis": basis, "median_age_days": a["demand"]["median_age_days"],
             "top_employers": a["demand"]["top_employers"][:5],
             "compensation": comp, "top_skills": a["skills"]["top"][:8],
             "confidence": conf}
    nar = _narrative(facts)
    nar.caveats.append("Job-board descriptions are truncated to about 500 characters, so skill counts are likely understated.")
    brief = MarketBrief(
        role=state["role"], location=state["location"],
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        posting_count=a["n_postings"], hiring_outlook=outlook, outlook_basis=basis,
        median_age_days=a["demand"]["median_age_days"],
        posted_last_7_days=a["demand"]["posted_last_7_days"],
        top_employers=a["demand"]["top_employers"], compensation=comp,
        top_skills=a["skills"]["top"], confidence=conf,
        summary=nar.summary, caveats=nar.caveats, notes=state.get("notes", []))

    os.makedirs("output", exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", f"{state['role']}-{state['location']}".lower()).strip("-")
    jp, mp = f"output/{slug}.json", f"output/{slug}.md"
    brief.files = [jp, mp]
    with open(jp, "w") as f:
        f.write(brief.model_dump_json(indent=2))
    with open(mp, "w") as f:
        f.write(_markdown(brief))
    return {"brief": brief.model_dump(mode="json")}