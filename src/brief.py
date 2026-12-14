import json, os, re
from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage

from src.state import AgentState
from src.llm import structured_call

Level = Literal["high", "medium", "low", "insufficient"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class Narrative(BaseModel):
    summary: str = Field(description="2-3 sentence summary using ONLY the given numbers")
    hiring_outlook: Outlook = Field(description=(
        "Favourable = plenty of talent relative to demand; Competitive = many employers "
        "chasing the same profile; Hard to fill = scarce talent or high demand"))
    outlook_reason: str = Field(description="One line justifying the outlook from the given facts")
    recommended_title: str = Field(description="Best job title to advertise, from the given role/titles")
    caveats: list[str] = Field(description="Up to 3 limitations of this data")


class Insight(BaseModel):
    finding: str
    confidence: Level
    postings: int


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    posting_count: int
    summary: str
    insights: list[Insight]
    recommended_title: str
    salary_band: str
    lead_skills: list[str]
    hiring_outlook: Outlook
    outlook_reason: str
    posting_momentum: str
    momentum_basis: str
    median_age_days: float | None
    posted_last_7_days: int
    top_employers: list[tuple[str, int]]
    compensation: dict
    top_skills: list[dict]
    confidence: dict[str, Level]
    caveats: list[str]
    run_notes: list[str] = []
    files: list[str] = []


def _confidence(a: dict) -> dict:
    n = a["n_postings"]
    pay_n = a["compensation"]["postings_with_pay"]
    demand = "high" if n >= 60 else "medium" if n >= 30 else "low"
    comp = ("insufficient" if pay_n < 3 else "low" if pay_n < 8
            else "medium" if pay_n < 20 else "high")
    coverage = a["skills"]["postings_with_skills"] / n if n else 0
    # capped at medium: job-board descriptions are often truncated
    skills = "low" if (a["batches"]["failed"] or coverage < 0.5) else "medium"
    return {"demand": demand, "compensation": comp, "skills": skills}


def _momentum(a: dict, window_days: int) -> tuple[str, str]:
    n, last7 = a["n_postings"], a["demand"]["posted_last_7_days"]
    if n < 10:
        return "unclear", f"Only {n} postings, too few to judge momentum."
    expected = min(1.0, 7 / window_days)
    share = last7 / n
    label = ("strong" if share >= 1.8 * expected
             else "steady" if share >= 0.8 * expected else "cooling")
    return label, (f"{last7} of {n} postings ({share:.0%}) were posted in the last 7 days of a "
                   f"{window_days}-day window; an even spread would be about {expected:.0%}. "
                   "This is a heuristic.")


def _salary_band(c: dict) -> str:
    if c.get("p25") and c.get("p75"):
        return f"{c['p25']:,} to {c['p75']:,} {c['currency']}/yr (middle 50%, median {c['median']:,})"
    if c.get("median"):
        return f"around {c['median']:,} {c['currency']}/yr (thin data)"
    return "Insufficient pay data to recommend a band"


def _insights(a: dict, conf: dict) -> list[Insight]:
    n, d, c, s = a["n_postings"], a["demand"], a["compensation"], a["skills"]
    out = [Insight(finding=f"{n} relevant postings; median age {d['median_age_days']} days; "
                           f"{d['posted_last_7_days']} posted in the last 7 days.",
                   confidence=conf["demand"], postings=n)]
    if d["top_employers"]:
        e, k = d["top_employers"][0]
        out.append(Insight(finding=f"Top employer is {e} with {k} postings.",
                           confidence=conf["demand"], postings=k))
    out.append(Insight(
        finding=(f"Pay is disclosed in {c['disclosure_share']:.0%} of postings."
                 if c["postings_with_pay"] else "No postings disclose pay."),
        confidence=conf["compensation"], postings=c["postings_with_pay"]))
    if s["top"]:
        t = s["top"][0]
        out.append(Insight(
            finding=f"{t['skill']} is the most requested skill ({t['share']:.0%} of postings with skills).",
            confidence=conf["skills"], postings=t["postings"]))
    return out


def _narrative(facts: dict) -> Narrative:
    prompt = ("You write a short labour-market brief. Use ONLY the facts provided; never invent numbers. "
              "If compensation confidence is 'insufficient', say pay data is too sparse for a range. "
              "Choose hiring_outlook from demand volume, recency, employer concentration and pay evidence. "
              "If the search was broadened (broaden_retries > 0) or postings are few, say the evidence is thin.")
    try:
        return structured_call(Narrative, [SystemMessage(prompt),
                               HumanMessage(json.dumps(facts, default=str))])
    except Exception:
        return Narrative(
            summary=f"{facts['n_postings']} recent postings were found for this role and location.",
            hiring_outlook="Competitive",
            outlook_reason="Default outlook: narrative generation failed, so no judgement was made.",
            recommended_title=facts["role"],
            caveats=["Narrative generation failed; figures are computed directly from postings."])


def _markdown(b: MarketBrief) -> str:
    L = [f"# Market brief: {b.role} in {b.location}", f"_Generated {b.generated_at}_", "",
         "## Summary", b.summary, "",
         f"## Hiring outlook: {b.hiring_outlook}", b.outlook_reason, "",
         f"_Posting momentum: {b.posting_momentum}. {b.momentum_basis}_", "",
         "## Insights"]
    L += [f"- {i.finding} (confidence: {i.confidence}, {i.postings} postings)" for i in b.insights]
    L += ["", "## Recommendations",
          f"- Suggested job title: {b.recommended_title}",
          f"- Salary band: {b.salary_band}",
          "- Lead the job description with: " + (", ".join(b.lead_skills) or "n/a"),
          "", "## Top employers", ", ".join(f"{e} ({k})" for e, k in b.top_employers) or "n/a",
          "", f"## Top skills (confidence: {b.confidence['skills']})"]
    L += [f"- {s['skill']}: {s['postings']} postings ({s['share']:.0%})" for s in b.top_skills]
    L += ["", "## Caveats"] + [f"- {x}" for x in b.caveats]
    L += ["", "## Run notes"] + [f"- {x}" for x in b.run_notes]
    return "\n".join(L) + "\n"


def build_brief(state: AgentState):
    a = state["analysis"]
    conf = _confidence(a)
    window = state["plan"]["max_days_old"]
    retries = state.get("fetch_retries", 0)
    momentum, basis = _momentum(a, window)
    comp = dict(a["compensation"])
    if conf["compensation"] == "insufficient":
        comp["median"] = comp["p25"] = comp["p75"] = None

    facts = {"role": state["role"], "location": state["location"],
             "title_variants": state["plan"]["title_variants"],
             "n_postings": a["n_postings"], "search_window_days": window,
             "broaden_retries": retries, "posting_momentum": momentum,
             "median_age_days": a["demand"]["median_age_days"],
             "posted_last_7_days": a["demand"]["posted_last_7_days"],
             "top_employers": a["demand"]["top_employers"][:5],
             "compensation": comp, "top_skills": a["skills"]["top"][:8],
             "confidence": conf}
    nar = _narrative(facts)
    nar.caveats.append("Job-board descriptions are truncated to about 500 characters, "
                       "so skill counts are likely understated.")
    if retries:
        nar.caveats.append(f"The search was broadened {retries} time(s) (window {window} days; titles: "
                           f"{', '.join(state['plan']['title_variants'])}), "
                           "so some postings may be only loosely related.")

    run_notes = list(state.get("notes", []))
    run_notes.append(f"Postings analysed: {a['n_postings']} "
                     f"(batches failed: {a['batches']['failed']}/{a['batches']['total']}).")
    for r in state.get("qa", []):
        if isinstance(r, dict):
            q = r.get("question") or r.get("questions") or r.get("q")
            ans = r.get("answer") or r.get("answers") or r.get("a")
            if q is None and ans is None:
                q, ans = "clarification", r
        else:
            q, ans = "clarification", r
        run_notes.append(f"Asked: {q} | Answered: {ans}")

    brief = MarketBrief(
        role=state["role"], location=state["location"],
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        posting_count=a["n_postings"], summary=nar.summary,
        insights=_insights(a, conf), recommended_title=nar.recommended_title,
        salary_band=_salary_band(comp),
        lead_skills=[s["skill"] for s in a["skills"]["top"][:5]],
        hiring_outlook=nar.hiring_outlook, outlook_reason=nar.outlook_reason,
        posting_momentum=momentum, momentum_basis=basis,
        median_age_days=a["demand"]["median_age_days"],
        posted_last_7_days=a["demand"]["posted_last_7_days"],
        top_employers=a["demand"]["top_employers"], compensation=comp,
        top_skills=a["skills"]["top"], confidence=conf,
        caveats=nar.caveats, run_notes=run_notes)

    os.makedirs("output", exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", f"{state['role']}-{state['location']}".lower()).strip("-")
    jp, mp = f"output/{slug}.json", f"output/{slug}.md"
    brief.files = [jp, mp]
    with open(jp, "w") as f:
        f.write(brief.model_dump_json(indent=2))
    with open(mp, "w") as f:
        f.write(_markdown(brief))
    return {"brief": brief.model_dump(mode="json")}