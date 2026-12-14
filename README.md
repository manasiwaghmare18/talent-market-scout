# Talent Market Scout

A human-in-the-loop AI agent, built with LangGraph and LangChain, that turns a hiring request
(role + location) into an evidence-backed talent market brief: how many jobs are open, what
they pay, which skills employers want, and how hard the role is to hire for. It uses real
postings from the Adzuna jobs API.

Demo Walkthrough:  https://drive.google.com/file/d/1p6d__JDuveHI36FpNkS8GWKdvetYdFBu/view?usp=drive_link

## How it works
intake -> check_clarity -> (ask_user | plan_search) -> fetch_postings
-> (broaden_search | prepare_analysis) -> analyse_batch (parallel)
-> merge_analysis -> build_brief


1. **Intake and clarify.** An LLM checks whether the role and location are specific enough.
   If not, the graph pauses with 1-3 questions using `interrupt()` and resumes with
   `Command(resume=...)` on the same thread (`MemorySaver` checkpointer). Clear requests skip
   the pause. It asks at most 2 rounds, then proceeds and records the assumption.
2. **Plan and fetch.** The agent drafts a search plan (title variants, location, country,
   date window), fetches postings from Adzuna and removes duplicates.
3. **Enough postings?** If too few are relevant, the search is broadened (wider date window,
   simpler titles, city-level location) at most twice, and the brief says so.
4. **Analyse.** Postings are split into batches and analysed in parallel with LangGraph's
   `Send`, then merged. Counts, pay percentiles and confidence levels are computed in code;
   the LLM extracts skills and writes the narrative.
5. **Brief.** A Pydantic-structured brief is written as JSON and Markdown.

## Brief contents

- Summary
- Insights, each with a confidence tag (high / medium / low / insufficient) and posting count
- Recommendations: suggested job title, salary band, skills to lead the job description with
- Hiring outlook: Favourable / Competitive / Hard to fill, with a one-line reason
- Run notes: questions asked, answers given, assumptions, postings analysed

## Setup

Requirements: Python 3.11+, a free Adzuna API key and a Google Gemini API key.

```bash
git clone [https://github.com/manasiwaghmare18/talent-market-scout.git](https://github.com/manasiwaghmare18/talent-market-scout.git)
cd talent-market-scout
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then add your keys
```

`.env` needs:

GOOGLE_API_KEY=
ADZUNA_APP_ID=
ADZUNA_APP_KEY=


Never commit `.env`.

## Run

Command line:

```bash
python -m src.run_cli "Data Analyst" "Bangalore"
python -m src.run_cli "Engineer" "Texas"      # triggers the clarifying pause
```

Add `--sample` to copy the output files into `samples/`.

Web UI (handles the pause in the browser):

```bash
streamlit run app.py
```

Outputs are saved to `output/<role>-<location>.json` and `.md`.

## Sample runs

- `samples/data-analyst-bangalore.*`: a clear request that goes straight through.
- `samples/software-engineer-austin.*`: "Engineer, Texas" paused for two clarifying
  questions; the questions and answers appear under Run notes.

## Project layout
src/state.py typed AgentState and reducers
src/graph.py graph wiring, clarify loop, human-in-the-loop pause
src/nodes_fetch.py search plan, Adzuna fetch, dedupe, broaden and routing
src/nodes_analysis.py batching, parallel analysis, merge
src/brief.py confidence rules, outlook, Pydantic brief, JSON/Markdown output
src/schemas.py Pydantic models for LLM outputs
src/llm.py structured-output helper
src/run_cli.py command-line runner
app.py Streamlit UI
WRITEUP.md architecture, human-in-the-loop, failure modes, what's next


## Confidence rules

- **Demand:** high with 60+ postings, medium with 30+, otherwise low.
- **Compensation:** insufficient under 3 postings with pay, low under 8, medium under 20,
  otherwise high. With "insufficient", no salary range is reported.
- **Skills:** capped at medium because job descriptions are truncated; low if fewer than half
  the postings yield skills or any batch failed.

## Known limitations

- Adzuna descriptions are truncated (about 500 characters), so skill counts are understated.
- Pay is rarely disclosed in some markets; the brief withholds a range with fewer than 3 pay
  data points.
- Skill and employer variants are only partly merged (for example "AI" vs "Artificial
  Intelligence", "Oracle" vs "Oracle Corporation").
- Postings are fetched newest-first and capped at about 200, so the "posted in the last 7
  days" share is biased upwards.
- Broadening the search can admit loosely related postings; the brief flags this but does not
  filter them out.
- Role relevance is keyword-based, so adjacent roles can slip in (for example
  data-engineering ads in a "Data Analyst" search).
- The hiring outlook is an LLM judgement from computed figures and can vary between runs.
- `MemorySaver` is in-process: a paused run is lost if the process restarts.
- Only the clarification pause exists; the search plan is not shown for approval.

## Tech

LangGraph, LangChain, Pydantic, Google Gemini, Adzuna API, Streamlit, Altair, pandas.


