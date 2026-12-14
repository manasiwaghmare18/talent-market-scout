# Talent Market Scout: write-up

## 1. Architecture

The agent is a LangGraph `StateGraph` over a typed `AgentState` (`src/state.py`).

| Field group | Fields | Purpose |
|---|---|---|
| Request | `role`, `location`, `details` | What the user asked for; refined by clarification |
| Clarify loop | `is_clear`, `questions`, `qa`, `clarify_rounds` | Whether to pause, current questions, history of Q&A rounds, a cap on rounds |
| Search | `plan`, `postings`, `fetch_retries` | Search plan, de-duplicated postings, broaden attempts used (max 2) |
| Results | `analysis`, `brief` | Merged numbers and the final structured brief |
| Shared channels | `notes`, `batch_results` | Append-only (`operator.add`) so any node, and parallel batches, can write safely |

Flow:
intake -> check_clarity -> (ask_user | plan_search) -> fetch_postings
-> (broaden_search | prepare_analysis) -> analyse_batch (parallel, Send)
-> merge_analysis -> build_brief -> END


Both routing decisions are conditional edges inside the graph: "request clear?" and "enough
postings?".

Why this shape:
- **Numbers are computed in code, language is written by the model.** Counts, medians,
  percentiles, pay normalisation and confidence levels are deterministic, so each figure traces
  to real postings. The LLM extracts skills per posting and writes the summary, outlook and
  suggested title from those computed facts.
- **Append-only reducers** let parallel batch nodes and any other node record notes and
  results without overwriting each other.
- **Structured output everywhere.** Clarification, per-batch analysis and the narrative all use
  Pydantic models, with a safe fallback when the model fails.

## 2. Human-in-the-loop

`ask_user` calls `interrupt({"questions": ...})`. The graph stops and returns control to the
caller, which shows the questions (terminal or Streamlit form). State is held by the
`MemorySaver` checkpointer under a `thread_id`. The caller resumes with
`Command(resume=answer)` on the same thread; the answer is appended to `qa`, the round counter
increases, and the graph goes back to `check_clarity`, which can accept the answer or ask
again. It asks at most 2 rounds. If the request is still vague, it proceeds with a best guess
and records that in the run notes. Clear requests skip the pause.

## 3. Confidence and outlook

- **Demand:** high at 60+ postings, medium at 30+, otherwise low.
- **Compensation:** insufficient with fewer than 3 postings with pay, low under 8, medium under
  20, otherwise high. When insufficient, no salary range is reported.
- **Skills:** capped at medium, because job descriptions are truncated; low when fewer than half
  of postings yield skills or any batch fails.
- **Hiring outlook:** exactly one of Favourable, Competitive or Hard to fill, with a one-line
  reason. Posting momentum (share posted in the last 7 days against an even spread over the
  search window) is reported separately as a heuristic and is not the outlook.

These thresholds are judgement calls tuned for a sample of about 100 postings, not statistics.

## 4. Failure modes (what it gets wrong)

- **Variants are only partly merged.** "AI" and "Artificial Intelligence" are counted
  separately, as are "Oracle" and "Oracle Corporation", so counts for those items are
  understated.
- **Recency is biased.** Results are fetched newest-first and capped near 200, so the
  "posted in the last 7 days" share is inflated (for example 97 of 97 in one run).
- **Truncated descriptions** (about 500 characters) understate skills, which is why skills
  confidence is capped.
- **Pay is sparse in some markets.** The Bangalore run had pay in 2 of 65 postings, so the brief
  correctly withheld a range, but gives the user less to act on.
- **Relevance is keyword-based.** A "Data Analyst" search returned data-engineering style skills
  and a few unrelated ones.
- **Broadening can admit unrelated postings.** A niche-role test (marine biologist) returned
  pharma and consumer-goods ads after two broadenings. The brief says the search was broadened
  and that results may be loosely related, but does not filter them out.
- **The outlook is an LLM judgement** from computed figures and can vary between runs.
- **Memory is in-process.** `MemorySaver` loses a paused run if the process restarts.
- **Untested edge cases.** Rate limits, timeouts and vague answers have limited handling and
  were not tested systematically.

## 5. What's next

- Normalise skills and employers with an alias table or an embedding-based merge.
- Score relevance with an LLM or embeddings instead of keywords, and drop off-topic postings
  after broadening.
- Page through results across the date window to remove the recency bias.
- Add a second pause so the user can approve or edit the search plan before fetching.
- Use a persistent checkpointer and a LangGraph Store to remember preferences such as currency.
- Add retries and a fallback model for malformed structured output, plus automated tests for
  API errors, rate limits and very large result sets.

  
