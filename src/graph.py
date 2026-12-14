from src.nodes_fetch import plan_search, fetch_postings, route_after_fetch, broaden_search
from src.nodes_analysis import prepare_analysis, fan_out, analyse_batch, merge_analysis
from src.brief import build_brief

from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

from src.state import AgentState
from src.schemas import Clarification
from src.llm import structured_call


MAX_CLARIFY_ROUNDS = 2


CLARITY_PROMPT = """You check hiring requests for a job-market analysis tool.
A request is CLEAR only if the role is specific enough to search real job ads
(e.g. 'Engineer' is NOT clear: software, civil, mechanical?) and the location
is a concrete place (e.g. 'Texas' could be the whole state or one city).
A city name is enough location detail: never ask about neighbourhoods, areas or
districts within a city. A well-known professional title such as 'Data Analyst'
is clear.
If unclear, give 1-3 short, targeted questions. Never ask more than 3.
If the user's earlier answers resolve the ambiguity, set is_clear=true and fill
refined_role and refined_location. If an answer is vague, ask once more or state
an assumption in 'assumptions'."""


def intake(state: AgentState):
    return {"clarify_rounds": 0, "fetch_retries": 0, "qa": [], "notes": [],
            "details": state.get("details", {})}


def check_clarity(state: AgentState):
    history = "\n".join(
        f"Q: {r['questions']}\nA: {r['answer']}" for r in state.get("qa", [])
    ) or "none"
    msg = (f"Role: {state['role']}\nLocation: {state['location']}\n"
           f"Details: {state.get('details')}\nPrevious clarifications:\n{history}")
    res = structured_call(Clarification, [SystemMessage(CLARITY_PROMPT), HumanMessage(msg)])

    update = {
        "role": res.refined_role or state["role"],
        "location": res.refined_location or state["location"],
        "is_clear": res.is_clear,
        "questions": res.questions[:3],
    }
    if res.assumptions:
        update["notes"] = [f"Assumption: {a}" for a in res.assumptions]
    if not res.is_clear and state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS:
        update["notes"] = update.get("notes", []) + [
            "Request stayed vague after clarification; proceeded with best-guess role/location."]
    return update


def route_after_clarity(state: AgentState):
    if state.get("is_clear") or state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS:
        return "plan_search"
    return "ask_user"


def ask_user(state: AgentState):
    qs = state["questions"]
    answer = interrupt({"questions": qs})      # graph pauses here until resumed
    return {"qa": [{"questions": qs, "answer": answer}],
            "clarify_rounds": state.get("clarify_rounds", 0) + 1}


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("intake", intake)
    g.add_node("check_clarity", check_clarity)
    g.add_node("ask_user", ask_user)
    g.add_node("plan_search", plan_search)
    g.add_node("fetch_postings", fetch_postings)
    g.add_node("broaden_search", broaden_search)
    g.add_node("prepare_analysis", prepare_analysis)
    g.add_node("analyse_batch", analyse_batch)
    g.add_node("merge_analysis", merge_analysis)
    g.add_node("build_brief", build_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges("check_clarity", route_after_clarity,
                            {"ask_user": "ask_user", "plan_search": "plan_search"})
    g.add_edge("ask_user", "check_clarity")
    g.add_edge("plan_search", "fetch_postings")
    g.add_conditional_edges("fetch_postings", route_after_fetch,
                            {"broaden": "broaden_search", "analyse": "prepare_analysis"})
    g.add_edge("broaden_search", "fetch_postings")
    g.add_conditional_edges("prepare_analysis", fan_out)
    g.add_edge("analyse_batch", "merge_analysis")
    g.add_edge("merge_analysis", "build_brief")
    g.add_edge("build_brief", END)
    return g.compile(checkpointer=MemorySaver())