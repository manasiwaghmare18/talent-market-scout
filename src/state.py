import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    # intake
    role: str
    location: str
    details: dict                      # seniority, work mode, currency
    # clarify loop
    is_clear: bool
    questions: list[str]
    qa: Annotated[list[dict], operator.add]   # every question/answer round
    clarify_rounds: int
    # plan and fetch (used in later steps)
    plan: dict
    postings: list[dict]
    fetch_retries: int
    # analysis and output (later steps)
    analysis: dict
    brief: dict
    
    # assumptions and warnings, appended by any node
    notes: Annotated[list[str], operator.add]
    batch_results: Annotated[list[dict], operator.add]   # one entry per parallel batch