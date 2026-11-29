from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


class WorkflowExecutionState(TypedDict, total=False):
    """State schema for the LangGraph orchestrator."""

    messages: Annotated[list[AnyMessage], add_messages]
    latest_query: str
    route: Optional[str]
    binary_score: Optional[str]
    guardrail_blocked: str
    consecutive_errors: int
    # How many times the query has been rewritten; caps the grade -> rewrite loop.
    rewrites: int
    # Passages the answer was built from: [{"source": str, "snippet": str}].
    sources: list[dict]


# Alias used by the routing helpers in graph_tools.py
State = WorkflowExecutionState
