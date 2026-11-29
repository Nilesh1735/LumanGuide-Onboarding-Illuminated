"""
Conditional-edge routers for the LangGraph pipeline.
"""

import logging
from typing import Literal

from src.models.state import State

logger = logging.getLogger(__name__)

# After this many rewrites the pipeline answers with what it has instead of
# searching again; without a cap a "no" grade loops until the recursion limit.
MAX_REWRITES = 2


def routing_tool(state: State) -> Literal["retriever", "general_llm", "web_search", "team_navigator"]:
    """Send the query to the node that matches its classified route."""
    route = state.get("route")
    if route == "index":
        return "retriever"
    if route == "team_nav":
        return "team_navigator"
    if route == "general":
        return "general_llm"
    return "web_search"


def doc_tool(state: State) -> Literal["rewrite", "generate"]:
    """Generate when the context was graded relevant or the rewrite budget is spent."""
    score = state.get("binary_score")
    if score == "yes" or state.get("rewrites", 0) >= MAX_REWRITES:
        return "generate"
    logger.info("Context graded not relevant; rewriting the query.")
    return "rewrite"


def rewrite_router(state: State) -> Literal["retriever", "team_navigator"]:
    """After a rewrite, return to the lookup node the query started from."""
    if state.get("route") == "team_nav":
        return "team_navigator"
    return "retriever"
