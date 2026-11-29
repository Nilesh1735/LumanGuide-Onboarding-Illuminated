"""
LangGraph pipeline that answers a question from the document index, the team
roster, the web, or the model alone.

guardrail -> evaluate_query_intent -> one of:
  retriever / team_navigator -> grade -> generate (or rewrite and look again, at most MAX_REWRITES times)
  web_search -> generate
  general_llm
"""

import logging
import os
import re

from langchain_community.tools import TavilySearchResults
from langchain_core.messages import AIMessage
from langchain_core.prompts import PromptTemplate
from langgraph.constants import END, START
from langgraph.graph.state import StateGraph

from src.config.settings import Config
from src.llms.openai import get_llm
from src.models.state import WorkflowExecutionState
from src.rag.guardrail_node import guardrail_node, guardrail_router
from src.rag.retriever_setup import get_retriever
from src.tools.graph_tools import doc_tool, rewrite_router, routing_tool

logger = logging.getLogger(__name__)
config = Config()

TEAM_SOURCE = "team_config.yaml"
_TEAM_INTENT = re.compile(
    r"\b(who (knows|is|owns|works|should|can)|who'?s the (sme|expert|owner)|"
    r"subject matter expert|smes?|codeowners?|team (member|navigator)|"
    r"who to ask|who do i ask|who should i (talk|ask|contact)|"
    r"point of contact|poc for|expert (in|on|for))\b",
    re.IGNORECASE,
)


def _source_of(doc, default: str = "unknown") -> str:
    meta = getattr(doc, "metadata", {}) or {}
    if meta.get("source"):
        return meta["source"]
    return TEAM_SOURCE if meta.get("doc_type") == "team_profile" else default


def _as_context(docs) -> str:
    return "\n\n".join(f"[Source: {_source_of(d)}]\n{d.page_content}" for d in docs)


def _as_sources(docs) -> list[dict]:
    return [{"source": _source_of(d), "snippet": d.page_content[:250]} for d in docs]


def evaluate_query_intent(state: WorkflowExecutionState):
    # The guardrail stores a sanitised copy of the question; prefer it over the raw message.
    question = state.get("latest_query") or state["messages"][-1].content

    if _TEAM_INTENT.search(question):
        logger.info("Routing to team_nav (keyword match).")
        return {"route": "team_nav", "latest_query": question}

    try:
        retriever = get_retriever()
        context = _as_context(retriever.invoke(question)) if retriever else "No documents indexed."
    except Exception:
        logger.exception("Retriever failed during intent evaluation.")
        context = "No context available."

    prompt = PromptTemplate(template=config.prompt("classify_prompt"), input_variables=["question", "context"])
    try:
        # Plain text output: DeepSeek rejects strict response_format schemas.
        decision = (prompt | get_llm()).invoke({"question": question, "context": context}).content.strip().lower()
    except Exception:
        logger.exception("Classification failed; defaulting to the general route.")
        return {"route": "general", "latest_query": question}

    if "team" in decision or "nav" in decision:
        route = "team_nav"
    elif "index" in decision:
        route = "index"
    elif "search" in decision:
        route = "search"
    else:
        route = "general"
    logger.info("Routing to %s.", route)
    return {"route": route, "latest_query": question}


def general_llm(state: WorkflowExecutionState):
    try:
        return {"messages": get_llm().invoke(state["messages"]), "sources": []}
    except Exception:
        logger.exception("General LLM call failed.")
        return {"messages": [AIMessage(content="I can't reach the AI model right now. Please try again shortly.")], "sources": []}


def retriever_node(state: WorkflowExecutionState):
    try:
        retriever = get_retriever()
        if not retriever:
            return {"messages": [AIMessage(content="No documents have been indexed yet.")], "sources": []}
        docs = retriever.invoke(state["latest_query"])
        return {
            "messages": [AIMessage(content=_as_context(docs) or "No relevant documents found.")],
            "sources": _as_sources(docs),
        }
    except Exception:
        logger.exception("Document retrieval failed.")
        return {
            "messages": [AIMessage(content="Document search failed.")],
            "sources": [],
            "consecutive_errors": state.get("consecutive_errors", 0) + 1,
        }


def team_navigator(state: WorkflowExecutionState):
    try:
        retriever = get_retriever()
        if not retriever:
            return {"messages": [AIMessage(content="No team roster has been loaded yet.")], "sources": []}
        docs = retriever.invoke(state["latest_query"])
        team_docs = [d for d in docs if (d.metadata or {}).get("doc_type") == "team_profile"] or docs
        if not team_docs:
            return {"messages": [AIMessage(content="No team members matched this question.")], "sources": []}
        return {"messages": [AIMessage(content=_as_context(team_docs))], "sources": _as_sources(team_docs)}
    except Exception:
        logger.exception("Team navigator lookup failed.")
        return {"messages": [AIMessage(content="Team lookup failed.")], "sources": []}


def grade(state: WorkflowExecutionState):
    prompt = PromptTemplate(template=config.prompt("grading_prompt"), input_variables=["question", "context"])
    try:
        verdict = (prompt | get_llm()).invoke(
            {"question": state["latest_query"], "context": state["messages"][-1].content}
        ).content.strip().lower()
        score = "yes" if "yes" in verdict else "no"
    except Exception:
        logger.warning("Grading failed; treating the context as relevant.")
        score = "yes"
    return {"binary_score": score}


def rewrite_query(state: WorkflowExecutionState):
    query = state["latest_query"]
    rewrites = state.get("rewrites", 0) + 1
    prompt = PromptTemplate(template=config.prompt("rewrite_prompt"), input_variables=["query"])
    try:
        rewritten = (prompt | get_llm()).invoke({"query": query}).content.strip()
        return {"latest_query": rewritten or query, "rewrites": rewrites}
    except Exception:
        logger.exception("Query rewrite failed; keeping the original query.")
        return {"latest_query": query, "rewrites": rewrites}


def generate(state: WorkflowExecutionState):
    key = "navigator_prompt" if state.get("route") == "team_nav" else "generate_prompt"
    prompt = PromptTemplate(template=config.prompt(key), input_variables=["context", "question"])
    try:
        result = (prompt | get_llm()).invoke(
            {"context": state["messages"][-1].content, "question": state["latest_query"]}
        )
        return {"messages": [AIMessage(content=result.content)]}
    except Exception:
        logger.exception("Answer generation failed.")
        return {"messages": [AIMessage(content="I found relevant material but couldn't reach the AI model to write the answer.")]}


def web_search(state: WorkflowExecutionState):
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return {"messages": [AIMessage(content="Web search is not configured (TAVILY_API_KEY is missing).")], "sources": []}
    try:
        results = TavilySearchResults(max_results=3, tavily_api_key=api_key).invoke(state["latest_query"])
        hits = [item for item in results if isinstance(item, dict) and item.get("content")]
        context = "\n\n".join(f"[Source: {item.get('url', 'web')}]\n{item['content']}" for item in hits)
        return {
            "messages": [AIMessage(content=context or "The web search returned no results.")],
            "sources": [{"source": item.get("url", "web"), "snippet": item["content"][:250]} for item in hits],
        }
    except Exception:
        logger.exception("Web search failed.")
        return {"messages": [AIMessage(content="Web search failed.")], "sources": []}


def verify_retry_limit(state: WorkflowExecutionState) -> str:
    if state.get("consecutive_errors", 0) >= 3:
        logger.warning("Stopping after repeated retrieval errors.")
        return "halt_execution"
    return "proceed"


graph = StateGraph(WorkflowExecutionState)

graph.add_node("guardrail", guardrail_node)
graph.add_node("evaluate_query_intent", evaluate_query_intent)
graph.add_node("retriever", retriever_node)
graph.add_node("team_navigator", team_navigator)
graph.add_node("grade", grade)
graph.add_node("rewrite", rewrite_query)
graph.add_node("generate", generate)
graph.add_node("web_search", web_search)
graph.add_node("general_llm", general_llm)

graph.add_edge(START, "guardrail")
graph.add_conditional_edges("guardrail", guardrail_router, {"block": END, "proceed": "evaluate_query_intent"})
graph.add_conditional_edges("evaluate_query_intent", routing_tool)
graph.add_conditional_edges("retriever", verify_retry_limit, {"halt_execution": END, "proceed": "grade"})
graph.add_edge("team_navigator", "grade")
graph.add_conditional_edges("grade", doc_tool)
graph.add_conditional_edges("rewrite", rewrite_router, {"retriever": "retriever", "team_navigator": "team_navigator"})
graph.add_edge("web_search", "generate")
graph.add_edge("generate", END)
graph.add_edge("general_llm", END)

builder = graph.compile()
