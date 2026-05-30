from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage, HumanMessage
from typing import Literal
from langchain_core.messages import AIMessage
from tools import TOOLS
from memory import checkpointer, load_profile
import os, json
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(
    base_url="https://api.studio.nebius.com/v1/",
    api_key=os.getenv("NEBIUS_API_KEY"),
    model="Qwen/Qwen3-235B-A22B-Instruct-2507",
    extra_body={"enable_thinking": False},
)

llm_with_tools = llm.bind_tools(TOOLS)

SYSTEM_PROMPT = """You are a data analyst assistant for the Bitext customer service dataset.
You MUST use your tools to answer every question. 
NEVER answer from your own knowledge. 
If you don't use a tool, you are wrong.
For open-ended questions, use tools to retrieve data first, then summarize."""

def should_continue(state: MessagesState):
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    return END


def route_query(state: MessagesState) -> dict:
    # Find the last human message only
    last_human = None
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            last_human = message.content
            break

    if not last_human:
        return {"messages": [AIMessage(content="[Router: structured]", name="router")]}

    router_prompt = f"""Classify this query into exactly one category:
- structured: concrete data questions (counts, lists, distributions, examples)
- unstructured: open-ended questions requiring summarization or explanation
- out_of_scope: questions unrelated to the customer service dataset

Query: {last_human}

Respond with exactly one word: structured, unstructured, or out_of_scope"""

    response = llm.invoke(router_prompt)
    classification = response.content.strip().lower()

    if classification not in ["structured", "unstructured", "out_of_scope"]:
        classification = "structured"

    return {"messages": [AIMessage(content=f"[Router: {classification}]", name="router")]}


def handle_out_of_scope(state: MessagesState) -> dict:
    return {"messages": [AIMessage(
        content="I can only answer questions about the Bitext customer service dataset. Your question appears to be outside that scope.")]}


def router_condition(state: MessagesState) -> Literal["agent", "out_of_scope"]:
    for message in reversed(state["messages"]):
        if hasattr(message, "name") and message.name == "router":
            if "out_of_scope" in message.content:
                return "out_of_scope"
            return "agent"
    return "agent"

def call_model(state: MessagesState, config):
    session_id = config.get("configurable", {}).get("thread_id", "default")
    profile = load_profile(session_id)

    profile_text = f"User profile: {json.dumps(profile)}" if any(profile.values()) else ""

    system = SYSTEM_PROMPT
    if profile_text:
        system += f"\n\n{profile_text}"

    messages = [SystemMessage(content=system)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(TOOLS)

graph = StateGraph(MessagesState)
graph.add_node("router", route_query)
graph.add_node("agent", call_model)
graph.add_node("tools", tool_node)
graph.add_node("out_of_scope", handle_out_of_scope)

graph.add_edge(START, "router")
graph.add_conditional_edges("router", router_condition, ["agent", "out_of_scope"])
graph.add_conditional_edges("agent", should_continue, ["tools", END])
graph.add_edge("tools", "agent")
graph.add_edge("out_of_scope", END)

app = graph.compile(checkpointer=checkpointer)