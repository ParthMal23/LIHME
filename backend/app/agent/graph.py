from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage
from langgraph.graph import MessagesState, StateGraph, END
from langgraph.prebuilt import ToolNode

from app.core.config import CHAT_MODEL, OLLAMA_BASE_URL
from app.agent.tools import search_memory

SYSTEM_PROMPT = SystemMessage(content="""You are a personal AI assistant with long-term memory.

You have one tool:
- search_memory: Search your memory for facts about the user.

Guidelines:
- ALWAYS call search_memory at the start of a conversation to recall context about the user.
- When the user shares personal info, acknowledge it naturally. Memory is saved automatically in the background — you do not need to save anything yourself.
- When you retrieve memories, use them naturally without saying "according to my memory."
- Be conversational and concise.
""")

TOOLS = [search_memory]


def _create_model():
    return ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.7,
    ).bind_tools(TOOLS)


async def agent_node(state: MessagesState):
    """The main agent reasoning node."""
    model = _create_model()
    messages = [SYSTEM_PROMPT, *state["messages"]]
    response = await model.ainvoke(messages)
    return {"messages": [response]}


def should_continue(state: MessagesState) -> str:
    """Route to tools if the last message has tool calls, otherwise end."""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END


def build_graph():
    """Build and compile the LangGraph agent."""
    tool_node = ToolNode(TOOLS)

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()
