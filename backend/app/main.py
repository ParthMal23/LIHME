import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_core.messages import HumanMessage, AIMessage

from app.memory.database import init_db, get_memory_count, get_tree_stats
from app.memory.extractor import extract_and_store
from app.agent.graph import build_graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _extraction_queue
    init_db()
    app.state.graph = build_graph()
    _extraction_queue = asyncio.Queue()
    worker = asyncio.create_task(_extraction_worker())
    yield
    worker.cancel()


app = FastAPI(title="LIHME - Memory Agent", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    reply: str
    memories_used: int


# In-memory session store
_sessions: dict[str, list] = {}

# Serialize extractions so they don't race each other
_extraction_queue: asyncio.Queue | None = None


async def _extraction_worker():
    """Process extraction jobs one at a time, in order."""
    global _extraction_queue
    while True:
        conversation_text = await _extraction_queue.get()
        try:
            logger.info("Extraction worker processing (%d chars)", len(conversation_text))
            result = await extract_and_store(conversation_text)
            logger.info("Background extraction done: %s", result)
        except Exception:
            logger.exception("Background extraction failed")
        finally:
            _extraction_queue.task_done()


def _format_conversation_for_extraction(messages: list) -> str:
    """Convert LangChain messages to plain text for the extraction worker."""
    lines = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            lines = [*lines, f"User: {msg.content}"]
        elif isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            lines = [*lines, f"Assistant: {msg.content}"]
    return "\n".join(lines)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    graph = app.state.graph

    history = _sessions.get(request.session_id, [])
    history = [*history, HumanMessage(content=request.message)]

    result = await graph.ainvoke({"messages": history})

    updated_messages = result["messages"]
    ai_reply = ""
    for msg in reversed(updated_messages):
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            ai_reply = msg.content
            break

    _sessions[request.session_id] = updated_messages

    # Queue extraction — processed one at a time to prevent race conditions
    conversation_text = _format_conversation_for_extraction(updated_messages)
    logger.info("Queuing extraction for session %s (queue size: %d)", request.session_id, _extraction_queue.qsize())
    await _extraction_queue.put(conversation_text)

    return ChatResponse(
        reply=ai_reply,
        memories_used=get_memory_count(),
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "memories_stored": get_memory_count(),
    }


@app.get("/memories")
async def list_memories():
    """Debug endpoint to inspect the H-MEM tree."""
    from app.memory.database import get_connection

    conn = get_connection()
    rows = conn.execute(
        "SELECT id, layer, label, content, importance, parent_id, created_at FROM nodes ORDER BY layer, label"
    ).fetchall()
    conn.close()
    return {"tree_stats": get_tree_stats(), "nodes": [dict(r) for r in rows]}
