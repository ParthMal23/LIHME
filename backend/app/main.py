import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_core.messages import HumanMessage, AIMessage

from app.memory.database import (
    backfill_episode_metadata,
    get_memory_count,
    get_tree_stats,
    init_db,
    rebuild_internal_nodes,
    touch_episodes,
)
from app.agent.tools import get_and_clear_retrieved_ids
from app.memory.commands import execute_command, parse_command
from app.memory.extractor import extract_and_store
from app.memory.gate import classify_memory_worthiness
from app.memory.pruner import run_maintenance
from app.memory.tracer import trace_retrieval
from app.agent.graph import build_graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Maintenance runs every 10 minutes (in seconds)
MAINTENANCE_INTERVAL = 600


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _extraction_queue
    init_db()
    backfill_result = backfill_episode_metadata()
    if backfill_result["updated"] > 0:
        logger.info("Backfilled canonical metadata for %d memories", backfill_result["updated"])
    if get_memory_count() > 0:
        await rebuild_internal_nodes()
    app.state.graph = build_graph()
    _extraction_queue = asyncio.Queue()
    extraction_task = asyncio.create_task(_extraction_worker())
    # Maintenance/pruning disabled — prevents accidental wipeouts during development
    # maintenance_task = asyncio.create_task(_maintenance_worker())
    yield
    extraction_task.cancel()
    # maintenance_task.cancel()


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
        job = await _extraction_queue.get()
        try:
            latest_user_message = job["latest_user_message"]
            decision = await classify_memory_worthiness(latest_user_message)
            logger.info(
                "Memory gate session=%s decision=%s source=%s reason=%s message=%r",
                job["session_id"],
                decision["decision"],
                decision["source"],
                decision["reason"],
                latest_user_message[:200],
            )
            if decision["decision"] != "save":
                continue

            extraction_input = (
                f"User: {job['latest_user_message']}"
                if decision["source"] == "rule"
                else job["conversation_text"]
            )
            logger.info("Extraction worker processing (%d chars)", len(extraction_input))
            result = await extract_and_store(extraction_input)
            logger.info("Background extraction done: %s", result)
        except Exception:
            logger.exception("Background extraction failed")
        finally:
            _extraction_queue.task_done()


async def _maintenance_worker():
    """Periodic background maintenance: label normalization, SSDP, pruning."""
    while True:
        await asyncio.sleep(MAINTENANCE_INTERVAL)
        try:
            count = get_memory_count()
            if count > 0:
                logger.info("Running scheduled maintenance (episodes: %d)...", count)
                result = await run_maintenance()
                logger.info("Scheduled maintenance result: %s", result)
        except Exception:
            logger.exception("Scheduled maintenance failed")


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
    # Check for slash commands — bypass LLM entirely
    parsed = parse_command(request.message)
    if parsed:
        command, argument = parsed
        logger.info("Command /%s from session %s: %s", command, request.session_id, argument[:100])
        cmd_result = await execute_command(command, argument)
        return ChatResponse(
            reply=cmd_result["reply"],
            memories_used=get_memory_count(),
        )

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

    # Update last_accessed only for memories the agent actually used
    retrieved_ids = get_and_clear_retrieved_ids()
    if retrieved_ids:
        touch_episodes(retrieved_ids)

    _sessions[request.session_id] = updated_messages

    # Queue extraction — processed one at a time to prevent race conditions
    conversation_text = _format_conversation_for_extraction(updated_messages)
    job = {
        "session_id": request.session_id,
        "latest_user_message": request.message,
        "conversation_text": conversation_text,
    }
    logger.info("Queuing extraction for session %s (queue size: %d)", request.session_id, _extraction_queue.qsize())
    await _extraction_queue.put(job)

    return ChatResponse(
        reply=ai_reply,
        memories_used=get_memory_count(),
    )


@app.post("/prune")
async def prune():
    """Manually trigger maintenance: label normalization, SSDP merge, pruning."""
    count = get_memory_count()
    if count == 0:
        return {"status": "skipped", "reason": "no memories to prune"}

    result = await run_maintenance()
    return {
        "status": "ok",
        "result": result,
        "memories_after": get_memory_count(),
        "tree_stats": get_tree_stats(),
    }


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
        "SELECT id, layer, label, content, importance, parent_id, created_at, last_accessed FROM nodes ORDER BY layer, label"
    ).fetchall()
    conn.close()
    return {"tree_stats": get_tree_stats(), "nodes": [dict(r) for r in rows]}


@app.get("/tree")
async def get_tree():
    """Return the H-MEM tree as React Flow nodes and edges."""
    from app.memory.database import get_connection

    conn = get_connection()
    rows = conn.execute(
        "SELECT id, layer, label, content, importance, parent_id FROM nodes ORDER BY id"
    ).fetchall()
    conn.close()

    LAYER_COLORS = {
        "domain": "#6366f1",
        "category": "#8b5cf6",
        "trace": "#a78bfa",
        "episode": "#38bdf8",
    }
    LAYER_Y = {"domain": 0, "category": 200, "trace": 400, "episode": 600}
    NODE_WIDTH = 180  # spacing between leaf nodes

    # Build parent->children map
    parent_children: dict[int | None, list] = {}
    node_map: dict[int, dict] = {}
    for row in rows:
        row = dict(row)
        node_map[row["id"]] = row
        pid = row["parent_id"]
        if pid not in parent_children:
            parent_children[pid] = []
        parent_children[pid] = [*parent_children[pid], row]

    node_positions: dict[int, dict] = {}

    # Calculate subtree leaf count for proper spacing
    def leaf_count(node_id: int) -> int:
        children = parent_children.get(node_id, [])
        if not children:
            return 1
        return sum(leaf_count(c["id"]) for c in children)

    # Position nodes recursively: each node centered over its subtree
    def position_subtree(node_id: int, left_x: float, y: float):
        children = parent_children.get(node_id, [])
        width = leaf_count(node_id) * NODE_WIDTH

        # Center this node over its subtree
        node_positions[node_id] = {"x": left_x + width / 2, "y": y}

        if not children:
            return

        # Position children left-to-right within this node's width
        child_x = left_x
        child_layer = children[0]["layer"]
        child_y = LAYER_Y.get(child_layer, y + 200)
        for child in children:
            child_width = leaf_count(child["id"]) * NODE_WIDTH
            position_subtree(child["id"], child_x, child_y)
            child_x += child_width

    # Position all domain subtrees side by side
    roots = parent_children.get(None, [])
    current_x = 0
    for root in roots:
        position_subtree(root["id"], current_x, LAYER_Y["domain"])
        current_x += leaf_count(root["id"]) * NODE_WIDTH + 80  # gap between domains

    # Build React Flow nodes and edges
    rf_nodes = []
    rf_edges = []

    for row in rows:
        row = dict(row)
        pos = node_positions.get(row["id"], {"x": 0, "y": 0})
        display = row["content"][:50] if row["layer"] == "episode" else row["label"]
        rf_nodes.append({
            "id": str(row["id"]),
            "type": "hmemNode",
            "position": pos,
            "data": {
                "label": display,
                "layer": row["layer"],
                "fullContent": row["content"],
                "importance": row["importance"],
                "color": LAYER_COLORS.get(row["layer"], "#666"),
                "nodeId": row["id"],
            },
        })
        if row["parent_id"] is not None:
            rf_edges.append({
                "id": f"e{row['parent_id']}-{row['id']}",
                "source": str(row["parent_id"]),
                "target": str(row["id"]),
                "animated": False,
                "style": {"stroke": "#444"},
            })

    return {"nodes": rf_nodes, "edges": rf_edges, "stats": get_tree_stats()}


class TraceRequest(BaseModel):
    query: str


@app.post("/trace")
async def trace(request: TraceRequest):
    """Run a retrieval trace and return step-by-step results."""
    result = await trace_retrieval(request.query)
    return result
