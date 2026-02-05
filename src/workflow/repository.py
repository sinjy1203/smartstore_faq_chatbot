import json
from uuid import UUID

from ..database import get_pool
from .models import NodeResult, NodeState


async def insert_chat_turn(
    chat_turn_id: UUID,
    session_id: UUID,
    user_message: str,
) -> None:
    pool = get_pool()
    await pool.execute(
        """
        INSERT INTO chat_turns (id, session_id, user_message, created_at, updated_at)
        VALUES ($1, $2, $3, NOW() AT TIME ZONE 'UTC', NOW() AT TIME ZONE 'UTC')
        """,
        chat_turn_id,
        session_id,
        user_message,
    )


async def update_chat_turn_assistant_message(
    chat_turn_id: UUID,
    assistant_message: str,
) -> None:
    pool = get_pool()
    await pool.execute(
        """
        UPDATE chat_turns
        SET assistant_message = $1, updated_at = NOW() AT TIME ZONE 'UTC'
        WHERE id = $2
        """,
        assistant_message,
        chat_turn_id,
    )


async def update_chat_turn(
    chat_turn_id: UUID,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    total_tokens: int | None,
    latency_ms: int,
    price: float | None,
) -> None:
    pool = get_pool()
    await pool.execute(
        """
        UPDATE chat_turns
        SET prompt_tokens = $1, completion_tokens = $2, total_tokens = $3,
            latency_ms = $4, price = $5, updated_at = NOW() AT TIME ZONE 'UTC'
        WHERE id = $6
        """,
        prompt_tokens,
        completion_tokens,
        total_tokens,
        latency_ms,
        price,
        chat_turn_id,
    )


async def insert_workflow_node_io(
    node_io_id: UUID,
    chat_turn_id: UUID,
    node_key: str,
    state: NodeState,
) -> None:
    pool = get_pool()
    await pool.execute(
        """
        INSERT INTO workflow_node_io (id, chat_turn_id, node_key, status, input, created_at)
        VALUES ($1, $2, $3, $4, $5, NOW() AT TIME ZONE 'UTC')
        """,
        node_io_id,
        chat_turn_id,
        node_key,
        "in_progress",
        json.dumps(state.model_dump(exclude_none=True)),
    )


async def update_workflow_node_io(
    node_io_id: UUID,
    status: str,
    result: NodeResult,
    error: dict | None,
    latency_ms: int,
) -> None:
    pool = get_pool()
    await pool.execute(
        """
        UPDATE workflow_node_io
        SET status = $1, output = $2, error = $3,
            prompt_tokens = $4, completion_tokens = $5, total_tokens = $6,
            price = $7, latency_ms = $8, finished_at = NOW() AT TIME ZONE 'UTC'
        WHERE id = $9
        """,
        status,
        result.output.model_dump_json(exclude_none=True) if result.output else None,
        json.dumps(error) if error else None,
        result.prompt_tokens,
        result.completion_tokens,
        result.total_tokens,
        result.price,
        latency_ms,
        node_io_id,
    )
