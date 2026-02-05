import time
import uuid
from collections.abc import AsyncGenerator
from uuid import UUID

from . import repository
from .models import NodeResult, NodeState, StreamResponse
from .nodes import BaseNode, ClassifierNode, FollowUpNode, GeneratorNode, RetrieverNode


class EvalPipeline:
    def __init__(self):
        self.nodes: dict[str, BaseNode] = {
            RetrieverNode.node_key: RetrieverNode(),
            GeneratorNode.node_key: GeneratorNode(llm="gpt-4o-mini", temperature=0.7, next_node_key="end"),
        }
        self.start_node_key = RetrieverNode.node_key

    async def run(self, user_message: str) -> NodeState:
        state = NodeState(user_message=user_message)
        current_node_key = self.start_node_key

        while current_node_key != "end":
            node = self.nodes[current_node_key]
            async for response in node.run(state):
                if response.type == "node_result":
                    result: NodeResult = response.value
                    current_node_key = response.next_node_key
                    state = result.output

        return state


class ChatPipeline:
    def __init__(self):
        self.nodes: dict[str, BaseNode] = {
            ClassifierNode.node_key: ClassifierNode(llm="gpt-4o-mini", temperature=0),
            RetrieverNode.node_key: RetrieverNode(),
            GeneratorNode.node_key: GeneratorNode(llm="gpt-4o-mini", temperature=0.7),
            FollowUpNode.node_key: FollowUpNode(llm="gpt-4o-mini", temperature=0.7),
        }
        self.start_node_key = ClassifierNode.node_key

    async def stream(self, chat_turn_id: UUID, user_message: str) -> AsyncGenerator[StreamResponse, None]:
        start_time = time.perf_counter()
        state: NodeState = NodeState(user_message=user_message)
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_total_tokens = 0
        total_price = 0.0

        current_node_key = self.start_node_key

        while current_node_key != "end":
            node = self.nodes[current_node_key]
            async for response in self._run_node(chat_turn_id, node, state):
                if response.type == "node_result":
                    result: NodeResult = response.value
                    if result.prompt_tokens:
                        total_prompt_tokens += result.prompt_tokens
                    if result.completion_tokens:
                        total_completion_tokens += result.completion_tokens
                    if result.total_tokens:
                        total_total_tokens += result.total_tokens
                    if result.price:
                        total_price += result.price
                    current_node_key = response.next_node_key
                    state = result.output
                yield response

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        await repository.update_chat_turn(
            chat_turn_id,
            total_prompt_tokens or None,
            total_completion_tokens or None,
            total_total_tokens or None,
            latency_ms,
            total_price or None,
        )

    async def _run_node(
        self, chat_turn_id: UUID, node: BaseNode, state: NodeState
    ) -> AsyncGenerator[StreamResponse, None]:
        node_io_id = uuid.uuid4()
        start_time = time.perf_counter()

        await repository.insert_workflow_node_io(node_io_id, chat_turn_id, node.node_key, state)

        result = NodeResult()
        status = "success"
        error = None

        try:
            async for response in node.run(state):
                if response.type == "node_result":
                    result = response.value
                yield response
        except Exception as e:
            status = "error"
            error = {"type": type(e).__name__, "message": str(e)}
            raise
        finally:
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            await repository.update_workflow_node_io(node_io_id, status, result, error, latency_ms)
