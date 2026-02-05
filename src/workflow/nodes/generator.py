from collections.abc import AsyncGenerator

from ..clients import get_openai_client
from ..models import Document, NodeResult, NodeState, StreamResponse
from ..price import calculate_price
from .base import BaseNode
from .follow_up import FollowUpNode

SYSTEM_TEMPLATE = """You are a Naver SmartStore FAQ chatbot assistant. Your task is to answer user questions based on the provided FAQ documents.

## Answer Guidelines
1. Reference the FAQ documents provided in the context
2. Write clear and easy-to-understand responses in Korean
3. If the FAQ documents don't contain relevant information, provide a general helpful response
4. Use step-by-step explanations when appropriate
"""

USER_TEMPLATE = """# Reference FAQ Documents
{context}

# User Question
{user_message}
"""


class GeneratorNode(BaseNode):
    node_key = "generator"

    def __init__(self, llm: str = "gpt-4o-mini", temperature: float = 0.7, next_node_key: str = FollowUpNode.node_key):
        self.llm = llm
        self.temperature = temperature
        self.next_node_key = next_node_key

    async def run(self, state: NodeState) -> AsyncGenerator[StreamResponse, None]:
        client = get_openai_client()

        context = self._build_context(state.documents)
        system_prompt = SYSTEM_TEMPLATE
        user_prompt = USER_TEMPLATE.format(context=context, user_message=state.user_message)

        response = await client.chat.completions.create(
            model=self.llm,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            stream=True,
            stream_options={"include_usage": True},
        )

        usage = None
        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                state.assistant_message += content
                yield StreamResponse(
                    type="stream_chunk",
                    node_key=self.node_key,
                    value=content,
                )
            if chunk.usage:
                usage = chunk.usage

        yield StreamResponse(
            type="node_result",
            node_key=self.node_key,
            value=NodeResult(
                output=state,
                prompt_tokens=usage.prompt_tokens if usage else None,
                completion_tokens=usage.completion_tokens if usage else None,
                total_tokens=usage.total_tokens if usage else None,
                price=(
                    calculate_price(
                        self.llm,
                        usage.prompt_tokens,
                        usage.completion_tokens,
                    )
                    if usage
                    else None
                ),
            ),
            next_node_key=self.next_node_key,
        )

    def _build_context(self, documents: list[Document]) -> str:
        if not documents:
            return "No relevant FAQ documents found."
        context_parts = []
        for i, doc in enumerate(documents, 1):
            context_parts.append(f"Q{i}: {doc.question}\nA{i}: {doc.answer}")
        return "\n\n".join(context_parts)
