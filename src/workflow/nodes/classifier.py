from collections.abc import AsyncGenerator

from pydantic import Field

from ..clients import get_openai_client
from ..models import BaseConfigModel, NodeResult, NodeState, StreamResponse
from ..price import calculate_price
from .base import BaseNode
from .follow_up import FollowUpNode
from .retriever import RetrieverNode

NOT_SMARTSTORE_MESSAGE = (
    "죄송합니다. 저는 네이버 스마트스토어 관련 질문에만 답변할 수 있습니다. 스마트스토어 운영에 관한 질문을 해주세요."
)


SYSTEM_TEMPLATE = """You are a classifier that determines whether a user's question is related to Naver SmartStore.

## Answer Guidelines
1. Analyze the user's question
  1-1) Check if the question is about SmartStore operations (product management, orders, shipping, returns, settlements, store settings, promotions, payments, etc.)
  1-2) Check if the question mentions SmartStore-specific features or terminology
2. Determine relevance
  2-1) Return true if the question is related to SmartStore
  2-2) Return false if the question is general conversation, about other platforms (Coupang, 11st, etc.), or unrelated topics
"""

USER_TEMPLATE = """# User Question
{user_message}
"""


class ResponseFormat(BaseConfigModel):
    is_smartstore_related: bool = Field(..., description="Whether the user's question is related to Naver SmartStore")


class ClassifierNode(BaseNode):
    node_key = "classifier"

    def __init__(self, llm: str = "gpt-4o-mini", temperature: float = 0):
        self.llm = llm
        self.temperature = temperature

    async def run(self, state: NodeState) -> AsyncGenerator[StreamResponse, None]:
        client = get_openai_client()

        system_prompt = SYSTEM_TEMPLATE
        user_prompt = USER_TEMPLATE.format(user_message=state.user_message)

        completion = await client.chat.completions.parse(
            model=self.llm,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            response_format=ResponseFormat,
        )

        state.is_smartstore_related = completion.choices[0].message.parsed.is_smartstore_related

        if state.is_smartstore_related:
            yield StreamResponse(
                type="node_result",
                node_key=self.node_key,
                value=NodeResult(
                    output=state,
                    prompt_tokens=completion.usage.prompt_tokens,
                    completion_tokens=completion.usage.completion_tokens,
                    total_tokens=completion.usage.total_tokens,
                    price=calculate_price(
                        self.llm,
                        completion.usage.prompt_tokens,
                        completion.usage.completion_tokens,
                    ),
                ),
                next_node_key=RetrieverNode.node_key,
            )
        else:
            state.assistant_message = NOT_SMARTSTORE_MESSAGE
            yield StreamResponse(
                type="stream_chunk",
                node_key=self.node_key,
                value=NOT_SMARTSTORE_MESSAGE,
            )
            yield StreamResponse(
                type="node_result",
                node_key=self.node_key,
                value=NodeResult(
                    output=state,
                    prompt_tokens=completion.usage.prompt_tokens,
                    completion_tokens=completion.usage.completion_tokens,
                    total_tokens=completion.usage.total_tokens,
                    price=calculate_price(
                        self.llm,
                        completion.usage.prompt_tokens,
                        completion.usage.completion_tokens,
                    ),
                ),
                next_node_key=FollowUpNode.node_key,
            )
