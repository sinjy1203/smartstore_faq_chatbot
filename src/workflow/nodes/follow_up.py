from collections.abc import AsyncGenerator

from ..clients import get_openai_client
from ..models import NodeResult, NodeState, StreamResponse
from ..price import calculate_price
from .base import BaseNode

SYSTEM_TEMPLATE = """You are a Naver SmartStore FAQ chatbot assistant. Your task is to suggest follow-up questions that YOU (the chatbot) can ask the user to offer additional help.

## Answer Guidelines
1. Generate 2-3 follow-up questions that the chatbot asks the user
2. Questions should offer additional assistance related to the current topic
3. If the user's question was not related to SmartStore, suggest questions that guide them toward SmartStore topics
4. Write questions in Korean
5. Questions should be helpful and service-oriented (e.g., "~안내해드릴까요?", "~필요하신가요?")

## Examples
- 등록에 필요한 서류 안내해드릴까요?
- 등록 절차는 얼마나 오래 걸리는지 안내가 필요하신가요?
- 배송 설정 방법도 안내해드릴까요?
- 음식도 스토어 등록이 가능한지 궁금하신가요?

## Answer Format
- [Follow-up question 1]
- [Follow-up question 2]
"""

USER_TEMPLATE = """# User Question
{user_message}

# Assistant Answer
{assistant_message}
"""


class FollowUpNode(BaseNode):
    node_key = "follow_up"

    def __init__(self, llm: str = "gpt-4o-mini", temperature: float = 0.7):
        self.llm = llm
        self.temperature = temperature

    async def run(self, state: NodeState) -> AsyncGenerator[StreamResponse, None]:
        client = get_openai_client()

        system_prompt = SYSTEM_TEMPLATE
        user_prompt = USER_TEMPLATE.format(
            user_message=state.user_message,
            assistant_message=state.assistant_message,
        )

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
        yield StreamResponse(
            type="stream_chunk",
            node_key=self.node_key,
            value="\n\n",
        )
        state.assistant_message += "\n\n"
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
            next_node_key="end",
        )
