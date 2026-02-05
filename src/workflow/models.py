from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class BaseConfigModel(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, arbitrary_types_allowed=True)


class Document(BaseConfigModel):
    question: str
    answer: str
    score: float


class NodeState(BaseConfigModel):
    user_message: str = Field(...)
    assistant_message: str = Field(default="")
    documents: list[Document] | None = Field(default=None)
    is_smartstore_related: bool | None = Field(default=None)


class NodeResult(BaseConfigModel):
    output: NodeState | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    price: float | None = None


class StreamResponse(BaseConfigModel):
    type: Literal["node_result", "stream_chunk"]
    node_key: str = Field(...)
    value: NodeResult | str = Field(...)
    next_node_key: str | None = Field(default=None)
