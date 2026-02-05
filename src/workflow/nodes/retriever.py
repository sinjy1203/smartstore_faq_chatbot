from collections.abc import AsyncGenerator

from ..clients import get_openai_client, get_qdrant_client
from ..models import Document, NodeResult, NodeState, StreamResponse
from .base import BaseNode
from .generator import GeneratorNode

COLLECTION_NAME = "smartstore_faq"
EMBEDDING_MODEL = "text-embedding-3-small"
TOP_K = 5


class RetrieverNode(BaseNode):
    node_key = "retriever"

    async def run(self, state: NodeState) -> AsyncGenerator[StreamResponse, None]:
        openai_client = get_openai_client()
        qdrant_client = get_qdrant_client()

        embedding_response = await openai_client.embeddings.create(
            input=state.user_message,
            model=EMBEDDING_MODEL,
        )
        query_vector = embedding_response.data[0].embedding

        response = await qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=TOP_K,
        )

        documents = [
            Document(
                question=point.payload["question"],
                answer=point.payload["answer"],
                score=point.score,
            )
            for point in response.points
        ]

        state.documents = documents

        yield StreamResponse(
            type="node_result",
            node_key=self.node_key,
            value=NodeResult(output=state),
            next_node_key=GeneratorNode.node_key,
        )
