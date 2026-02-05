from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from typing import Any

from ..models import StreamResponse


class BaseNode(ABC):
    node_key: str

    @abstractmethod
    async def run(self, input_data: dict[str, Any]) -> AsyncGenerator[StreamResponse, None]:
        pass
