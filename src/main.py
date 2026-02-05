import os
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .database import close_pool, init_pool
from .workflow import repository
from .workflow.pipeline import ChatPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_pool(os.getenv("POSTGRES_URL"))
    yield
    await close_pool()


app = FastAPI(lifespan=lifespan)
pipeline = ChatPipeline()


class ChatRequest(BaseModel):
    session_id: uuid.UUID
    user_message: str


@app.post("/chat")
async def chat(request: ChatRequest):
    chat_turn_id = uuid.uuid4()
    await repository.insert_chat_turn(chat_turn_id, request.session_id, request.user_message)

    async def event_stream():
        full_response = ""
        async for response in pipeline.stream(chat_turn_id, request.user_message):
            if response.type == "stream_chunk":
                full_response += response.value
                yield f"data: {response.value}\n\n"

        yield "data: [DONE]\n\n"
        await repository.update_chat_turn_assistant_message(chat_turn_id, full_response)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
