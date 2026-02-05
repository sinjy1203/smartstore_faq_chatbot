import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv(".env.local", override=True)

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

COLLECTION_NAME = "smartstore_faq"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536

BATCH_SIZE = 100


def load_jsonl(file_path: Path) -> list[dict]:
    rows = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def get_embeddings(client: OpenAI, texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
    return [item.embedding for item in response.data]


def create_points(rows: list[dict], embeddings: list[list[float]]) -> list[PointStruct]:
    points = []
    for row, embedding in zip(rows, embeddings, strict=True):
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "question": row["question"],
                "answer": row["answer"],
                "categories": row["categories"],
            },
        )
        points.append(point)
    return points


def main():
    data_path = Path(__file__).parent.parent / "data" / "faq.jsonl"
    faq_data = load_jsonl(data_path)
    print(f"Loaded {len(faq_data)} FAQ items")

    openai_client = OpenAI(api_key=OPENAI_API_KEY)

    qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    if not qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIMENSION, distance=Distance.COSINE),
        )
        print(f"Created collection: {COLLECTION_NAME}")
    else:
        print(f"Collection {COLLECTION_NAME} already exists")

    total_uploaded = 0

    for i in range(0, len(faq_data), BATCH_SIZE):
        batch_rows = faq_data[i : i + BATCH_SIZE]
        batch_questions = [row["question"] for row in batch_rows]

        embeddings = get_embeddings(openai_client, batch_questions)
        batch_points = create_points(batch_rows, embeddings)

        qdrant_client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
        total_uploaded += len(batch_points)
        print(f"Uploaded {total_uploaded}/{len(faq_data)} items")

    print(f"Done. Total uploaded: {total_uploaded} points")


if __name__ == "__main__":
    main()
