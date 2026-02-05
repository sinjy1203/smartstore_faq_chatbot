import os
import pickle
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


def load_pkl(file_path: Path) -> dict[str, str]:
    with open(file_path, "rb") as f:
        return pickle.load(f)


def get_embeddings(client: OpenAI, texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
    return [item.embedding for item in response.data]


def create_points(questions: list[str], answers: list[str], embeddings: list[list[float]]) -> list[PointStruct]:
    points = []
    for question, answer, embedding in zip(questions, answers, embeddings, strict=True):
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={"question": question, "answer": answer},
        )
        points.append(point)
    return points


def main():
    data_path = Path(__file__).parent.parent / "data" / "final_result.pkl"
    faq_data = load_pkl(data_path)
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

    questions = list(faq_data.keys())
    answers = list(faq_data.values())

    total_uploaded = 0

    for i in range(0, len(questions), BATCH_SIZE):
        batch_questions = questions[i : i + BATCH_SIZE]
        batch_answers = answers[i : i + BATCH_SIZE]

        embeddings = get_embeddings(openai_client, batch_questions)
        batch_points = create_points(batch_questions, batch_answers, embeddings)

        qdrant_client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
        total_uploaded += len(batch_points)
        print(f"Uploaded {total_uploaded}/{len(questions)} items")

    print(f"Done. Total uploaded: {total_uploaded} points")


if __name__ == "__main__":
    main()
