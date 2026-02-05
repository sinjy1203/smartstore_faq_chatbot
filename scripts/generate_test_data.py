import asyncio
import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv(".env.local", override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SAMPLE_SIZE = 100
BATCH_SIZE = 32

SYSTEM_PROMPT = """You are a question rephraser. Given a question, rephrase it with slight variations in tone, word choice, or sentence structure while preserving the original meaning.

Guidelines:
1. Keep the core intent and meaning identical
2. The rephrased question should have the same answer as the original
3. Use different expressions, honorifics (존댓말/반말), or question styles
4. Do not add new information or change the topic
5. Output only the rephrased question in Korean, nothing else

Examples of variations:
- "배송은 얼마나 걸리나요?" → "배송 기간이 어떻게 되나요?"
- "환불 절차가 어떻게 되나요?" → "환불은 어떻게 하면 돼요?"
- "정산은 언제 되나요?" → "정산 시기가 궁금합니다"
"""


def load_jsonl(file_path: Path) -> list[dict]:
    rows = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


async def rephrase_question(client: AsyncOpenAI, question: str) -> str:
    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()


async def process_batch(client: AsyncOpenAI, batch: list[dict]) -> list[dict]:
    tasks = [rephrase_question(client, row["question"]) for row in batch]
    rephrased_list = await asyncio.gather(*tasks)

    results = []
    for row, rephrased in zip(batch, rephrased_list, strict=True):
        result = {
            "categories": row["categories"],
            "question": rephrased,
            "answer": row["answer"],
            "gt_question": row["question"],
            "gt_answer": row["answer"],
        }
        results.append(result)
    return results


async def main():
    data_path = Path(__file__).parent.parent / "data" / "faq.jsonl"
    output_path = Path(__file__).parent.parent / "data" / "faq_test.jsonl"

    faq_data = load_jsonl(data_path)
    print(f"Loaded {len(faq_data)} FAQ items")

    samples = random.sample(faq_data, min(SAMPLE_SIZE, len(faq_data)))
    print(f"Sampled {len(samples)} items")

    client = AsyncOpenAI(api_key=OPENAI_API_KEY)

    results = []
    for i in range(0, len(samples), BATCH_SIZE):
        batch = samples[i : i + BATCH_SIZE]
        batch_results = await process_batch(client, batch)
        results.extend(batch_results)
        print(f"Processed {len(results)}/{len(samples)} items")

    with open(output_path, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Done. Saved {len(results)} items to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
