import asyncio
import json
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from src.workflow.pipeline import EvalPipeline

load_dotenv(".env.local", override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
BATCH_SIZE = 10
EVAL_LLM = "gpt-4o-mini"

SYSTEM_TEMPLATE = """You are an evaluator that assesses the correctness of a model's response compared to a ground truth answer.

## Evaluation Criteria
- 10: Identical or more detailed accurate answer than the ground truth
- 7-9: Core content matches but some details differ
- 4-6: Partially correct but missing or incorrect important information
- 1-3: Mostly incorrect or irrelevant answer

## Output Format
Output only a single integer score from 1 to 10, nothing else.
"""

USER_TEMPLATE = """# Ground Truth Answer
{gt_answer}

# Model Response
{assistant_message}
"""


def load_jsonl(file_path: Path) -> list[dict]:
    rows = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def calculate_retriever_metrics(documents: list, gt_question: str) -> tuple[float, float, float]:
    if not documents:
        return 0.0, 0.0, 0.0

    rank = None
    for i, doc in enumerate(documents):
        if doc.question == gt_question:
            rank = i + 1
            break

    recall = 1.0 if rank else 0.0
    precision = 1.0 / len(documents) if rank else 0.0
    mrr = 1.0 / rank if rank else 0.0
    return recall, precision, mrr


async def evaluate_answer(client: AsyncOpenAI, gt_answer: str, assistant_message: str) -> int:
    response = await client.chat.completions.create(
        model=EVAL_LLM,
        messages=[
            {"role": "system", "content": SYSTEM_TEMPLATE},
            {"role": "user", "content": USER_TEMPLATE.format(gt_answer=gt_answer, assistant_message=assistant_message)},
        ],
        temperature=0,
    )
    return int(response.choices[0].message.content.strip())


async def evaluate_sample(
    pipeline: EvalPipeline,
    client: AsyncOpenAI,
    sample: dict,
) -> dict:
    state = await pipeline.run(sample["question"])

    recall, precision, mrr = calculate_retriever_metrics(state.documents, sample["gt_question"])
    correctness = await evaluate_answer(client, sample["gt_answer"], state.assistant_message)

    return {
        "categories": sample["categories"],
        "question": sample["question"],
        "gt_question": sample["gt_question"],
        "gt_answer": sample["gt_answer"],
        "assistant_message": state.assistant_message,
        "retriever_recall": recall,
        "retriever_precision": precision,
        "retriever_mrr": mrr,
        "answer_correctness": correctness,
    }


async def evaluate_batch(
    pipeline: EvalPipeline,
    client: AsyncOpenAI,
    batch: list[dict],
) -> list[dict]:
    tasks = [evaluate_sample(pipeline, client, sample) for sample in batch]
    return await asyncio.gather(*tasks)


async def main():
    data_path = Path(__file__).parent.parent / "data" / "faq_test.jsonl"
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path(__file__).parent.parent / "eval_pipeline_result" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    test_data = load_jsonl(data_path)
    print(f"Loaded {len(test_data)} test samples")

    pipeline = EvalPipeline()
    client = AsyncOpenAI(api_key=OPENAI_API_KEY)

    results = []
    for i in range(0, len(test_data), BATCH_SIZE):
        batch = test_data[i : i + BATCH_SIZE]
        batch_results = await evaluate_batch(pipeline, client, batch)
        results.extend(batch_results)
        print(f"Evaluated {len(results)}/{len(test_data)} samples")

    with open(output_dir / "eval_results.jsonl", "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    avg_recall = sum(r["retriever_recall"] for r in results) / len(results)
    avg_precision = sum(r["retriever_precision"] for r in results) / len(results)
    avg_mrr = sum(r["retriever_mrr"] for r in results) / len(results)
    avg_correctness = sum(r["answer_correctness"] for r in results) / len(results)

    print("\n=== Evaluation Results ===")
    print(f"Total samples: {len(results)}")
    print(f"Average retriever_recall: {avg_recall:.4f}")
    print(f"Average retriever_precision: {avg_precision:.4f}")
    print(f"Average retriever_mrr: {avg_mrr:.4f}")
    print(f"Average answer_correctness: {avg_correctness:.2f}")

    summary = {
        "total_samples": len(results),
        "avg_retriever_recall": avg_recall,
        "avg_retriever_precision": avg_precision,
        "avg_retriever_mrr": avg_mrr,
        "avg_answer_correctness": avg_correctness,
    }
    with open(output_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    asyncio.run(main())
