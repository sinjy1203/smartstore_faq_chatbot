MODEL_PRICING = {
    "gpt-4o-mini": {
        "prompt": 0.15 / 1_000_000,
        "completion": 0.60 / 1_000_000,
    },
}


def calculate_price(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pricing = MODEL_PRICING.get(model, {"prompt": 0, "completion": 0})
    return prompt_tokens * pricing["prompt"] + completion_tokens * pricing["completion"]
