import json
import pickle
import re

with open("data/final_result.pkl", "rb") as f:
    data = pickle.load(f)

rows = []
for q, a in data.items():
    prefix_match = re.match(r"^(\[.+?\])+", q)
    if prefix_match:
        prefix = prefix_match.group(0)
        categories = re.findall(r"\[(.+?)\]", prefix)
        question = q[len(prefix) :].strip()
    else:
        categories = []
        question = q
    answer = a.split("위 도움말이 도움이 되었나요?")[0].strip()
    rows.append({"categories": categories, "question": question, "answer": answer})

with open("data/faq.jsonl", "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
