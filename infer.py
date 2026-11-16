"""Run one model on the probing items with vLLM and save its answers.

Example:
    python infer.py --model Qwen/Qwen3.5-4B --out responses/qwen35_4b.jsonl
"""

import argparse
import json
import re
from pathlib import Path

from vllm import LLM, SamplingParams

from evaluate import DEFAULT_ITEMS


# The whole output must be a single choice: "(A)", "A", "Answer: (B) No", ...
ANSWER_RE = re.compile(r"\s*(?:answer\s*:\s*)?\(?\s*([AB])\s*\)?(?:\s+(yes|no))?\s*[.!]?\s*", re.I)


def parse_answer(text: str) -> str | None:
    text = text.split("</think>")[-1].strip().strip("`").strip()  # drop reasoning, code fences
    m = ANSWER_RE.fullmatch(text)
    if not m:
        return None
    answer, word = m.group(1).upper(), (m.group(2) or "").lower()
    if word and word != {"A": "yes", "B": "no"}[answer]:  # "(A) No" is contradictory
        return None
    return answer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF model id or local checkpoint path")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--enable-thinking", action="store_true", help="chat_template_kwargs.enable_thinking")
    p.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-mem", type=float, default=0.9, help="vLLM gpu_memory_utilization")
    p.add_argument("--limit", type=int, help="only the first N items (for smoke tests)")
    args = p.parse_args()

    items = [json.loads(line) for line in args.items.open()][: args.limit]
    llm = LLM(args.model, tensor_parallel_size=args.tp, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem)
    outputs = llm.chat(
        [[{"role": "user", "content": it["prompt"]}] for it in items],
        SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens),
        chat_template_kwargs={"enable_thinking": args.enable_thinking},
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for it, out in zip(items, outputs):
            text = out.outputs[0].text
            f.write(json.dumps({"input_id": it["input_id"], "response": text,
                                "answer": parse_answer(text)}, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} responses to {args.out}")


if __name__ == "__main__":
    main()
