"""Run the four repair policies offline with a downloaded Hugging Face coding model.

Only a single bounded scalar expression can reach the compiler. Out-of-language
answers count as failed attempts. Reserved inputs are never included in prompts.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from benchmark_repair_pilot import ROOT, TASKS
from compare_repair_feedback import check
from ai.defect.infer.predict import predict

FUNCTION = re.compile(r"int\s+solve\s*\(\s*int\s+x\s*\)\s*\{\s*return\s+([^;{}]+);\s*\}")
TOKEN = re.compile(r"\s+|\b(?:x|abs)\b|\b[0-9]{1,5}\b|<<|>>|==|!=|<=|>=|&&|\|\||[()+*/%<>&|^~!?:-]")


def extract(answer):
    answer = answer.strip()
    fenced = re.fullmatch(r"```(?:c|C|cpp)?\s*\n(.*?)\n?```", answer, re.S)
    match = FUNCTION.fullmatch((fenced[1] if fenced else answer).strip())
    if not match:
        return None
    expr = match[1]
    if len(expr) > 400 or any(op in expr for op in ("/*", "//", "++", "--")):
        return None
    if "".join(TOKEN.findall(expr)) != expr:
        return None
    return f"int solve(int x) {{ return {expr}; }}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prefill", action="store_true", help="Supply the function signature and generate the return expression")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16,
                                                  local_files_only=True).to("cuda").eval()
    digest = hashlib.file_digest((args.model_dir/"model.safetensors").open("rb"), "sha256").hexdigest()
    with args.output.open("x", encoding="utf-8") as out:
        for name, faulty, _, visible, reserved in TASKS:
            cache = {}
            prompt = (f"Repair {name}. Input and output are integers. solve({visible[0]}) must equal {visible[1]}. "
                      f"Original: int solve(int x) {{ return {faulty}; }}\n"
                      "Return only int solve(int x) { return EXPRESSION; }. Use a single integer C expression.")
            for arm in ("single", "independent", "feedback", "feedback_detector"):
                history = []
                feedback = ""
                selected = None
                best = float("inf")
                for i in range(1 if arm == "single" else 2):
                    key = (prompt + feedback, 42+i)
                    if key not in cache:
                        chat = tokenizer.apply_chat_template([{"role":"user","content":key[0]}],
                                tokenize=False, add_generation_prompt=True)
                        prefix = "int solve(int x) { return " if args.prefill else ""
                        chat += prefix
                        stop = {"stop_strings": [";"], "tokenizer": tokenizer} if args.prefill else {}
                        ids = tokenizer(chat, return_tensors="pt").input_ids.to("cuda")
                        torch.manual_seed(key[1])
                        with torch.inference_mode():
                            tokens = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=96,
                                do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id, **stop)
                        output = tokens[0,ids.shape[1]:]
                        decoded = tokenizer.decode(output,skip_special_tokens=True)
                        if args.prefill and ";" in decoded:
                            decoded = prefix + decoded.split(";",1)[0] + "; }"
                        cache[key] = (decoded, len(output))
                    answer, count = cache[key]
                    source = extract(answer)
                    result = check(source,[visible]) if source else {"passed":False,"stderr":"Use a single return expression."}
                    score = None
                    if source and arm == "feedback_detector":
                        score = predict(source, mode="neural", strict=True)["defect_probability"]
                    history.append(dict(answer=answer, tokens=count, visible=result, detector_score=score))
                    if result["passed"]:
                        if (score or 0) < best:
                            selected, best = source, score or 0
                        if score is None or score < 0.5:
                            break
                    if arm.startswith("feedback"):
                        feedback = (f"\nPrevious output: {answer}\nVisible test passed: {result['passed']}. "
                                    f"{result['stderr'][:500]}")
                        if score is not None:
                            feedback += f" Detector defect score: {score:.3f}."
                hidden = check(selected,reserved) if selected else None
                row = dict(task=name,arm=arm,attempts=history,selected=selected,reserved=hidden,
                           solved=bool(hidden and hidden["passed"]),model_sha256=digest, prefill=args.prefill)
                print(json.dumps(row), file=out, flush=True)
            print(name, flush=True)


if __name__ == "__main__":
    main()
