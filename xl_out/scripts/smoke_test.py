"""End-to-end plumbing test on a tiny RANDOM Qwen2 model (CPU, a few minutes). Numbers are meaningless;
it only proves every stage runs and files connect: data -> heal -> SMF writes -> eval (memory, ceiling,
routing replay) -> interface training (all presets) -> eval with adapters -> summary + gate-2 diff.

Run from repo root:  python scripts/smoke_test.py
"""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = "/tmp/wo_smoke"
PY = sys.executable


def run(*args):
    print("+", " ".join(args), flush=True)
    subprocess.check_call([PY, "-m", *args], cwd=ROOT)


def main():
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512, tie_word_embeddings=True)
    Qwen2ForCausalLM(cfg).save_pretrained(f"{W}/model")
    tok.save_pretrained(f"{W}/model")
    M = f"{W}/model"

    data = f"{W}/data"
    run("wo.data.make_facts", "--out", data, "--n_eval_entities", "6", "--rels_per_entity", "2",
        "--n_calib_entities", "8", "--calib_pairs", "2", "--n_dev_entities", "2")
    pools = json.load(open(f"{data}/pools.json", encoding="utf-8"))
    labels = {p: {lbl: {"en": [lbl], "xx": [lbl]} for lbl, _ in items} for p, items in pools.items()}
    json.dump(labels, open(f"{data}/labels.json", "w", encoding="utf-8"))
    shutil.copy(f"{data}/templates_en.json", f"{data}/templates_xx.json")  # stand-in "language"
    with open(f"{data}/text.jsonl", "w", encoding="utf-8") as f:
        for i in range(64):
            f.write(json.dumps({"text": f"This is background sentence number {i} about cities and sports."}) + "\n")

    healed = f"{W}/healed"
    run("wo.train.heal", "--model", M, "--layers", "1,2", "--n_sub", "8", "--topk", "4", "--d_key", "16",
        "--text", f"{data}/text.jsonl", "--background", f"{data}/text.jsonl", "--steps", "3", "--bsz", "4", "--out", healed)
    worlds = f"{W}/worlds"
    for split, pair in (("eval", None), ("calib", "#0"), ("calib", "#1")):
        for w in "AB":
            name = f"{split}{pair or ''}_{w}.pt"
            cmd = ["wo.train.write_smf", "--model", M, "--healed", healed, "--facts", f"{data}/facts.jsonl",
                   "--split", split, "--world", w, "--t", "8", "--epochs", "1", "--bsz", "8", "--out", f"{worlds}/{name}"]
            if pair:
                cmd += ["--pair", pair]
            run(*cmd)
    res = f"{W}/results"
    run("wo.eval.run_eval", "--model", M, "--healed", healed, "--worlds", worlds, "--facts", f"{data}/facts.jsonl",
        "--data", data, "--langs", "en,xx", "--conditions", "memory,ceiling,replay", "--tag", "vanilla", "--out", res)
    for method in ("align2", "writeread", "combined", "paired", "paired_effect"):
        ad = f"{W}/adapters/{method}.pt"
        run("wo.train.train_interfaces", "--model", M, "--healed", healed, "--worlds", worlds, "--facts", f"{data}/facts.jsonl",
            "--data", data, "--langs", "xx", "--method", method, "--steps", "2", "--bsz", "4", "--rank", "4", "--out", ad)
        run("wo.eval.run_eval", "--model", M, "--healed", healed, "--worlds", worlds, "--facts", f"{data}/facts.jsonl",
            "--data", data, "--langs", "xx", "--conditions", "memory", "--adapters", ad, "--rank", "4", "--tag", method, "--out", res)
    run("wo.eval.summarize", "--results", res, "--out", f"{W}/report.md", "--n_boot", "50", "--gate2",
        "--baseline", "combined", "--method", "paired_effect")
    print("SMOKE TEST OK")


if __name__ == "__main__":
    main()
