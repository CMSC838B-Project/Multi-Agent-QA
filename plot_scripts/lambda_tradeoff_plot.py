# running this will automatically use the content of the run folder to create a plot of average token use vs f1 for the router.

import json
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BACKBONE_MODEL_MAP = {
    "mixtral_8x7b": "gemma-4-E4B",
    "llama3_8b_lite": "Qwen3.5-9B",
    "qwen2p5_7b_turbo": "Qwen2.5-7B",
    "gpt_oss_20b": "gpt-oss-20b",
}

df_dict = {"lambda_cost": [], "test_F1": [], "test_avg_tokens_topk": []}
for run_p in glob("runs/*/epoch_train_log.jsonl", recursive=True):
    lambda_cost = Path(run_p).parent.stem.split("_")[-1]
    lambda_cost = int(lambda_cost) / (10 ** len(lambda_cost))

    with open(run_p, "r") as f:
        epochs = [json.loads(l) for l in f]

    best_epoch_by_val = epochs[4]  # max(epochs, key=lambda x: x["val_F1"])

    df_dict["lambda_cost"].append(lambda_cost)
    df_dict["test_F1"].append(best_epoch_by_val["test_F1"])
    df_dict["test_avg_tokens_topk"].append(best_epoch_by_val["test_avg_tokens_topk"])


d = df_dict
pts = sorted(
    zip(d["lambda_cost"], d["test_avg_tokens_topk"], [f * 100 for f in d["test_F1"]])
)
lam, tok, f1 = zip(*pts)

plt.figure(figsize=(6, 4.5))
plt.plot(tok, f1, "o")

for l, t, f in pts:
    plt.annotate(
        f"λ={l}", (t, f), fontsize=9, xytext=(5, 5), textcoords="offset points"
    )

plt.xlabel("Average tokens per question (top-k=3 agents)")
plt.ylabel("Test F1 (%)")
plt.title("F1 vs token cost across λ")
plt.grid(alpha=0.3)
plt.savefig("lambda_tradeoff.png", dpi=600)
