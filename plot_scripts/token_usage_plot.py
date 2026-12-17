# given the llm cache location and output location, this will create a box plot of the token usage for each agent.

import argparse
import json
import re

import matplotlib.pyplot as plt

BACKBONE_MODEL_MAP = {
    "mixtral_8x7b": "gemma-4-E4B",
    "llama3_8b_lite": "Qwen3.5-9B",
    "qwen2p5_7b_turbo": "Qwen2.5-7B",
    "gpt_oss_20b": "gpt-oss-20b",
}

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--out", default="token_cost_box.png")
args = ap.parse_args()

tokens, backbone_of = {}, {}
with open(args.cache, "r") as f:
    for line in f:
        if not line.strip():
            continue
        rec = json.loads(line)
        usage = rec.get("usage")
        if not usage:
            continue
        m = re.match(r"^BACKBONE::(.+?)::AGENT::(.+)$", rec["agent_id"])
        backbone, role = (m.group(1), m.group(2)) if m else ("unknown", rec["agent_id"])
        backbone = BACKBONE_MODEL_MAP[backbone]
        name = f"{role} ({backbone})"
        tokens.setdefault(name, []).append(usage["total_tokens"])
        backbone_of[name] = backbone

names = sorted(tokens, key=lambda n: sorted(tokens[n])[len(tokens[n]) // 2])
colors = {
    b: plt.cm.tab10(i % 8) for i, b in enumerate(sorted(set(backbone_of.values())))
}

plt.figure(figsize=(max(8, 0.45 * len(names)), 5.5))
boxes = plt.boxplot(
    [tokens[n] for n in names],
    patch_artist=True,
    showfliers=False,
    medianprops={"color": "black"},
)
for box, n in zip(boxes["boxes"], names):
    box.set_facecolor(colors[backbone_of[n]])
plt.xticks(range(1, len(names) + 1), names, rotation=60, ha="right", fontsize=12)
plt.ylabel("Total tokens per question", fontsize=12)
plt.title("Token cost per agent", fontsize=12)
plt.tight_layout()
plt.savefig(args.out, dpi=600)
