import json
from collections import defaultdict
from glob import glob

import matplotlib.pyplot as plt
import pandas as pd

org_responses = defaultdict(list)
with open("../runs/2wiki_router_not_enr_c_0_0/agent_answers_cache.jsonl", "r") as f:
    responses = [json.loads(p) for p in f]
    for resp in responses:
        org_responses[resp["qid_md5"]].append(resp)

answers_as_nums_over_q = []
for q_path in glob("../data/2wiki_test_json/*.json"):
    q_id = q_path.split("_")[-1].split(".")[0]

    with open(q_path, "r") as f:
        q = json.load(f)
    responses = org_responses[q_id]
    answers = [r["answer"].lower() for r in responses]
    map_sentinel = {}
    answers_to_num = []
    for ans in answers:
        if ans not in map_sentinel:
            map_sentinel[ans] = len(map_sentinel) + 1
        answers_to_num.append(map_sentinel[ans])

    answers_as_nums_over_q.append(answers_to_num)

ratio_of_same = [len(set(anss)) / len(anss) for anss in answers_as_nums_over_q]

print(pd.DataFrame(ratio_of_same).describe())

plt.figure(figsize=(8, 5.5))
plt.plot(ratio_of_same)
plt.ylabel("Proportion of matching responses", fontsize=12)
plt.xlabel("Question", fontsize=12)
plt.title("Agent response agreement across questions", fontsize=12)
plt.tight_layout()
plt.savefig("response_sim.png", dpi=600)
