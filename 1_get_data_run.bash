pixi run python scripts/build_graph_all.py \
  --task 2wiki \
  --split train \
  --limit 300 \
  --start 100 \
  --end 400 \
  --out_json data/2wiki_train_json \
  --out_pyg  data/2wiki_train_pyg.pt \
  --embed 1 \
  --use_llm 1


pixi run python scripts/build_graph_all.py \
  --task 2wiki \
  --split validation \
  --limit 100 \
  --start 100 \
  --end 200 \
  --out_json data/2wiki_val_json \
  --out_pyg  data/2wiki_val_pyg.pt \
  --embed 1 \
  --use_llm 1


pixi run python scripts/build_graph_all.py \
  --task 2wiki \
  --split validation \
  --limit 100 \
  --start 200 \
  --end 300 \
  --out_json data/2wiki_test_json \
  --out_pyg  data/2wiki_test_pyg.pt \
  --embed 1 \
  --use_llm 1
