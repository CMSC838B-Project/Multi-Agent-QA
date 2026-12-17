pixi run python scripts/enrich_question_type.py \
--dataset 2wiki \
--in_dir data/2wiki_train_json \
--out_dir data/2wiki_train_json_enr \
--split train \
--index_base 0 \
--verify_n 5

pixi run python scripts/enrich_question_type.py \
--dataset 2wiki \
--in_dir data/2wiki_val_json \
--out_dir data/2wiki_val_json_enr \
--split validation \
--index_base 0 \
--verify_n 5

pixi run python scripts/enrich_question_type.py \
--dataset 2wiki \
--in_dir data/2wiki_test_json \
--out_dir data/2wiki_test_json_enr \
--split validation \
--limit 100 \
--offset 100 \
--index_base 0 \
--verify_n 5

# -----------------reembed----------------

pixi run python scripts/reembed_json_to_pt.py \
      --json_dir data/2wiki_train_json_enr \
      --out_pt  data/2wiki_train_pyg_enr.pt \
      --embed 1 \
      --model_name bert-base-uncased \
      --pooling mean \
      --max_length 256 \
      --batch_size 64 \
      --device cuda \
      --hash_dim 256 \
      --verify_n 5

pixi run python scripts/reembed_json_to_pt.py \
      --json_dir data/2wiki_test_json_enr \
      --out_pt  data/2wiki_test_pyg_enr.pt \
      --embed 1 \
      --model_name bert-base-uncased \
      --pooling mean \
      --max_length 256 \
      --batch_size 64 \
      --device cuda \
      --hash_dim 256 \
      --verify_n 5

pixi run python scripts/reembed_json_to_pt.py \
      --json_dir data/2wiki_val_json_enr \
      --out_pt  data/2wiki_val_pyg_enr.pt \
      --embed 1 \
      --model_name bert-base-uncased \
      --pooling mean \
      --max_length 256 \
      --batch_size 64 \
      --device cuda \
      --hash_dim 256 \
      --verify_n 5
