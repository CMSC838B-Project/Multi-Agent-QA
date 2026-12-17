pixi run python scripts/train_router.py \
  --pt_path data/2wiki_train_pyg.pt \
  --json_dir data/2wiki_train_json \
  --val_pt_path data/2wiki_val_pyg.pt \
  --val_json_dir data/2wiki_val_json \
  --test_pt_path data/2wiki_test_pyg.pt \
  --test_json_dir data/2wiki_test_json \
  --out_dir runs/2wiki_router_not_enr_c_0_2 \
  --epochs 5 \
  --hid_dim 256 \
  --layers 2 \
  --lr 1e-4 \
  --target_tau 0.25 \
  --llm_temp 0.2 \
  --llm_max_tokens 3000 \
  --lambda_cost 0.2 \
  --use_llm 1 \
  --dataset 2wiki \
  --device cuda

  pixi run python scripts/train_router.py \
    --pt_path data/2wiki_train_pyg.pt \
    --json_dir data/2wiki_train_json \
    --val_pt_path data/2wiki_val_pyg.pt \
    --val_json_dir data/2wiki_val_json \
    --test_pt_path data/2wiki_test_pyg.pt \
    --test_json_dir data/2wiki_test_json \
    --out_dir runs/2wiki_router_not_enr_c_0_15 \
    --epochs 5 \
    --hid_dim 256 \
    --layers 2 \
    --lr 1e-4 \
    --target_tau 0.25 \
    --llm_temp 0.2 \
    --llm_max_tokens 3000 \
    --lambda_cost 0.15 \
    --use_llm 1 \
    --dataset 2wiki \
    --device cuda

pixi run python scripts/train_router.py \
  --pt_path data/2wiki_train_pyg.pt \
  --json_dir data/2wiki_train_json \
  --val_pt_path data/2wiki_val_pyg.pt \
  --val_json_dir data/2wiki_val_json \
  --test_pt_path data/2wiki_test_pyg.pt \
  --test_json_dir data/2wiki_test_json \
  --out_dir runs/2wiki_router_not_enr_c_0_3 \
  --epochs 5 \
  --hid_dim 256 \
  --layers 2 \
  --lr 1e-4 \
  --target_tau 0.25 \
  --llm_temp 0.2 \
  --llm_max_tokens 3000 \
  --lambda_cost 0.3 \
  --use_llm 1 \
  --dataset 2wiki \
  --device cuda


pixi run python scripts/train_router.py \
  --pt_path data/2wiki_train_pyg.pt \
  --json_dir data/2wiki_train_json \
  --val_pt_path data/2wiki_val_pyg.pt \
  --val_json_dir data/2wiki_val_json \
  --test_pt_path data/2wiki_test_pyg.pt \
  --test_json_dir data/2wiki_test_json \
  --out_dir runs/2wiki_router_not_enr_c_0_5 \
  --epochs 5 \
  --hid_dim 256 \
  --layers 2 \
  --lr 1e-4 \
  --target_tau 0.25 \
  --llm_temp 0.2 \
  --llm_max_tokens 3000 \
  --lambda_cost 0.5 \
  --use_llm 1 \
  --dataset 2wiki \
  --device cuda

pixi run python scripts/train_router.py \
  --pt_path data/2wiki_train_pyg.pt \
  --json_dir data/2wiki_train_json \
  --val_pt_path data/2wiki_val_pyg.pt \
  --val_json_dir data/2wiki_val_json \
  --test_pt_path data/2wiki_test_pyg.pt \
  --test_json_dir data/2wiki_test_json \
  --out_dir runs/2wiki_router_not_enr_c_0_1 \
  --epochs 5 \
  --hid_dim 256 \
  --layers 2 \
  --lr 1e-4 \
  --target_tau 0.25 \
  --llm_temp 0.2 \
  --llm_max_tokens 3000 \
  --lambda_cost 0.1 \
  --use_llm 1 \
  --dataset 2wiki \
  --device cuda


pixi run python scripts/train_router.py \
  --pt_path data/2wiki_train_pyg.pt \
  --json_dir data/2wiki_train_json \
  --val_pt_path data/2wiki_val_pyg.pt \
  --val_json_dir data/2wiki_val_json \
  --test_pt_path data/2wiki_test_pyg.pt \
  --test_json_dir data/2wiki_test_json \
  --out_dir runs/2wiki_router_not_enr_c_0_7 \
  --epochs 5 \
  --hid_dim 256 \
  --layers 2 \
  --lr 1e-4 \
  --target_tau 0.25 \
  --llm_temp 0.2 \
  --llm_max_tokens 3000 \
  --lambda_cost 0.7 \
  --use_llm 1 \
  --dataset 2wiki \
  --device cuda
