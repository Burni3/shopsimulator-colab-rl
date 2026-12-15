#!/usr/bin/env bash
# End-to-end 49k-vocab SFT from native Qwen/Qwen3.5-2B Base + standardized official_test_200 eval.
set -euo pipefail

EXP_NAME="${EXP_NAME:-sft_base_vocab49k_1ep}"
RUN_SUITE="${RUN_SUITE:-sft_vocab49k_v1}"
EVAL_TASKS="${EVAL_TASKS:-200}"
NUM_DATA_PASSES="${NUM_DATA_PASSES:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-3}"
LR="${LR:-1e-5}"
MIN_LR="${MIN_LR:-1e-6}"
VOCAB_SIZE="49152"
HF_CACHE_REPO="${HF_CACHE_REPO:-your-hf-username/pi-slime-shopsimulator-cache}"
TEACHER_TAR="${TEACHER_TAR:-/content/teacher_sft_512_accepted.tar.gz}"
RESULTS_ROOT="/content/exp_results/${RUN_SUITE}"
mkdir -p "${RESULTS_ROOT}"

if [ -z "${HF_TOKEN:-}" ] && [ -f "/content/.hf_token" ]; then
  export HF_TOKEN="$(head -n 1 /content/.hf_token | tr -d '\r\n')"
fi

upload_dir_to_hf() {
  local local_dir="$1"
  local remote_prefix="$2"
  if [ -z "${HF_TOKEN:-}" ]; then
    echo "WARN: HF_TOKEN unset, skipping HF sync for ${remote_prefix}."
    return 0
  fi
  python3 - "${local_dir}" "${remote_prefix}" "${HF_CACHE_REPO}" <<'PY'
import os, sys
from huggingface_hub import HfApi
local_dir, remote_prefix, repo_id = sys.argv[1:]
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(
    folder_path=local_dir,
    path_in_repo=remote_prefix,
    repo_id=repo_id,
    repo_type="dataset",
    commit_message=f"Upload {remote_prefix}",
)
print(f"SYNCED_TO_HF: {repo_id}/{remote_prefix}", flush=True)
PY
}

now_ts() { python3 -c 'import time; print(f"{time.time():.3f}")'; }

echo "=== [${EXP_NAME}] Hardware Detection ==="
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)"
GPU_MEM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | xargs)"
CPU_CORES="$(nproc)"
RAM_GB="$(awk '/MemTotal/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)"
echo "GPU=${GPU_NAME}, VRAM=${GPU_MEM_MIB} MiB, CPU=${CPU_CORES}, RAM=${RAM_GB} GB"

# 1. Restore prebuilt Slime + Megatron + SGLang + ShopSimulator environment from private HF Dataset
if [ ! -f "/content/pi-slime-work/env.sh" ]; then
  T0="$(now_ts)"
  echo "=== [1/7] Zero-click restoring Slime + ShopSimulator from private HF Dataset ==="
  bash /content/restore_from_hf.sh
  T1="$(now_ts)"
  python3 -c "print(f'[TIMING] restore_env: {${T1}-${T0}:.2f}s')"
fi

source /content/pi-slime-work/env.sh
SLIME_ENV="${MAMBA_ROOT_PREFIX}/envs/slime"

# Runtime symlinks & pyarrow check
if [ ! -e "${SLIME_ENV}/lib64" ]; then
  ln -s "${SLIME_ENV}/lib" "${SLIME_ENV}/lib64"
fi
if [ ! -e "${SLIME_ENV}/lib/stubs" ]; then
  if [ -d "${SLIME_ENV}/targets/x86_64-linux/lib/stubs" ]; then
    ln -s "${SLIME_ENV}/targets/x86_64-linux/lib/stubs" "${SLIME_ENV}/lib/stubs"
  elif [ -d "/usr/local/cuda/lib64/stubs" ]; then
    ln -s "/usr/local/cuda/lib64/stubs" "${SLIME_ENV}/lib/stubs"
  fi
fi
if ! "${SLIME_PYTHON}" -c "import pyarrow, numpy" >/dev/null 2>&1; then
  "${SLIME_PYTHON}" -m pip install -q --no-deps --force-reinstall "pyarrow==19.0.1"
fi

# Back up the uploaded 420 accepted trajectories tarball to private HF Dataset
if [ -f "${TEACHER_TAR}" ] && [ -n "${HF_TOKEN:-}" ]; then
  python3 - "${TEACHER_TAR}" "${HF_CACHE_REPO}" <<'PY' || true
import os, sys
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_file(
    path_or_fileobj=sys.argv[1],
    path_in_repo="datasets/teacher_sft_512_gpt61_accepted.tar.gz",
    repo_id=sys.argv[2],
    repo_type="dataset",
    commit_message="Backup 420 accepted gpt-6.1-terra SFT trajectories",
)
print("BACKED_UP_TEACHER_TAR_OK", flush=True)
PY
fi

# 2. Download native Qwen/Qwen3.5-2B Base model & prune to 49,152 BBPE vocabulary
BASE_HF="/content/pi-slime-work/models/qwen35_2b_base_hf"
PRUNED_HF="/content/pi-slime-work/models/qwen35_2b_base_vocab49k_hf"
PRUNED_DIST="/content/pi-slime-work/models/qwen35_2b_base_vocab49k_torch_dist"

if [ ! -f "${BASE_HF}/config.json" ]; then
  echo "=== [2/7] Downloading native Qwen/Qwen3.5-2B Base ==="
  mkdir -p "${BASE_HF}"
  "${SLIME_PYTHON}" - "${BASE_HF}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen3.5-2B", local_dir=sys.argv[1])
PY
fi

if [ ! -f "${PRUNED_HF}/config.json" ]; then
  echo "=== [3/7] Pruning native Qwen/Qwen3.5-2B Base vocab (248,320 -> ${VOCAB_SIZE}) ==="
  T0="$(now_ts)"
  "${SLIME_PYTHON}" /content/prune_vocab_qwen35.py \
    --src-hf "${BASE_HF}" \
    --dst-hf "${PRUNED_HF}" \
    --rl-jsonl "${SLIME_DIR}/examples/ShopSimulator/data/tasks_v2/rl_500.jsonl" \
    --eval-jsonl "${SLIME_DIR}/examples/ShopSimulator/data/tasks_v2/official_test_200.jsonl" \
    --shop-dir "${SHOP_SIM_DIR}" \
    --slime-dir "${SLIME_DIR}" \
    --target-vocab-sizes "${VOCAB_SIZE}" \
    --prune-vocab-size "${VOCAB_SIZE}"
  T1="$(now_ts)"
  python3 -c "print(f'[TIMING] prune_base_vocab49k: {${T1}-${T0}:.2f}s')"
fi

if [ ! -f "${PRUNED_DIST}/latest_checkpointed_iteration.txt" ]; then
  echo "=== [4/7] Converting 49k Base HF -> Megatron torch_dist ==="
  cd "${SLIME_DIR}"
  source "${SLIME_DIR}/scripts/models/qwen3.5-2B.sh"
  MODEL_ARGS=("${MODEL_ARGS[@]/248320/${VOCAB_SIZE}}")
  PYTHONPATH="${MEGATRON_DIR}:${SLIME_DIR}" "${SLIME_PYTHON}" tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "${PRUNED_HF}" --save "${PRUNED_DIST}"
fi
# Free raw 248k base model to keep plenty of disk headroom
rm -rf "${BASE_HF}" || true

# 3. Extract teacher trajectories and run prepare_sft with the 49k pruned tokenizer
SFT_DATA_ROOT="/content/sft_teacher_data"
PREPARED_DIR="${SFT_DATA_ROOT}/prepared_vocab49k"
rm -rf "${SFT_DATA_ROOT}" && mkdir -p "${SFT_DATA_ROOT}"
tar -xzf "${TEACHER_TAR}" -C "${SFT_DATA_ROOT}"

echo "=== [5/7] Running prepare_sft.py with 49k tokenizer ==="
cd "${SLIME_DIR}"
PYTHONPATH="${MEGATRON_DIR}:${SLIME_DIR}" "${SLIME_PYTHON}" -m examples.ShopSimulator.prepare_sft \
  --input-dir "${SFT_DATA_ROOT}" \
  --output-dir "${PREPARED_DIR}" \
  --tokenizer "${PRUNED_HF}" \
  --max-tokens 16384

# Trim at most (N % GLOBAL_BATCH_SIZE) trailing turns so DATA_ROWS is divisible by GLOBAL_BATCH_SIZE
SFT_JSONL="${PREPARED_DIR}/turn_examples_div${GLOBAL_BATCH_SIZE}.jsonl"
python3 - "${PREPARED_DIR}/turn_examples.jsonl" "${SFT_JSONL}" "${GLOBAL_BATCH_SIZE}" <<'PY'
import sys
src, dst, gbs = sys.argv[1], sys.argv[2], int(sys.argv[3])
lines = [l for l in open(src, encoding="utf-8") if l.strip()]
keep = (len(lines) // gbs) * gbs
dropped = len(lines) - keep
with open(dst, "w", encoding="utf-8") as f:
    f.writelines(lines[:keep])
print(f"Prepared SFT rows: total={len(lines)}, kept={keep}, dropped={dropped}, steps_per_epoch={keep // gbs}", flush=True)
PY

# 4. Configure GPU VRAM profile for SFT (train-only, no SGLang loaded)
EXTRA_SFT_ARGS=()
DISABLE_RECOMPUTE=0
USE_BF16_MAIN_GRADS=0
if [ "${GPU_MEM_MIB}" -ge 85000 ]; then
  MAX_TOK=16384
  SGLANG_MEM=0.75
  DISABLE_RECOMPUTE=1
  VRAM_PROFILE="sft-96g-norecompute-vocab49k"
elif [ "${GPU_MEM_MIB}" -ge 70000 ]; then
  MAX_TOK=16384
  SGLANG_MEM=0.75
  DISABLE_RECOMPUTE=0
  VRAM_PROFILE="sft-80g-recompute-vocab49k"
else
  MAX_TOK=12288
  SGLANG_MEM=0.60
  DISABLE_RECOMPUTE=0
  USE_BF16_MAIN_GRADS=1
  VRAM_PROFILE="sft-40g-bf16grad-vocab49k"
  export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
  EXTRA_SFT_ARGS=(
    --use-precision-aware-optimizer
    --main-grads-dtype bf16
    --exp-avg-dtype bf16
    --exp-avg-sq-dtype bf16
  )
fi
echo "SFT VRAM Profile (${VRAM_PROFILE}): MAX_TOKENS_PER_GPU=${MAX_TOK}, DISABLE_RECOMPUTE=${DISABLE_RECOMPUTE}"

# Stop any stale Ray cluster
"${MAMBA_ROOT_PREFIX}/envs/slime/bin/ray" stop --force >/dev/null 2>&1 || true
pkill -9 -f "sglang::scheduler" >/dev/null 2>&1 || true
pkill -9 -f "sglang::detokenizer" >/dev/null 2>&1 || true
sleep 2

# Build patched SFT runner for 49k vocab
CUSTOM_SFT_RUNNER="/content/run_sft_vocab49k_patched.sh"
python3 - "${SLIME_DIR}/examples/ShopSimulator/run_sft.sh" "${CUSTOM_SFT_RUNNER}" "${VOCAB_SIZE}" "${DISABLE_RECOMPUTE}" "${USE_BF16_MAIN_GRADS}" "${EXTRA_SFT_ARGS[*]:-}" <<'PY'
import shlex, sys
src, dst, vs, disable_recompute, use_bf16_grads, extra_str = sys.argv[1:]
text = open(src, encoding="utf-8").read()
text = text.replace(
    'SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"',
    'SCRIPT_DIR="${SLIME_DIR}/examples/ShopSimulator"',
    1,
)
anchor = 'source "${SLIME_DIR}/scripts/models/qwen3.5-2B.sh"'
assert anchor in text
text = text.replace(anchor, f'{anchor}\nMODEL_ARGS=("${{MODEL_ARGS[@]/248320/{vs}}}")', 1)
if use_bf16_grads == "1":
    text = text.replace("  --accumulate-allreduce-grads-in-fp32\n", "")
    text = text.replace("--accumulate-allreduce-grads-in-fp32", "")
if disable_recompute == "1":
    for flag in (
        "  --recompute-granularity full\n",
        "  --recompute-method uniform\n",
        "  --recompute-num-layers 1\n",
    ):
        text = text.replace(flag, "")
extras = shlex.split(extra_str)
if extras:
    opt_anchor = "  --use-distributed-optimizer"
    assert opt_anchor in text
    injected = opt_anchor + "\n" + "\n".join(f"  {tok}" for tok in extras)
    text = text.replace(opt_anchor, injected, 1)
with open(dst, "w", encoding="utf-8", newline="\n") as f:
    f.write(text)
PY
chmod +x "${CUSTOM_SFT_RUNNER}"

RUN_ROOT="/content/pi-slime-work/runs/${RUN_SUITE}_${EXP_NAME}"
rm -rf "${RUN_ROOT}"

echo "=== [6/7] Running 49k-Vocab Full-Parameter SFT (${NUM_DATA_PASSES} epoch, gbs=${GLOBAL_BATCH_SIZE}, lr=${LR}) ==="
T_TRAIN_0="$(now_ts)"
cd "${SLIME_DIR}"
FULL_DATA="${SFT_JSONL}" \
HF_CHECKPOINT="${PRUNED_HF}" \
REF_MODEL_PATH="${PRUNED_DIST}" \
RUN_ROOT="${RUN_ROOT}" \
SLIME_PYTHON="${SLIME_PYTHON}" \
MEGATRON_DIR="${MEGATRON_DIR}" \
NUM_DATA_PASSES="${NUM_DATA_PASSES}" \
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE}" \
LR="${LR}" \
MIN_LR="${MIN_LR}" \
MAX_TOKENS_PER_GPU="${MAX_TOK}" \
bash "${CUSTOM_SFT_RUNNER}"
T_TRAIN_1="$(now_ts)"
TRAIN_SEC="$(python3 -c "print(round(${T_TRAIN_1}-${T_TRAIN_0}, 2))")"
echo "[TIMING] ${EXP_NAME}_train: ${TRAIN_SEC}s"

# Find exported HF checkpoint
HF_EXPORT="$(find "${RUN_ROOT}/hf" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)"
echo "Exported 49k SFT HF checkpoint: ${HF_EXPORT}"

# Verify ShopSimulator full Chinese Lucene index & launch 20-slot server for evaluation
SEARCH_DIR="${SHOP_SIM_DIR}/shop_env/search_engine"
DOCS_JSONL="${SEARCH_DIR}/resources/documents.jsonl"
NEED_REINDEX="$(python3 - "${DOCS_JSONL}" <<'PY'
import json, os, sys
p = sys.argv[1]
if not os.path.isfile(p):
    print("1")
    sys.exit(0)
lens = []
with open(p, encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 20:
            break
        lens.append(len(json.loads(line).get("contents", "")))
print("1" if (sum(lens) / max(len(lens), 1)) < 60 else "0")
PY
)"
if [ "${NEED_REINDEX}" = "1" ]; then
  echo "=== [Fix] Rebuilding full Chinese ShopSimulator Lucene index ==="
  pkill -f "pack_api.py" >/dev/null 2>&1 || true
  sleep 1
  "${SHOP_PYTHON}" - "${SHOP_SIM_DIR}/shop_env/data/items_eval_train.json" "${DOCS_JSONL}" <<'PY'
import json, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
products = json.loads(src.read_text(encoding="utf-8"))
seen = set()
dst.parent.mkdir(parents=True, exist_ok=True)
with dst.open("w", encoding="utf-8") as out:
    for p in products:
        asin = str(p.get("asin", ""))
        if not asin or asin == "nan" or len(asin) > 20 or asin in seen:
            continue
        seen.add(asin)
        parts = []
        for key in ("title", "sub_title", "category", "shop_name", "full_description"):
            val = p.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        attrs = p.get("attribute") or []
        if isinstance(attrs, list) and attrs:
            parts.append(" ".join(str(a) for a in attrs if a))
        opts = p.get("customization_options") or {}
        if isinstance(opts, dict):
            opt_vals = []
            for k, v_list in opts.items():
                if k:
                    opt_vals.append(str(k))
                if isinstance(v_list, list):
                    for item in v_list:
                        if isinstance(item, dict) and item.get("value"):
                            opt_vals.append(str(item["value"]))
            if opt_vals:
                parts.append(" ".join(opt_vals))
        out.write(json.dumps({"id": asin, "contents": " ".join(parts)}, ensure_ascii=False) + "\n")
PY
  rm -rf "${SEARCH_DIR}/indexes" && mkdir -p "${SEARCH_DIR}/indexes"
  JAVA_HOME="${SHOP_ENV_PREFIX}/lib/jvm" \
  PATH="${SHOP_ENV_PREFIX}/lib/jvm/bin:${SHOP_ENV_PREFIX}/bin:${PATH}" \
  "${SHOP_PYTHON}" -m pyserini.index.lucene \
    --collection JsonCollection \
    --input "${SEARCH_DIR}/resources" \
    --index "${SEARCH_DIR}/indexes" \
    --generator DefaultLuceneDocumentGenerator \
    --threads 8 \
    --storePositions --storeDocvectors --storeRaw
fi

# Start clean 20-slot ShopSimulator server
pkill -9 -f "pack_api.py" >/dev/null 2>&1 || true
sleep 2
(
  cd "${SHOP_SIM_DIR}/shop_env"
  JAVA_HOME="${SHOP_ENV_PREFIX}/lib/jvm" \
  PATH="${SHOP_ENV_PREFIX}/lib/jvm/bin:${SHOP_ENV_PREFIX}/bin:${PATH}" \
  PYTHONPATH="${SHOP_SIM_DIR}/shop_env" \
  nohup "${SHOP_PYTHON}" "${SHOP_SIM_DIR}/shop_env/shop_env/pack_api.py" > /content/shop_server.log 2>&1 &
)
READY=0
for i in $(seq 1 60); do
  if curl -sS --max-time 3 -X POST http://127.0.0.1:5000/api/shop_agent \
    -H 'content-type: application/json' --data '{"action":"status"}' 2>/dev/null | grep -q '"free": 20\|"free":20'; then
    READY=1
    break
  fi
  sleep 1
done
if [ "${READY}" != "1" ]; then
  echo "ERROR: ShopSimulator failed to reach 20 free slots!" >&2
  exit 1
fi
echo "ShopSimulator ready (20/20 slots free)!"

# 5. Run Standardized Eval on official_test_200.jsonl (k=1)
EXP_CFG_DIR="/content/exp_cfg"
mkdir -p "${EXP_CFG_DIR}"
EVAL_DATA="${EXP_CFG_DIR}/official_test_${EVAL_TASKS}.jsonl"
head -n "${EVAL_TASKS}" "${SLIME_DIR}/examples/ShopSimulator/data/tasks_v2/official_test_200.jsonl" > "${EVAL_DATA}"

EVAL_YAML="${EXP_CFG_DIR}/eval_${EVAL_TASKS}.yaml"
cat > "${EVAL_YAML}" <<EOF
eval:
  defaults:
    input_key: prompt
    label_key: label
    metadata_key: metadata
    n_samples_per_eval_prompt: 1
    temperature: 1.0
    top_p: 1.0
    top_k: -1
    max_response_len: 2048
  datasets:
    - name: shop_official_test_${EVAL_TASKS}
      path: ${EVAL_DATA}
      custom_generate_function_path: examples.ShopSimulator.generate.generate
      eval_task_timeout: 600
EOF

EVAL_RUNNER="/content/run_eval_vocab_${VOCAB_SIZE}.sh"
python3 - "${SLIME_DIR}/examples/ShopSimulator/run_eval.sh" "${EVAL_RUNNER}" "${VOCAB_SIZE}" <<'PY'
import sys
src, dst, vs = sys.argv[1:]
text = open(src, encoding="utf-8").read()
text = text.replace(
    'SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"',
    'SCRIPT_DIR="${SLIME_DIR}/examples/ShopSimulator"',
    1,
)
anchor = 'source "${SLIME_DIR}/scripts/models/qwen3.5-2B.sh"'
assert anchor in text
text = text.replace(anchor, f'{anchor}\nMODEL_ARGS=("${{MODEL_ARGS[@]/248320/{vs}}}")', 1)
with open(dst, "w", encoding="utf-8", newline="\n") as f:
    f.write(text)
PY
chmod +x "${EVAL_RUNNER}"

EVAL_ROOT="${RUN_ROOT}/eval_${EVAL_TASKS}"
rm -rf "${EVAL_ROOT}"
"${MAMBA_ROOT_PREFIX}/envs/slime/bin/ray" stop --force >/dev/null 2>&1 || true

echo "=== [7/7] Running Standardized Eval on ${EVAL_TASKS} tasks (HF=${HF_EXPORT}) ==="
T_EVAL_0="$(now_ts)"
cd "${SLIME_DIR}"
EVAL_CHECKPOINT="${RUN_ROOT}/checkpoints" \
HF_CHECKPOINT="${HF_EXPORT}" \
EVAL_CONFIG="${EVAL_YAML}" \
RUN_ROOT="${EVAL_ROOT}" \
SLIME_PYTHON="${SLIME_PYTHON}" \
MEGATRON_DIR="${MEGATRON_DIR}" \
PI_BIN="${PI_BIN}" \
SHOP_ENV_URL="http://127.0.0.1:5000/api/shop_agent" \
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM}" \
bash "${EVAL_RUNNER}"
T_EVAL_1="$(now_ts)"
EVAL_SEC="$(python3 -c "print(round(${T_EVAL_1}-${T_EVAL_0}, 2))")"
echo "[TIMING] ${EXP_NAME}_eval: ${EVAL_SEC}s"

# 6. Collect results, write summary, and sync BOTH results AND trained 49k SFT HF weights to private HF Dataset
DEST_DIR="${RESULTS_ROOT}/${EXP_NAME}"
mkdir -p "${DEST_DIR}"
cp -f "${RUN_ROOT}/train.log" "${DEST_DIR}/train.log"
cp -f "${EVAL_ROOT}/eval_results.json" "${DEST_DIR}/eval_results.json"
cp -f "${EVAL_ROOT}/eval.log" "${DEST_DIR}/eval.log"
cp -f "${PREPARED_DIR}/turn_examples_summary.json" "${DEST_DIR}/turn_examples_summary.json"
cp -f "${PRUNED_HF}/vocab_pruning_meta.json" "${DEST_DIR}/vocab_pruning_meta.json" || true

python3 - "${EXP_NAME}" "${GPU_NAME}" "${GPU_MEM_MIB}" "${VRAM_PROFILE}" "${TRAIN_SEC}" "${EVAL_SEC}" "${EVAL_ROOT}/eval_results.json" "${PREPARED_DIR}/turn_examples_summary.json" "${DEST_DIR}/summary.json" <<'PY'
import json, sys
exp, gpu, vram, prof, t_sec, e_sec, eval_path, prep_path, out_path = sys.argv[1:]
ev = json.load(open(eval_path, encoding="utf-8"))
prep = json.load(open(prep_path, encoding="utf-8"))
dumps = ev.get("dumps") or []
metrics = dumps[0].get("metrics", {}) if dumps else {k: v for k, v in ev.items() if k != "records"}
summary = {
    "experiment": exp,
    "gpu": gpu,
    "vram_mib": int(vram),
    "vram_profile": prof,
    "train_sec": float(t_sec),
    "eval_sec": float(e_sec),
    "prep_summary": prep,
    "metrics": metrics,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
with open(f"/content/{exp}_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print("SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
PY

upload_dir_to_hf "${DEST_DIR}" "runs/${RUN_SUITE}/${EXP_NAME}"
upload_dir_to_hf "${HF_EXPORT}" "models/${EXP_NAME}_gpt61_hf"
echo "=== [${EXP_NAME}] ALL COMPLETE & SYNCED TO HF ==="
