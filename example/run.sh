#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ---- Active config: conservative semantic_v2 NS tokenizer ----
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type semantic_v2 \
    --d_model 72 \
    --user_ns_tokens 7 \
    --item_ns_tokens 3 \
    --num_queries 2 \
    --semantic_token_dropout 0.1 \
    --amp_dtype auto \
    --use_time_context \
    --time_context_version relative \
    --seq_pooling recency \
    --seq_time_embedding_mode domain \
    --use_seq_activity_context \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    "$@"

# ---- Alternative config: GroupNSTokenizer driven by ns_groups.json ----
# Uses feature grouping from ns_groups.json (7 user groups + 4 item groups).
# With d_model=64 and num_ns=12 (7 user_int + 1 user_dense + 4 item_int),
# only num_queries=1 satisfies d_model % T == 0 (T = num_queries*4 + num_ns).
# To switch, comment out the block above and uncomment the block below.
#
# python3 -u "${SCRIPT_DIR}/train.py" \
#     --ns_tokenizer_type group \
#     --ns_groups_json "${SCRIPT_DIR}/ns_groups.json" \
#     --num_queries 1 \
#     --emb_skip_threshold 1000000 \
#     --num_workers 8 \
#     "$@"
