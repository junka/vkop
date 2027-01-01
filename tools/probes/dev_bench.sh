#!/system/bin/sh
# One decode config, profile lines only. Env vars are inherited from the caller:
#   VKOP_NO_ACT_REUSE=1 VKOP_GRAPH_SEGMENT=261 ./bench.sh 3
M=/sdcard/Android/data/com.vkop.llm/files/models
cd /data/local/tmp || exit 1
printf '你好\n' | ./llm_chat "$M/llm.vkopbin" "$M/embed_tokens.bin" "$M/qwen3_vl.bin" \
  "${1:-3}" --max-kv 512 2>&1 |
  grep -E 'runprof|^\[r[0-9]+\]|^\[graph\]|^\[activation-reuse\]|^\[prefill\]|segt'
