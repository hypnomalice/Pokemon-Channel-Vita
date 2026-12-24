#!/usr/bin/env bash
set -euo pipefail
: "${VITA_AGENT_PY:?Set VITA_AGENT_PY to the path of vita_agent.py}"
VA="python3 ${VITA_AGENT_PY}"

CMD="${1:-status}"
shift || true

case "$CMD" in
  deploy)
    VPK_LOCAL="$1"
    VPK_REMOTE="$2"
    TITLE_ID="${3:-PKCH00001}"
    $VA session connect
    $VA app close "$TITLE_ID" || true
    $VA fs upload --overwrite --yes --skip-hash "$VPK_LOCAL" "$VPK_REMOTE"
    $VA app install --yes --timeout 120 "$VPK_REMOTE"
    $VA app launch "$TITLE_ID"
    echo "[deploy] launched $TITLE_ID from $VPK_REMOTE"
    ;;
  log)
    REMOTE_LOG="${1:-ux0:data/pokechan/bench_err.log}"
    LOCAL_LOG="${2:-/tmp/vita_log.txt}"
    $VA session connect
    $VA app running || true
    rm -f "$LOCAL_LOG"
    $VA fs download "$REMOTE_LOG" "$LOCAL_LOG"
    echo "=== $REMOTE_LOG ==="
    cat "$LOCAL_LOG"
    ;;
  screen)
    OUT="${1:-dist/vita_screen.png}"
    $VA session connect
    $VA screen capture --output "$OUT"
    ls -lh "$OUT"* 2>/dev/null || true
    ;;
  status)
    $VA session connect
    $VA app running
    $VA fs ls ux0:data/pokechan
    ;;
  *)
    $VA "$CMD" "$@"
    ;;
esac
