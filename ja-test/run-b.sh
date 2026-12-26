#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d ./trial-B-XXXXXXXX)
echo "保存先 $out"
python3 ja.py run B -o "$out/B.txt" "$@" || {
  if [[ ! -s "$out/B.txt" ]]; then exit 1; fi
  echo '形式の要確認箇所があります。点数とは別に確認してください。' >&2
}
python3 ja.py grade "$out/B.txt" -o "$out/B.json" "$@"
python3 ja.py compare previous-A.json "$out/B.json" | tee "$out/comparison.txt"
