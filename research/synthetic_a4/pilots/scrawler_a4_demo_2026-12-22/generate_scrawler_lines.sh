#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: ATTEMPTS=4 $0 /path/to/Scrawler-open /path/to/new-output-dir" >&2
  exit 2
fi

SCrawlerRepo="$1"
OutputRoot="$2"
Attempts="${ATTEMPTS:-1}"
ScriptDir="$(cd -- "$(dirname -- "$0")" && pwd)"

if [[ -e "$OutputRoot" ]]; then
  echo "Output path already exists: $OutputRoot" >&2
  exit 2
fi

mkdir -p "$OutputRoot"
cd "$SCrawlerRepo"

python write_line.py "$ScriptDir/contract_paragraph_lines.txt" "$OutputRoot/contract_batch" \
  --ref examples/ref_hwr200.npy --ref-text 'незаменима, как средство развития' \
  --attempts "$Attempts" --seed 401
python write_line.py "$ScriptDir/application_paragraph_lines.txt" "$OutputRoot/application_batch" \
  --ref examples/ref_hwr200.npy --ref-text 'незаменима, как средство развития' \
  --attempts "$Attempts" --seed 402

python "$ScriptDir/split_scrawler_batch.py" \
  --batch-dir "$OutputRoot/contract_batch" --out-dir "$OutputRoot/source_lines" \
  --names contract_paragraph_1,contract_paragraph_2,contract_paragraph_3,contract_paragraph_4,contract_paragraph_5,contract_paragraph_6
python "$ScriptDir/split_scrawler_batch.py" \
  --batch-dir "$OutputRoot/application_batch" --out-dir "$OutputRoot/source_lines" \
  --names application_paragraph_1,application_paragraph_2,application_paragraph_3,application_paragraph_4,application_paragraph_5,application_paragraph_6,application_paragraph_7,application_paragraph_8,application_paragraph_9

echo "Scrawler paragraph outputs: $OutputRoot"
