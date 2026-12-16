# Full-page Russian HTR benchmark

The benchmark compares full-page OCR predictions with Label Studio ground truth using CER/WER and reports processing throughput. It does not segment pages or alter image resolution.

## Synthetic data for mixed A4 documents

The current comparison of page-level synthetic generation methods, reproduction notes, and the local A4 page compositor are documented in [research/synthetic_a4/README.md](research/synthetic_a4/README.md).

## Experiment results

The chronological experiment log, including baseline and fine-tuning results, is maintained in [EXPERIMENTS.md](EXPERIMENTS.md). Aggregate CER/WER and per-page averages are labeled separately there; runs are compared directly only when they use the same evaluation manifest.

## Backends

- `chandra-vllm`: Chandra OCR 2 through its OpenAI-compatible vLLM endpoint, with Chandra image and output helpers.
- `openai`: an OpenAI-compatible vLLM endpoint, intended for Qwen.

The vLLM server runs separately from the benchmark. Start the appropriate model server from its local checkpoint first; the benchmark connects to its `/v1` endpoint. The benchmark client does not launch a server or choose its GPU topology.

## Run from a config

Set the three local paths once. Copy the template, edit the paths, then load them into the shell:

```bash
cp configs/local.env.example configs/local.env
# Edit configs/local.env with the manifest and local model directories.
set -a
source configs/local.env
set +a
```

The run configs expand `${HTR_MANIFEST}` and resolve relative output paths from `configs/`. The model path is used only when starting its server; `model` in the run config is the alias served by vLLM.

If the Chandra server is not already running on port 8000, start vLLM directly from the local checkpoint directory:

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve "$CHANDRA_MODEL_DIR" \
  --served-model-name chandra \
  --dtype bfloat16 \
  --max-model-len 18000 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --mm-processor-kwargs '{"min_pixels":3136,"max_pixels":6291456}' \
  --host 127.0.0.1 \
  --port 8000
```

Run the 8-page pilot, then the full validation set:

```bash
python fullpage_ocr_benchmark.py run --config configs/chandra-pilot.json
python fullpage_ocr_benchmark.py run --config configs/chandra-full-rp105.json
```

Run the baseline with repetition penalty disabled, then compare:

```bash
python fullpage_ocr_benchmark.py run --config configs/chandra-full-rp100.json
python fullpage_ocr_benchmark.py compare \
  runs/chandra-full-rp105 runs/chandra-full-rp100 \
  --csv runs/chandra-repetition-comparison.csv
```

To check whether the n-gram detector is stopping too early on repeated layout tokens, run `configs/chandra-full-rp105-pattern3.json`. It changes only `repetition_min_pattern_size` from 1 to 3 and writes to a new output folder. For a penalty comparison with that detector setting held fixed, run `configs/chandra-full-rp100-pattern3.json` and compare those two output folders.

Start Qwen's local vLLM server on both GPUs and port 8001, then run its config:

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve "$QWEN_MODEL_DIR" \
  --served-model-name Qwen/Qwen3.5-27B \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.85 \
  --host 127.0.0.1 \
  --port 8001

python fullpage_ocr_benchmark.py run --config configs/qwen-full.json
```

## Qwen4 baseline

The Qwen4 baseline uses the FP8 [`Qwen/Qwen4-35B-A3B-FP8` checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on the same 174-page manifest as the existing Qwen3.5 and Qwen3.8 FP8 experiments in `results/experiments`. The config pins the manifest SHA256 (`a605372e…bd91552`) and stops if `HTR_MANIFEST` points to another dataset. Prompt, FP8 precision, batch size, loop detection/retry, and 12,288-token output ceiling match the earlier Qwen runs. Its decoding setting is `reasoning_effort=off`; output goes to `runs/qwen4-original174`.

Qwen4 currently needs the dedicated [vLLM image](https://github.com/vllm-project/vllm/blob/main/recipes/models/Qwen/Qwen4-35B-A3B.yaml); the Qwen4 recipe calls for a nightly build rather than a standard pip release. The launcher keeps that runtime separate from the benchmark Python environment and raises the first-start timeout for Blackwell kernel compilation:

```bash
bash scripts/serve_qwen4.sh
```

If vLLM needs to run in a separate Python environment instead, install only its server dependencies into a fresh venv. Qwen4 needs the nightly wheel, so use `uv` with the vLLM nightly index; the vLLM wheel supplies its compatible PyTorch stack. Do not mix this environment with `requirements.txt` or `requirements-train.txt`.

```bash
uv venv --python 3.12 .venv-vllm-qwen4
source .venv-vllm-qwen4/bin/activate
uv pip install --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly \
  -r requirements-vllm-qwen4.txt
bash scripts/serve_qwen4_native.sh
```

The vLLM docs recommend `uv` for nightly indexes because plain `pip` can select a stable PyPI build instead of the nightly. The current NVIDIA nightly wheel uses CUDA 13.2; check the host driver before using the native venv. The Docker launcher avoids this Python/CUDA dependency resolution.

On the machine that has the manifest and image files, use the existing benchmark environment, load `HTR_MANIFEST` from `configs/local.env`, then run the client:

```bash
set -a
source configs/local.env
set +a
python fullpage_ocr_benchmark.py run --config configs/qwen4-original174.json
```

To compare the aggregate CER/WER and throughput with the earlier experiment summaries:

```bash
python scripts/compare_experiment_summaries.py results/experiments runs/qwen4-original174
```

The launcher binds the API to localhost on port 8002. If the benchmark client runs on a different machine from the GPU server, forward that port with SSH and keep the config endpoint at `127.0.0.1:8002`. The FP8 checkpoint has about 40 GB of GPU weights and uses about 21 GB of host RAM for its n-gram table, plus runtime headroom; keep at least 60 GB free in the model cache. Two Blackwell GPUs have ample memory for this setup. The first server start downloads the checkpoint and may compile kernels for several minutes.

Each JSON file contains the endpoint, batch size, retry policy, repetition controls, and output folder. `HTR_MANIFEST` selects the same validation manifest for each run; the runner evaluates every row in it. Change values in a JSON file when you want a different setup; the model checkpoint path is used by the separate vLLM server, while the `model` field here is the server's served name.

For Chandra, the runner sends concurrent OpenAI-compatible requests to vLLM and uses Chandra's image scaling, prompt mapping, and output parsers. For the OpenAI-compatible backend, the client also submits concurrent requests so vLLM can use continuous batching. `--batch-size` controls client-side concurrency. Start with a modest value and increase it while monitoring GPU memory and server throughput.

Chandra uses a mild vLLM `repetition_penalty` of 1.05 on normal requests. If a loop is detected, only that page's retry and OCR fallback raise the penalty by 0.05, up to 1.2. This avoids applying the stronger penalty to every page. vLLM's n-gram detector is also enabled by default (`max_pattern_size=5`, `min_pattern_size=1`, `min_count=8`). It can stop genuine loops early, but may also stop legitimate repeated form/layout patterns; returned text is still scored. If the server does not support `repetition_detection`, the runner retries without that field and records that it was unavailable. The client makes one repeat-aware retry by default (`--chandra-repeat-retries 1`). If an `ocr_layout` response still repeats or reaches the token ceiling, it tries that page once with the simpler `ocr` prompt. It scores the final response even if it still repeats or is cut off, and stores the initial output when fallback runs. The `rp100` config disables penalty escalation for a clean baseline. The default Chandra ceiling is 4096 tokens; all 46 non-looping responses in the attached 50-page run were below 3000 tokens. Raise the ceiling if legitimate pages need longer output. Transient vLLM request failures receive up to two retries; if inference still fails, the page is scored with an empty transcription so it remains in the metric denominator.

Results are append-only and resumable. Successful task IDs are skipped on resume; transient errors are retried. Looping and token-limited outputs remain scored results. Use a separate output folder for each model/configuration. `run_config.json` records the manifest hash, backend, retry policy, batch size, token limit, and timing semantics. Batched `seconds` values are amortized per-page throughput time; `batch_seconds` is the measured wall time for that batch.

## Prepare a manifest from Label Studio

`prepare` converts the Label Studio export into a reproducible manifest containing every valid task ID, image path, human transcript and image hash. It does not divide the set into dev/test subsets.

```bash
python download_label_studio.py --project-id PROJECT_ID --output data/label-studio-validation --mode annotated
python fullpage_ocr_benchmark.py prepare \
  --dataset data/label-studio-validation \
  --output data/validation_174.jsonl
wc -l data/validation_174.jsonl
```

Check the `prepare` summary and `wc -l`: both should show 174 valid rows. If they show 50, the Label Studio export folder contains only 50 tasks or the rest lack valid images/annotations; use the complete export before preparing again. Then set `HTR_MANIFEST` in `configs/local.env` to the absolute path of `data/validation_174.jsonl`.

## School Notebooks RU

The local COCO export has official `train`, `val`, and `test` files. This converter builds page-level transcripts from text-bearing categories (`pupil_text`, `pupil_comment`, `teacher_comment`), ordering words by annotated line geometry. It creates separate manifests for the official validation and test splits; training pages are not included in evaluation.

```bash
python prepare_school_notebooks.py \
  --root /home/arseniy/data/school_notebooks_RU \
  --split val \
  --output data/open_manifests/school_notebooks_val.jsonl
python prepare_school_notebooks.py \
  --root /home/arseniy/data/school_notebooks_RU \
  --split test \
  --output data/open_manifests/school_notebooks_test.jsonl
```

Run both OCR models on the same official validation split, then compare:

```bash
python fullpage_ocr_benchmark.py run --config configs/chandra-school-val.json
python fullpage_ocr_benchmark.py run --config configs/qwen-school-val.json
python fullpage_ocr_benchmark.py compare \
  runs/school-notebooks-val-chandra-pattern3 runs/school-notebooks-val-qwen \
  --csv runs/school-notebooks-val-comparison.csv
```

After selecting a configuration on validation, use the corresponding `*-test.json` configs for the held-out test split. The raw Qwen test run hit its token ceiling on task `school-notebooks-test-57`; `configs/qwen-school-test-guarded.json` enables vLLM repetition detection and one bounded retry for a follow-up run. Its final output, including any output that still reaches the ceiling, remains scored.

## HWR200

HWR200 JSON annotations contain a transcript for the whole document, while each `hw_dataset/<id>/<item>/...` folder contains its pages. `prepare_hwr200.py` therefore creates document-level manifest rows with an ordered list of page images. It creates separate manifests for scans, light photos, and dark photos instead of counting the same text three times. For model development, create train/val/test manifests by source folder ID, grouped across annotation classes and modalities. Groups with the same source-class profile are distributed proportionally across splits, and the same ID receives the same split in every modality. Reuse-reference links are not grouped transitively because they connect most of the corpus and can leave validation with only one source class.

The HWR200 folder currently available on this machine is only a fragment: it has 300 annotation/image pairs per modality (20 FPR, 20 Originals, 260 Reuse) and 1,091 page images. Its manifests are named `hwr200_subset_*.jsonl`; do not use those for full-dataset results. The converter requires an explicit root path to avoid silently using this fragment.

```bash
python prepare_hwr200.py --root /absolute/path/to/full/HWR200 --modality scans \
  --split-manifests --output data/open_manifests/hwr200_scans.jsonl
python prepare_hwr200.py --root /absolute/path/to/full/HWR200 --modality light \
  --split-manifests --output data/open_manifests/hwr200_light.jsonl
python prepare_hwr200.py --root /absolute/path/to/full/HWR200 --modality dark \
  --split-manifests --output data/open_manifests/hwr200_dark.jsonl
```

Each command writes `_train.jsonl`, `_val.jsonl`, and `_test.jsonl` beside the requested output name. The split is deterministic with seed 42. First compare models on `val`; reserve `test` for a final run after choosing the model and decoding settings. The runner OCRs each document's pages in filename order, joins their outputs, and scores against that document's `full_text`.

```bash
HTR_MANIFEST="$PWD/data/open_manifests/hwr200_scans_val.jsonl" \
HTR_OUTPUT="$PWD/runs/hwr200-scans-val-chandra" \
python fullpage_ocr_benchmark.py run --config configs/chandra-hwr.json

HTR_MANIFEST="$PWD/data/open_manifests/hwr200_scans_val.jsonl" \
HTR_OUTPUT="$PWD/runs/hwr200-scans-val-qwen-guarded" \
python fullpage_ocr_benchmark.py run --config configs/qwen-hwr-guarded.json

python fullpage_ocr_benchmark.py compare \
  runs/hwr200-scans-val-chandra runs/hwr200-scans-val-qwen-guarded \
  --csv runs/hwr200-scans-val-comparison.csv
```

Repeat with `hwr200_light_val.jsonl` and `hwr200_dark_val.jsonl` if you need modality-specific comparisons. When model and decoding settings are frozen, run the chosen setup once on the matching `_test.jsonl`. Use only `_train.jsonl` for training. The repository currently contains `hwr200_subset_*.jsonl` only for pipeline smoke checks.

## Compare runs

```bash
python fullpage_ocr_benchmark.py compare runs/chandra-vllm runs/qwen-vllm
```

Runs must use the same manifest hash. The comparison uses exactly the pages with a score in every run, including pages where a request failed and was scored as an empty transcription.

## Dependencies

```bash
pip install -r requirements.txt
```

## First Qwen 9B HTR LoRA pilot

This pilot trains a LoRA adapter on the official School Notebooks `train` split. It starts with this single-page set so the training image and full-page transcript match the current inference unit. HWR200 remains in validation only for this pilot: its transcript is document-level across multiple pages, while the current benchmark sends each page separately. Add HWR200 to training after the Qwen path uses the same multi-image document format for training and evaluation.

The pilot uses the already-downloaded, non-quantized `Qwen3.5-9B` checkpoint. Its raw HWR score is weaker than 27B, so this is a test of whether HTR adaptation can make the smaller model viable. The local checkpoint must not have a `quantization_config`; the training launcher checks this and stops if the weights are quantized. Keep training dependencies in a separate environment so they do not change the vLLM environment.

Copy these files from the development workspace to `~/proj/htr-main` on the workstation: `prepare_qwen_sft.py`, `requirements-train.txt`, `scripts/train_qwen9b_htr_lora.sh`, `scripts/export_qwen_htr_lora.sh`, and `configs/qwen-htr-train.env.example`.

```bash
cd ~/proj/htr-main
conda create -n htr-train312 python=3.12 -y
conda activate htr-train312
python -m pip install -r requirements-train.txt

python prepare_school_notebooks.py \
  --root /home/mokin-a/proj/data/HTR/school_notebooks_RU \
  --split train \
  --output data/open_manifests/school_notebooks_train.jsonl

python prepare_qwen_sft.py \
  --manifest data/open_manifests/school_notebooks_train.jsonl \
  --output data/training/school_notebooks_train_sft.jsonl

cp configs/qwen-htr-train.env.example configs/qwen-htr-train.env
# Edit QWEN_TRAIN_MODEL_DIR to the non-quantized local Qwen3.5-9B directory.
nvidia-smi
bash scripts/train_qwen9b_htr_lora.sh
```

The SFT converter rejects rows outside the `train` split and verifies every image path. The pilot runs one epoch with LoRA, BF16, two-GPU DDP, batch size 1 per GPU, and gradient accumulation 8. It writes standard PEFT adapter checkpoints under `QWEN_HTR_OUTPUT_DIR`; the export script selects the latest `checkpoint-*` directory.

After training, export a merged copy for the existing benchmark:

```bash
bash scripts/export_qwen_htr_lora.sh
```

Serve the merged directory shown by the script on port 8001 with alias `Qwen/Qwen3.5-9B-HTR`. Then evaluate on the unchanged School validation and HWR v3 validation manifests with `configs/qwen-hwr-guarded.json`, setting `--model Qwen/Qwen3.5-9B-HTR` and a new output folder for each run. Keep both test splits unused until the training settings are frozen.
