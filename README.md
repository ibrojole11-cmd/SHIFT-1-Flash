# SHIFT-1-Flash

SHIFT-1-Flash is an original decoder-only Transformer project. It initializes all model weights randomly and includes its own UTF-8 byte-level BPE tokenizer, licensed-data preparation, causal language-model training, resumable checkpoints, local inference, a FastAPI service, a browser chat UI, and held-out evaluation tools. It does not call an external language model. The source is published in the existing [SHIFT-1-Flash GitHub repository](https://github.com/ibrojole11-cmd/SHIFT-1-Flash), with GitHub Actions checks enabled.

**No trained checkpoint is included yet.** The current Kaggle account session was inspected on 2026-12-05: 4 CPU cores, about 31 GiB RAM, about 19.5 GiB free working storage, PyTorch `2.11.0+cpu`, and no CUDA GPU. Kaggle displayed phone verification as a prerequisite for GPU/TPU access and internet. The diagnostic session was stopped after inspection. No model training has run and no performance score is claimed.

## Project layout

```text
model/         Transformer, RMSNorm, attention, config, parameter counter
tokenizer/     Trainable byte-level BPE implementation and serialization
training/      License checks, cleaning, dedupe, tokenization, training, checkpointing
datasets/      Dataset provenance manifest example (no dataset contents included)
inference/     Local checkpoint loading and autoregressive generation
backend/       FastAPI endpoints and SQLite conversation storage
frontend/      Dark chat app, streaming, Markdown/code/math rendering
evaluation/    Held-out text scoring and isolated offline code runner
configs/       Smoke, development, and approximately 345M parameter presets
kaggle/        Kaggle training notebook template (training opt-in is false)
scripts/       Per-GPU readiness, smoke pipeline, throughput/VRAM benchmark
tests/         Architecture, tokenizer, data, checkpoint, training, API, UI checks
```

The full model has exactly **344,642,560 unique parameters** with its tied token and output embeddings. Its memory report estimates model, gradient, AdamW state, activations, and headroom before training. The estimate is conservative but is not a device benchmark. Throughput and time-to-train remain unmeasured until a hardware benchmark runs.

## GPU readiness and smoke checks

Run the readiness report first. It includes the CUDA/PyTorch versions, each GPU's type, compute capability and VRAM free/total, RAM, output/Kaggle disk space, Kaggle runtime indicators, model memory estimate, and precision support. VRAM is reported per GPU; this trainer uses `cuda:0` and does not pool memory from multiple devices.

```bash
python scripts/gpu_readiness.py --config configs/full.json --out /kaggle/working/shift1-checkpoints
```

The small end-to-end smoke uses internally generated synthetic text. It prepares and reloads the byte tokenizer, records non-commercial smoke-only provenance, runs four random-initialized updates, resumes one step from the saved checkpoint, verifies finite losses and checkpoint reload, and calls text generation. It does not use pretrained weights or claim model quality. The fixture is for educational pipeline validation only, not commercial training.

```bash
python scripts/smoke_training.py --work-dir /kaggle/working/shift1-pipeline-smoke --require-gpu
```

The Kaggle notebook runs the smoke check in its own fresh output directory. If CUDA is unavailable, it runs the small check on CPU and skips the GPU benchmark and full training.

## Install and start the local app

Use Python 3.10+ and a PyTorch build appropriate for your hardware.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Without a checkpoint, the app displays an explicit unavailable status and generation returns HTTP 503. There is no provider fallback. Set `SHIFT1_CHECKPOINT=/path/to/checkpoints/latest.pt`; the checkpoint directory must also contain `model_config.json` and `tokenizer.json`. Click **Load configured checkpoint** in Model info. For remote access, set `SHIFT1_API_KEY` and `SHIFT1_CORS_ORIGINS` to explicit trusted origins; set `SHIFT1_CHAT_DB` to a persistent SQLite path.

The Markdown renderer uses marked, DOMPurify, Highlight.js, and KaTeX from public CDNs. Without network access, replies remain safely displayed as text; the local chat and API do not depend on an external model service.

## Use licensed data and prepare tokens

Supply text you are allowed to use for model training. Supported inputs are `.txt` (one document per line) and `.jsonl` (a string `text` field or a `messages` array). The prep script rejects data without a manifest describing each source's name, URL, exact license, and permitted training use. It normalizes whitespace, deduplicates through a temporary SQLite hash index, assigns stable train/validation splits, and streams token files without retaining the corpus in RAM. No dataset is bundled or downloaded by this project.

Copy and edit the example manifest. Keep its `data_path` equal to the input path given on the command line:

```bash
cp datasets/manifest.example.json datasets/manifest.json
# Replace the example source and license details; do not leave placeholder terms.
python training/prepare.py \
  --data /kaggle/input/your-licensed-data/train.jsonl \
  --manifest datasets/manifest.json \
  --out /kaggle/working/shift1-data \
  --vocab-size 8192
```

The default tokenizer training sample is limited to two million characters; change `--max-train-chars` deliberately. The tokenizer is a dependency-free byte-level BPE implementation. Byte coverage means any UTF-8 text can be encoded, even if a merge was never learned.

## Inspect hardware, then train

```bash
python scripts/estimate_resources.py --config configs/smoke.json --out checkpoints
python scripts/benchmark.py --config configs/full.json --warmup-steps 3 --measure-steps 10
python training/train.py --config configs/smoke.json --tokens /path/to/prepared-data --out checkpoints --dry-run
```

`--dry-run` only reports parameter, RAM, disk, device, and memory estimates. A small CPU smoke run can be started explicitly with `configs/smoke.json`. Development and full presets require CUDA; they refuse to start when CUDA is absent. The full preset is 26 layers, width 1024, vocabulary 16,000, and context 1024 (roughly 345M tied-embedding parameters). Adjust batch size and architecture for the actual GPU before training.

To start a short actual training run, use a reviewed license manifest and prepared data:

```bash
python training/train.py --config configs/smoke.json --tokens /path/to/prepared-data --out /path/to/persistent-checkpoints
```

Training saves `latest.pt`, the newest step checkpoint, model configuration, tokenizer, metrics JSONL, optimizer/scheduler state, step count, token count, and validation loss. Older step checkpoints are pruned so repeated saves do not exhaust disk. `--resume /path/to/checkpoint-step-00001000.pt` continues an interrupted run. Keep `--out` on persistent storage: Kaggle session working storage is temporary until the notebook output is saved as a version and preserved or exported as a dataset for the next session.

The full preset's default `max_steps` is a configuration, not a duration promise. Run `scripts/gpu_readiness.py` and `scripts/benchmark.py` on the actual GPU before selecting a training budget. The 345M benchmark uses synthetic batches, saves no weights, and reports measured tokens/second and peak allocated/reserved VRAM on `cuda:0`. It estimates the 300,000-step compute time and 10%, 25%, and 50% planning allowances for validation/checkpoint overhead. These allowances are not measured and session limits, interruptions, and data preparation remain excluded. The full configuration is 19,660,800,000 tokens at batch size 4, context 1024, and accumulation 16. Compute-only hours are `19,660,800,000 / measured_tokens_per_second / 3600`.

### Instruction fine-tuning

Use a separate, properly licensed role-based JSONL dataset. `prepare_sft.py` preserves conversation boundaries, masks user/system tokens from the loss, and supervises assistant responses. It uses the tokenizer learned during pretraining:

```bash
python training/prepare_sft.py \
  --data /kaggle/input/your-licensed-instructions/train.jsonl \
  --manifest datasets/instruction-manifest.json \
  --tokenizer /path/to/pretraining-checkpoint/tokenizer.json \
  --context-length 512 \
  --out /kaggle/working/shift1-sft-data
python training/train.py \
  --config configs/sft-smoke.json \
  --tokens /kaggle/working/shift1-sft-data \
  --out /kaggle/working/shift1-sft-checkpoints \
  --init-from /path/to/pretraining-checkpoint/latest.pt
```

`--init-from` loads pretraining weights but starts a new optimizer/scheduler and resets the SFT step counter. `--resume` restores the whole current-stage checkpoint, including optimizer and scheduler state.

## Kaggle notebook workflow

1. Enable GPU after Kaggle account verification and inspect runtime resources with `scripts/estimate_resources.py`.
2. Attach the licensed data as a Kaggle input and prepare token files under `/kaggle/working`.
3. Point training output at `/kaggle/working/shift1-checkpoints`; after each checkpoint interval, save a Kaggle notebook version so its output is preserved.
4. Add a preserved checkpoint output or exported checkpoint dataset as an input in the next session, then resume with `--resume`.
5. Keep `training_metrics.jsonl`, `latest.pt`, `tokenizer.json`, and `model_config.json` together. Do not rely on an unversioned active session as the only checkpoint copy.

The Kaggle editor's environment diagnostic notebook is separate from this source tree. The inspected runtime had no CUDA GPU (4 CPU cores, about 31 GiB RAM, and about 19.5 GiB free working storage); GPU access required account verification. This repository includes a reusable GPU preparation notebook at `kaggle/SHIFT-1-Flash_Training.ipynb`. It checks readiness, runs the opt-in-sized smoke and GPU benchmark when possible, and keeps the full-training switch off by default.

For Kaggle session persistence, keep outputs under `/kaggle/working/shift1-checkpoints` and use **Save Version** with notebook outputs preserved. To continue in a later session, attach the saved output, locate its mounted `latest.pt`, and pass that path with `--resume`. The checkpoint contains model, optimizer, scheduler, step/token counters, and RNG state; the trainer checks that resumed data provenance matches.

### Exact full-pretraining sequence

Only start this after account verification, a successful GPU smoke, a successful 345M benchmark, and a reviewed manifest for the actual training corpus. Confirm that the learned tokenizer has vocabulary size 16,000 if you want the exact 344,642,560-parameter configuration. No `--init-from` option is used, so the model starts from random initialization.

```bash
python scripts/gpu_readiness.py --config configs/full.json --out /kaggle/working/shift1-checkpoints
python scripts/smoke_training.py --work-dir /kaggle/working/shift1-pipeline-smoke --require-gpu
python scripts/benchmark.py --config configs/full.json --warmup-steps 3 --measure-steps 10
python training/prepare.py \
  --data /kaggle/input/your-licensed-data/train.jsonl \
  --manifest /kaggle/input/your-licensed-data/license_manifest.json \
  --out /kaggle/working/shift1-data \
  --vocab-size 16000
python training/train.py \
  --config configs/full.json \
  --tokens /kaggle/working/shift1-data \
  --out /kaggle/working/shift1-checkpoints \
  --require-gpu
```

After training starts, use **Save Version** periodically and preserve notebook outputs. To resume, attach the saved output in the next Kaggle session and use its mounted `latest.pt` with the same training command plus `--resume /kaggle/input/<saved-output>/latest.pt`. The output directory must also retain the saved tokenizer, model configuration, and dataset provenance report.

## API and persistent chat

The API includes health, model info/load, text generation, SSE streaming, tokenizer info, training status, evaluation results, generation settings, and SQLite conversation create/list/read/rename/delete/message/regenerate routes. The chat frontend calls only this local API. Conversation IDs isolate message histories. Code output is rendered as highlighted text with copy controls; the production API never executes generated code.

For an SSE client, `POST /conversations/{id}/messages/stream` yields JSON `delta` events and `[DONE]`. Stop sends an aborted HTTP request. Settings and histories persist in SQLite; the browser stores only connection settings and the optional API key.

## Evaluation and code sandbox

`evaluation/evaluate.py` requires a held-out JSONL benchmark and a separate license manifest. It reports generation exact-match and normalized unigram token-F1 by category, with prompt/reference/output records and a hash of the input benchmark. These overlap metrics are not semantic-quality or safety scores. The results endpoint reports nothing until a results file exists.

```bash
python evaluation/evaluate.py \
  --checkpoint /path/to/checkpoints/latest.pt \
  --benchmark /path/to/held-out/benchmark.jsonl \
  --manifest datasets/held-out-manifest.json \
  --out evaluation/results.json
```

`evaluation/code_sandbox.py` is a developer-only offline benchmark runner. It uses Docker with no network, a read-only filesystem, dropped capabilities, non-root UID, CPU/memory/process limits, and a timeout. It is not exposed by FastAPI. Review Docker images and use only controlled benchmark tasks; never execute arbitrary client code in the production API.

## Tests

```bash
python -m pytest -q
```

GitHub Actions completed the latest run successfully: all 16 Python tests passed, and the frontend JavaScript syntax check passed. Tests cover model shapes, exact parameter counting, causal masking, gradients, optimizer updates, tokenizer UTF-8 round-tripping and save/load, dataset manifest enforcement/deduplication, SFT prompt masking and batching, checkpoint restoration, API model-unavailable behavior, conversation isolation, and static chat integration. The next CI run also checks the Kaggle notebook source and runs the generated-data pipeline smoke on CPU. A full GPU checkpoint generation test is pending GPU access; no trained model or quality score is claimed.

## Current project status

- Implemented in this source tree: randomly initialized Transformer, BPE tokenizer, licensed-data gate, text preparation, training loop and resumable checkpoints, per-GPU readiness report, generated-fixture smoke, throughput/VRAM benchmark, inference sampling/streaming, FastAPI backend, SQLite chat history, chat UI, held-out scoring, code sandbox, and test suite.
- Published and verified: the project source is on `main` in `ibrojole11-cmd/SHIFT-1-Flash`; the latest GitHub Actions run passed all 16 Python tests and the frontend syntax check.
- Not completed: no trained checkpoint or real evaluation scores exist. Kaggle GPU/internet access remains gated on account verification; host Python/Git launchers also require Apple Command Line Tools that are not installed.
