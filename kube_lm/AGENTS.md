# KubeLM — Data Engineering Agent Instructions

## Mission
Build a reproducible, inspectable data-engineering pipeline for **KubeLM**, a small language model intended for Kubernetes troubleshooting. This repository covers **dataset inventory, extraction, cleaning, deduplication, splitting, normalization, validation, and eventual tokenization/publishing**. Model architecture, GPU training, SFT training loops, RL algorithms, and HTTP serving belong to separate project workstreams.

Read `PROGRESS.md` before making changes. The user prefers concise status updates and scoped, incremental implementation—not a massive one-shot solution.

## Existing Azure infrastructure
- Subscription: `Visual Studio Enterprise Subscription`
- Resource group: `kubelm-rg`
- Region: `West US 2`
- Storage account: `kubelmstorage01` (Blob Storage, Standard, Hot, LRS)
- Blob containers (all private):
  - `pretraining-data`
  - `sft-data`
  - `rl-data`
  - `evaluation-data`

### Strict storage naming rule
**Do not create virtual directories or blob-name prefixes containing `/` inside these containers.** All blob objects live at each container's root. Preserve existing raw blobs. All **new processed blob files** must start with the literal filename prefix `processed-`, e.g. `processed-fineweb-train.jsonl`. Local *source-code* directories are fine; the no-directories rule applies to **Azure Blob Storage**.

## Current raw blobs (observed from user's Azure CLI listing, 2026-11-22)

| Container | Existing blobs |
|---|---|
| `pretraining-data` | `fineweb-edu-001.parquet` (2,152,819,114 bytes), `website-main.zip` (352,465,394 bytes) |
| `sft-data` | `cloudopsbench.tar.gz` (345,006,737 bytes), `alpaca.json` (980,443 bytes) |
| `rl-data` | Empty; expected for now |
| `evaluation-data` | `rcaeval.tar.gz` (3,331,187,379 bytes), `itbench-sre-scenario-<ID>.tar.gz` files, and `itbench-sre-scenario-<ID>-traces.tar.gz` files |

Source repositories:
- FineWeb-Edu: `https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu` (only one shard from `sample-10BT` transferred)
- Kubernetes English docs: `https://github.com/kubernetes/website` (the ZIP is the *website repository*, not a pre-cleaned English-docs export)
- Cloud-OpsBench: `https://huggingface.co/datasets/LLM4Ops/Cloud-OpsBench`
- KubeFix: `https://huggingface.co/datasets/andyburgin/kubefix`
- RCAEval: `https://huggingface.co/datasets/phamquiluan/RCAEval`
- ITBench-Lite: `https://huggingface.co/datasets/ibm-research/ITBench-Lite` (selected SRE files)

**Source inspection status:** You have *not* yet inspected the actual files through this agent workspace. A previous Cloud Shell check confirmed that `cloudopsbench.tar.gz` can be listed with `tar -tzf`, contains 754 incident `metadata.json` entries matching a particular path pattern, and contains `index.jsonl`. Treat all other schemas, record counts, archive completeness, and contents as unverified until inspected. Do not invent fields or assume example schemas match reality.

## First task: inventory and read-only inspection
1. Inspect local workspace; don't assume Azure access is configured. Before running commands against Azure, check identity/subscription and permissions. Prefer `az login` / Microsoft Entra RBAC (`--auth-mode login`) where the user has appropriate Storage Blob Data Reader/Contributor roles. Never print account keys, SAS tokens, connection strings, or secrets.
2. Implement an inventory command that lists blobs/sizes, identifies source format, optionally checks content signatures and archive members, and writes a **local** report. Avoid downloading multi-GB datasets until needed.
3. For each dataset, inspect a small sample and report its **real** schema, content quality risks, approximate usable record count, and license/provenance. Read-only inspection first; do not overwrite or delete raw blobs.
4. In particular, verify the Cloud-OpsBench archive against its index (presence of 754 metadata files alone is not proof every evidence artifact is usable). Verify RCAEval and selected ITBench archives separately.

## Canonical processing design

### Pre-training (`pretraining-data`)
- **FineWeb-Edu:** Stream Parquet rows with PyArrow; extract the real `text` field and usable provenance/quality metadata. Filter empty/unreadable content, normalize carefully, remove unwanted boilerplate where justified, deduplicate documents; preserve source identifiers for traceability. Don't assume exact field names except after inspecting actual schema.
- **Kubernetes documentation:** Read only English docs under the website ZIP's `content/en/docs/` tree (adjust for ZIP root after inspecting). Retain meaningful Markdown prose **and technical material such as code blocks, shell commands, YAML snippets and errors**. Exclude menus/site chrome, unrelated files, generated UI artifacts, and binary assets. Preserve document paths/URLs where available.
- Produce cleaned, inspectable JSONL. A proposed common structure is `{ "id": "...", "source": "...", "text": "...", "split": "train|validation" }`; refine only after seeing source data, and document it. Use **deterministic** document-level splits and deduplication. Keep a small validation partition, and prevent overlap across partitions.
- Example blob names: `processed-fineweb-train.jsonl`, `processed-fineweb-validation.jsonl`, `processed-kubernetes-train.jsonl`, `processed-kubernetes-validation.jsonl`.

### Supervised fine-tuning (`sft-data`)
- Inspect `alpaca.json` (KubeFix) and Cloud-OpsBench source formats; do not assume the contents are already directly interchangeable.
- Convert suitable records to standardized troubleshooting **prompt / evidence / expected answer** examples with source ID and incident grouping. Preserve labels and provenance.
- **Keep ground-truth answers out of the input/evidence** presented to the model. Reserve entire related incidents/groups from evaluation before creating any training, pre-training, or RL examples to avoid leakage.
- Sample output naming: `processed-sft-train.jsonl`, `processed-sft-validation.jsonl`.

### Reinforcement learning (`rl-data`)
- No independent raw dataset has been downloaded. Later derive prompts, evaluation references, and potential reward criteria from **eligible training incidents only**, never held-out evaluation cases. Do not fabricate reward scores. This work is deferred until the RL workstream defines the actual reward mechanism.

### Evaluation (`evaluation-data`)
- Inspect RCAEval and ITBench-Lite SRE archives (base observations, optional traces, ground truth). Normalize into **evaluation** records, keeping diagnosis labels separate from prompt evidence.
- These benchmarks are **held out**, not SFT/RL/pre-training corpora. Detect overlaps with other corpora where feasible; record caveats for unverifiable overlaps.
- Example output name: `processed-evaluation.jsonl` (or separate `processed-rcaeval.jsonl` and `processed-itbench.jsonl`).

## Tokenization policy
**Do not commit to or run full tokenization yet.** The model-architecture workstream must first settle the tokenizer and vocabulary (the earlier idea of ~32K BPE vocabulary is a proposal, not a final selection). Our main immediate output is **cleaned JSONL**. Once a tokenizer is fixed, encode text to token IDs and write a documented binary format with defined dtype (`uint16` only if vocabulary/special IDs fit, otherwise `uint32`), endianness, document boundaries/special tokens, and reproducible metadata. The Transformer consumes token IDs, not raw JSONL.

## Engineering requirements
- Write clear Python scripts runnable from VS Code with a modest `requirements.txt` and CLI flags. Prefer streaming / bounded-memory readers; no full 2–4 GB load into RAM.
- Keep raw source blobs immutable. Outputs must be repeatable, idempotent where practical, and have a local manifest/report with counts (read, kept, filtered, duplicate, split sizes), hashes or stable source identifiers, source revisions if obtainable, and errors.
- Do not log private identifiers, storage secrets, or raw potentially sensitive log content unnecessarily. Check and document each dataset's license and redistribution/training restrictions before publishing transformed files.
- Use a small local sample for smoke tests, then a full run only after the user approves writing to Azure. Avoid unnecessary cloud spend.
- Make failures explicit; don't silently skip missing labels, truncated downloads, schema changes, or malformed tar members. Protect against archive path traversal if extracting files.
- Never overwrite existing raw blobs. Ask before deleting or replacing previously generated `processed-` blobs.
- Write tests for deterministic split, duplicate handling, JSONL validity, extraction of code blocks/YAML, label separation, and output prefix rules.

## Deliverable order
1. `inventory.py` + sample-based schema report for each source, tests and usage instructions (read-only).
2. `pretraining_processor.py` to produce clean FineWeb-Edu + Kubernetes JSONL, deterministic splits and manifest.
3. `sft_processor.py`, `evaluation_processor.py` after inspecting actual schemas; document incident-level leakage prevention.
4. Upload reviewed `processed-*.jsonl` files to the appropriate root container.
5. Tokenization and binary publication **after** tokenizer decision.

## How to collaborate
Propose a brief, scoped plan; implement only the current requested step; show exact files changed, commands to run, and what remains unverified. User wants medium-short explanations, not pages of commentary. If blocked by missing Azure access, implement local, testable code and provide the exact minimal setup steps instead of claiming to have inspected cloud data.
