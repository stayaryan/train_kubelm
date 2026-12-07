# KubeLM — Data Engineering Progress

**As of:** 2026-11-22  
**Scope:** Chat 01 — LM Data Engineering  
**Source of this status:** User-provided Azure CLI blob inventory, user-reported successful transfers, and user-pasted Cloud Shell results. **This assistant has not directly downloaded or opened the datasets in Azure.** All statuses below distinguish observed evidence from outstanding verification.

## 1. Azure infrastructure — COMPLETE
- Azure subscription: `Visual Studio Enterprise Subscription`
- Resource group: `kubelm-rg`
- Region: `West US 2`
- Storage account: `kubelmstorage01` (`Standard`, `Hot`, `LRS`)
- Four private containers created:
  - `pretraining-data`
  - `sft-data`
  - `rl-data`
  - `evaluation-data`
- Naming convention: **no blob folders**; processed blob filenames begin `processed-`.

## 2. Dataset upload inventory — REPORTED COMPLETE FOR INITIAL SELECTION

| Container | Azure blob(s) | Size from observed listing | Purpose |
|---|---|---:|---|
| `pretraining-data` | `fineweb-edu-001.parquet` | 2,152,819,114 bytes | General-language pre-training; a **single** FineWeb-Edu shard, not full FineWeb-Edu |
| `pretraining-data` | `website-main.zip` | 352,465,394 bytes | Official Kubernetes website repo; extract useful English docs from `content/en/docs/` |
| `sft-data` | `cloudopsbench.tar.gz` | 345,006,737 bytes | Labeled cloud/Kubernetes incident evidence, intended for SFT |
| `sft-data` | `alpaca.json` | 980,443 bytes | KubeFix instructional Q&A examples |
| `evaluation-data` | `rcaeval.tar.gz` | 3,331,187,379 bytes | Root-cause evaluation benchmark |
| `evaluation-data` | `itbench-sre-scenario-<ID>.tar.gz` | ~13–38 MB per listed file | Selected SRE scenario data: ground truth, Kubernetes states/events, logs, alerts |
| `evaluation-data` | `itbench-sre-scenario-<ID>-traces.tar.gz` | ~1–47 MB per listed file | Traces for the original 10 SRE scenarios |
| `rl-data` | *(empty)* | 0 | Deliberately deferred until RL prompts/reward definitions are prepared |

The user's full inventory shows **35 scenario core archives and 10 separate trace archives**, plus `rcaeval.tar.gz`. Scenario IDs are nonconsecutive (e.g., 80, 91, 102, 105); do not assume they run from 1 to 35. No metrics bundle was intentionally transferred as part of the optional-data script.

## 3. Validation completed — PARTIAL

**Cloud-OpsBench archive — basic integrity check passed:**
- Azure download succeeded.
- `tar -tzf` completed without reporting an error.
- Exactly **754** files matched the chosen incident `metadata.json` path pattern.
- `index.jsonl` exists.

**Not yet confirmed:** whether every referenced incident evidence file exists and is readable, whether labels/metadata match the index, and whether dataset licensing and record schemas satisfy our processing needs.

**Other datasets:** their blobs are present by name and size, but Parquet/ZIP/JSON/schema content checks and record counts have **not** been performed in this chat. An uploaded blob is not yet a validated training-ready dataset.

## 4. Current design decisions
1. Work in VS Code, using Codex or Copilot for Python implementation; this ChatGPT thread remains the data-engineering design chat.
2. Retain all raw Azure blobs untouched.
3. Clean and standardize datasets into **JSONL**, keeping source metadata and reproducible splits.
4. Only after architecture chooses a **fixed** tokenizer should we generate token-ID `.bin` files for pre-training; BPE with about 32K vocabulary was discussed but not finalized.
5. Pre-training uses FineWeb-Edu + English Kubernetes docs; Cloud-OpsBench and KubeFix are staged for SFT; RCAEval and ITBench-Lite are held out for evaluation. RL may use eligible training incidents later.
6. Avoid contamination: ground-truth labels must not leak into model inputs; evaluation incidents must not be used in pre-training, SFT or RL.
7. Keep all processed artifacts at Azure container root, prefixed `processed-`.

## 5. Next implementation milestones

### Next: inventory & schema inspection (read-only)
- [ ] Connect using Azure CLI with suitable identity/RBAC; never commit keys.
- [ ] Check source file readability and sample actual schemas: FineWeb Parquet, website ZIP structure, KubeFix JSON, Cloud-OpsBench archive metadata/index/evidence, RCAEval archive, ITBench core/traces.
- [ ] Record actual record counts, missing required fields, source licenses, and content risks; compare expected vs actual incident IDs.
- [ ] Emit a machine-readable inventory/validation report.

### Then: pre-training preprocessing
- [ ] Stream FineWeb-Edu `text` from Parquet with quality filtering, deduplication and stable IDs.
- [ ] Extract Kubernetes English Markdown from `website-main.zip`, preserving useful code/YAML/error examples.
- [ ] Write deterministic train/validation JSONL, retaining provenance and publishing a manifest of counts, filters and splits.
- [ ] Test on small samples before full cloud upload.

### After that: SFT and evaluation
- [ ] Inspect and normalize KubeFix Q&A and Cloud-OpsBench labeled incidents into prompt/evidence/answer records.
- [ ] Normalize RCAEval and ITBench into held-out evaluation records with labels separate from prompts.
- [ ] Add cross-source and incident-level leakage checks before SFT/RL data construction.

### Deferred
- [ ] RL prompt/reward dataset (requires RL design).
- [ ] Tokenizer selection, `.bin` encoding, and final binary publication (requires architecture decision).
- [ ] GPU training (separate chat/workstream).

## 6. Recommended first instruction to a coding agent

> Read `AGENTS.md` and `PROGRESS.md`. Implement **only Step 1: a read-only Azure dataset inventory and schema inspector**. It should discover the four containers, report blob sizes, sample the actual contents of each source, test whether archives and required files are readable, and summarize true schemas/record counts where feasible. Do not modify Azure blobs or download multi-GB data without checking with me. Include CLI usage, tests, `requirements.txt`, and a concise findings report. Do not create processed datasets yet.

## 7. Important caveats
- The Cloud-OpsBench stored archive (345 MB) is smaller than the published repository footprint mentioned in earlier discussions. Compression can explain much of the difference; only a content-level comparison can establish completeness.
- The ZIP is the whole Kubernetes website repository, not only the English documentation subset.
- Only one FineWeb-Edu Parquet shard has been uploaded. We do not yet know the usable token count after cleaning or whether additional shards are needed.
- Some prior scripts used streaming `tar.gz` generation; beyond the one Cloud-OpsBench listing check, verify archive extraction and content before relying on them.
- No full tokenized datasets or `processed-` JSONL outputs have yet been produced.
