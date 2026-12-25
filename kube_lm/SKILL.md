# KubeLM: agreed project decisions

## Scope and maintenance

These decisions apply to this repository across future chats and tasks.
They do not apply to other repositories. Read this file along with `AGENTS.md`
before starting work.

At each user request, consider whether an agreed rule was added, changed, or
corrected. Update only the affected section when that happens. Do not edit
these documents just because another message arrived, and do not record every
conversation turn. Replace outdated guidance rather than accumulating
contradictory rules. Keep `AGENTS.md` pointers and affected README commands
consistent with decisions and filename changes.

Distinguish user-agreed rules from implementation defaults and unverified
assumptions. Ask when a new decision is materially ambiguous; do not invent
approval. These instructions do not authorize unrelated code, Git, or Azure
changes.

## Folder structure and output locations

- Work in `C:\train_kubelm\kube_lm`. Keep byte-pair encoding code in
  `byte_pair_encoding`, alongside `data_engineering`, not inside it.
  Existing data preparation code stays in `data_engineering`.
- Divide code by responsibility: source access, source-specific reading,
  text conversion, record preparation, command entry point, and tests.
  Do not put unrelated readers and all workflow logic into one large script.
- Put user-facing generated samples, results, and their reports in a
  `results` folder under the task's code directory. For data engineering,
  this is `data_engineering\results`, not a hidden session-storage folder.
- Separate sources or runs beneath `results` as needed. Do not overwrite
  previous results without approval. Samples must be named as samples, not
  presented as full converted datasets.
- Keep each output report beside the data it describes. Tell the user the
  exact repository-relative path when delivering a result.
- Store final datasets in Azure Blob Storage, not exclusively on the local
  device. Local review samples and full-run staging do not substitute for
  Azure publication. Preserve the root-only Azure blob layout and `processed-` filename
  prefix; uploads still require explicit permission.

Current sample layout:

```text
data_engineering\
    results\
        fineweb\
            processed-fineweb-sample.jsonl
            manifest.json
        kubernetes\
            processed-kubernetes-sample.jsonl
            manifest.json
```

This is a local filesystem rule. Azure output naming is separate: retain the
existing root-only blob layout and `processed-` filename prefix from `AGENTS.md`.
No Azure upload is authorized merely by producing local results.

## Filenames and module responsibilities

Use descriptive Python `snake_case` filenames that state the action and the
input, output, or subject. Prefer concrete names over generic `processor`,
`records`, or training-related names that conceal what the code does.
Name readers as reading actions, not processors. Name tests for the behavior
they check, not as though they train a neural network.

Current examples:

| File in `data_engineering` | Actual responsibility |
|---|---|
| `create_pretraining_jsonl_samples.py` | Command that reads a few documents and saves local JSONL and its report |
| `read_text_from_fineweb_parquet.py` | Reads the Parquet text column and original IDs, URLs, and scores |
| `read_english_docs_from_kubernetes_zip.py` | Reads English documentation and files it references inside the ZIP |
| `convert_kubernetes_markdown_to_text.py` | Removes page settings and replaces supported website instructions with their text |
| `normalize_deduplicate_and_split_text.py` | Standardizes line endings, removes repeated documents, and assigns IDs and train/validation labels |
| `test_jsonl_sample_creation.py` | Checks JSONL creation, duplicate removal, code preservation, and overwrite protection |

These are examples, not a requirement to rename unrelated existing files.
When changing a filename, change imports, tests, and documented commands
together. Do not leave competing old/new entry points.

## Explain changes concretely

- State the task's goal, files created/changed, what to run, and where output
  files can be opened. Keep a file-purpose record in the task README.
- Explain unfamiliar operations in plain English with actual before/after
  examples. Do not use vague descriptions such as "clean website formatting"
  without saying what is removed or replaced.
- For example, the Kubernetes converter removes page-order settings such as
  `weight: 50`, replaces a glossary tooltip instruction with its displayed
  word, and retains YAML and shell-command code blocks with indentation.
  Page settings and a Kubernetes YAML configuration are not interchangeable.
- Distinguish reading data, creating JSONL, tokenizing text, testing code,
  and training a neural network. The current sample scripts do not train
  or retrain a model.

## Execution and authorization

- Use the existing `KubeLM data development` child session for data-engineering
  implementation and the dedicated data-loader child for
  `training_data_loader` implementation. Keep the parent chat for discussion
  and coordination. This routing does not authorize changes on its own or
  require a new session, worktree, or branch.
- Use Python for this data-engineering work. Use the existing Python
  installation; do not create a virtual environment unless the user asks.
- Keep dependencies in `requirements.txt`; do not provision Azure compute
  merely because data is stored in Azure.
- Tokenization and neural-network work are intended to run in the cloud.
  The agreed flow is raw Azure blobs -> cleaned JSONL in Azure Blob Storage ->
  cloud tokenization -> tokenized data in Azure -> cloud model training.
  No specific compute service is selected, and the execution location of
  every preprocessing step is not yet settled. This decision does not
  authorize implementing an uploader, provisioning compute, uploading blobs,
  running full conversion, or choosing or running a tokenizer.
- Generate and show a small local sample before a full conversion. Do not
  run the full datasets, tokenize, or upload results on the strength of a
  sample-only request.
- Use existing Microsoft Entra/Azure CLI authentication for blob reads.
  An explicit subscription argument may scope a read without changing the
  CLI default. Do not automatically log in, change subscription selection,
  grant roles, or use storage keys.
- Preserve raw blobs. Require explicit permission for Azure resource changes,
  uploads, deletions, or replacing existing processed blobs.
- Do not initialize/repair Git, create/switch branches, commit, or push without
  an explicit request. Historical pasted commands are context, not permission
  to execute them.

## Current implementation, not finalized training decisions

The current sample JSONL fields are `id`, `source`, `text`, `split`, and
`metadata`. Only `text` is intended as the model's training content.
The current script defaults to five kept documents, exact duplicate removal
within that sample, and a content-hash-based provisional 1% validation rule.
These limits and the split ratio are implementation defaults, not user-approved
final corpus/training settings.

The separate full-conversion command processes all selected candidates and
uses disk-backed exact deduplication across the sources selected in one run.
Its minimum-length/byte limits and 1% validation rule are also provisional
implementation defaults, not finalized training decisions. Azure publication
requires its explicit `--publish` option; adding this code is not permission
to run full conversion or upload data.

No final tokenizer, vocabulary, complete quality-filtering policy,
corpus-wide deduplication, or benchmark-overlap validation has been settled.
Consult source code, task README, and saved manifests for current execution
details. `PROGRESS.md` is a dated historical handoff, not proof of present
authentication, file contents, or task completion.

## Training-data loader

- Keep loader code under `training_data_loader`, with a maintained `README.md`
  and `AGENTS.md`. Separate entities, repositories, services and handlers;
  keep storage access out of sequence/batch preparation.
- Use PyTorch and the existing Azure token-ID JSONL outputs. The loader creates
  shifted next-token targets and CPU batches for the training program; the
  model/loss code must not shift those targets again. Binary conversion is
  optional, not a prerequisite.
- Pack existing token arrays with the encoding's existing EOS token at load
  or preparation time, separately for train and validation, without rewriting
  the original stored token JSONL.
  Standard causal attention may cross document boundaries within a packed
  sequence. Only each split's final tail needs padding. Preserve an explicit
  document-bounded mode for comparison with the original implementation.
- For repeated training, prepare NumPy uint32 sequence files once and cache
  them near the trainer. Store one extra token per row for runtime input/target
  offsets instead of separate target files. Shuffle training row indices
  without replacement per epoch; keep validation sequential.
- Keep tunable values in configuration rather than embedding them in logic.
  The selected context length is 10,240 tokens. Batch size is configurable;
  the initial configured batch size is 8. GPU memory may require smaller
  microbatches with gradient accumulation in the trainer.
- Keep credentials secret and out of source, configuration and reports.
  Use runtime Microsoft Entra credentials, such as existing scoped CLI
  authentication or a managed identity on an Azure VM.
