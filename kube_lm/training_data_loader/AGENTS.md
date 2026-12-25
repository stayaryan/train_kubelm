# KubeLM training data loader

- Read `..\AGENTS.md` and `..\SKILL.md`. This dedicated workstream lives in
  `training_data_loader`, separately from data preparation and tokenization.
- Always maintain this file and `README.md`. Update the README when behavior,
  files, commands or limitations change; update these instructions when
  durable decisions change. Do not record every conversation turn.
- Keep entities independent of infrastructure. Repositories handle local and
  Azure reads; services prepare sequences and PyTorch batches; handlers compose
  dependencies and expose commands. Depend on the repository protocol rather
  than Azure SDK classes in the batching service.
- Keep tunable values in `config.json` and the validated configuration entity;
  pass configuration into repositories and services instead of embedding
  context length, batch size, padding values or storage settings in logic.
- Never put passwords, keys, SAS URLs, access tokens or connection strings in
  source, configuration, examples or reports. Use runtime Entra credentials.
- Use the existing token-ID JSONL arrays, not raw text or a new tokenizer.
  Current inputs were encoded with `o200k_base`. The prepared-data training path
  now stores reusable NumPy arrays; retain JSONL streaming for preparation and
  debugging, without re-tokenizing or changing the existing Azure sources.
- Use PyTorch. The agreed context length is 10,240 tokens. The initial loader
  batch size is 8; a trainer may request smaller microbatches and accumulate
  gradients to achieve effective batch size 8.
- Create shifted input/target pairs in the loader. Never shift again in the
  model or loss code. Return CPU `torch.int64` tensors.
- Default to EOS-separated packing within each split, including across source
  files. Resolve the configured EOS from the existing encoding; do not rewrite
  Azure arrays or re-tokenize text. Keep a context-sized buffer, not a giant
  corpus array. Preserve every adjacent pair with a one-token window overlap.
- Packed mode uses ordinary causal attention across document boundaries;
  EOS is not an attention-isolation mask. Never share a packing buffer between
  train and validation. Only the final tail of each split is padded/masked.
- Keep `document` mode for the original document-bounded baseline. Padding IDs,
  loss ignore index and EOS name remain configuration values. Preserve
  sequential source/document order during packing and preserve the final batch.
- Prepared files use NumPy v2 C-order little-endian uint32 rows of
  `context_length + 1` IDs. Inputs/targets are offset int64 views at runtime;
  never store duplicate target files or cast vocabulary IDs to uint16.
- Train on cached prepared files using seeded row-index shuffling without
  replacement per epoch. Validation remains sequential. Keep shuffle settings
  in `prepared_data_config.json`, not in model or sampler logic.
- The final stored row's mask must follow its index after shuffling. Clone
  overlapping input/target views before changing padding/mask values.
- A complete prepared manifest records source revisions, tokenizer/EOS,
  endianness, dimensions, final-tail length, sizes and checksums. Samples must
  be named as samples and cannot be published as complete datasets.
- Publish new root-level processed- artifacts without overwriting existing
  destinations. Upload data first and the completion manifest last. Cache
  downloads must verify the manifest, pinned ETags and actual file hashes.
- Keep train and validation separate. Azure reads must verify the completed BPE
  checkpoint, no pending append, source/split/tokenizer identity and output
  size, and pin byte-range reads to the inspected ETag.
- Keep memory and read budgets bounded. Use existing scoped Azure CLI
  authentication, or an explicitly supplied credential on an Azure VM.
  Never log credentials or document contents, log in automatically, grant
  permissions, or change subscriptions.
- Tests use local synthetic data and fake Azure clients, not live blobs or
  vocabulary downloads. Put generated review outputs under `results\`.
- Keep profiling distinct from training. Count complete sources to EOF, retain
  source revision provenance, and report training and validation separately.
  Label bounded loader-prefix benchmarks as such, not as full-epoch or GPU
  throughput. Never publish partial counts as a successful complete profile.
- Profiling must distinguish raw token IDs from added EOS and recompute packed
  windows at whole-split scope. Retain the document-bounded baseline and label
  standalone per-source padding so consumers do not sum it as split padding.
- A profiling deadline in Python is not a cloud spending control. Any authorized
  VM run also needs an external timeout, automatic deallocation and deletion
  of its temporary chargeable resources; preserve existing datasets/resources.
- Writing code is not authorization to deploy, download the real corpus,
  upload data, rent compute, train a model, or change Git state.
