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
  Current inputs were encoded with `o200k_base`. Binary conversion is not needed.
- Use PyTorch. The agreed context length is 10,240 tokens. The initial loader
  batch size is 8; a trainer may request smaller microbatches and accumulate
  gradients to achieve effective batch size 8.
- Create shifted input/target pairs in the loader. Never shift again in the
  model or loss code. Return CPU `torch.int64` tensors.
- Initial implementation defaults: sequential document-bounded windows,
  right padding with token ID 0, target padding with loss ignore index -100,
  no added EOS, no cross-document packing, no shuffle, no dropped final batch.
  These are explicit implementation defaults, not finalized training policy.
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
- A profiling deadline in Python is not a cloud spending control. Any authorized
  VM run also needs an external timeout, automatic deallocation and deletion
  of its temporary chargeable resources; preserve existing datasets/resources.
- Writing code is not authorization to deploy, download the real corpus,
  upload data, rent compute, train a model, or change Git state.
