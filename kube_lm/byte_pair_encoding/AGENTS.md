# KubeLM byte-pair encoding

- Follow `..\AGENTS.md` and `..\SKILL.md`. Keep this workstream in
  `kube_lm\byte_pair_encoding`, separate from JSONL preparation.
- Maintain this file when durable constraints change. Update `README.md`
  when code, commands, decisions, or their rationale change. Record what
  works now separately from what is proposed; do not log every turn.
- Keep source reads, text encoding, output writing, and command orchestration
  separate. Stream one document at a time. Feed only the original `text`
  string into the encoder, and keep existing train/validation files separate.
- Local review outputs belong in `results\`. Preserve document boundaries.
  Do not commit samples or cache files, overwrite existing data, run the
  full corpus, or publish to Azure without explicit authorization.
- The Azure converter's JSONL arrays are an intermediate output, not a final
  binary training format. Only consume an Azure token blob whose checkpoint
  says `complete: true`. Never clear a checkpoint or overwrite the blob to
  retry a run. Reuse the original source revision and tokenizer.
- No production tokenizer, binary layout, or cloud compute service is finalized.
