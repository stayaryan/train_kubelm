# KubeLM training data loader

Reads the existing document token-ID JSONL files and yields `(inputs, targets)`
as CPU PyTorch `int64` tensors. This code does not build/train a model, re-tokenize
text, convert data to binary, deploy a service, or provision Azure resources.

## Layers and file purposes

| File | Responsibility |
| --- | --- |
| `config.json` | Tunable settings, storage identifiers and split-specific blob names; no credentials |
| `profiling_config.json` | Histogram bounds, benchmark batch count, deadline and progress interval |
| `entities\loader_config.py` | Validates the configuration independently of storage and PyTorch |
| `entities\token_sources.py` | Immutable local/Azure source descriptions and tokenizer identity |
| `entities\token_source_snapshot.py` | Revision and size provenance without credentials or document contents |
| `entities\profiling_config.py`, `entities\document_length_profile.py` | Validated profiling settings and bounded exact counters |
| `repositories\token_document_repository.py` | Storage-independent document-reading protocol |
| `repositories\read_loader_config.py` | Reads configuration and rejects unknown or missing settings |
| `repositories\read_jsonl_token_documents.py` | Reads bounded JSONL records and validates token IDs |
| `repositories\local_token_document_repository.py` | Reads explicitly supplied local token files |
| `repositories\read_profiling_config.py`, `repositories\write_profiling_report.py` | Read profiling settings and atomically save new reports |
| `repositories\azure_token_document_repository.py` | Checks completed Azure checkpoints and reads ETag-pinned byte ranges |
| `services\load_tokenizer_identity.py` | Obtains valid IDs from the existing tiktoken vocabulary, including ID gaps |
| `services\create_next_token_sequences.py` | Creates document-bounded input/target windows and padded tails |
| `services\create_training_batches.py` | Uses the repository protocol to produce PyTorch batches |
| `services\profile_token_documents.py` | Exact token/length/window/padding statistics and per-split totals |
| `services\benchmark_training_batches.py` | Measures a bounded prefix through the real PyTorch loader |
| `handlers\create_token_repositories.py` | Shared source/repository composition without framework initialization |
| `handlers\create_training_data_loader.py` | Composes repositories, tokenizer identity and batching |
| `handlers\preview_training_batches.py` | Command that prints batch shapes and valid-target counts, not document contents |
| `handlers\profile_training_data.py` | Complete corpus profiling followed by bounded train/validation loader benchmarks |
| `tests\` | Synthetic local/PyTorch checks and fake Azure reads; no live storage access |

Entities do not depend on Azure or PyTorch. The batching service depends on
the repository protocol; only the Azure repository performs cloud I/O.
The existing `data_engineering.sources` supplies bounded range reading and
scoped Azure CLI authentication, so run from `kube_lm` or put `kube_lm` on the
Python module path.

## Settings and sequence behavior

Edit `config.json`, load another configuration file, or use
`dataclasses.replace(config, context_length=..., batch_size=...)` in Python.
Values are passed into services/repositories, not repeated in their logic.
Current configuration uses context length **10,240** and batch size **8**.
Both returned tensors have shape `[actual_batch_size, context_length]`.
The final batch may be smaller.

The default `sequence_mode` is **`packed`**. The loader appends the configured
existing `eos_token` after every document and packs those IDs into a virtual
stream. It carries the packing buffer across source files within the same
split. Azure JSONL files are not changed and text is not re-tokenized.

For context length 3 and documents `[10, 20]`, `[30, 40]`, let `E` denote the
encoding's existing EOS token ID:

```text
stream:  [10, 20, E, 30, 40, E]
inputs:  [10, 20, E]      targets: [20, E, 30]
inputs:  [30, 40, 0]     targets: [40, E, -100]
```

The loader slices targets one token ahead; it never wraps tokens around.
Every adjacent pair in the EOS-separated stream appears once. Consecutive
windows retain the one-token overlap needed to preserve the transition at
their edge. Only the **final window of each split** can require right padding;
its padded targets use `ignore_index`. Configure the loss with the same ignore
index and **do not shift labels a second time**. The model must use causal
attention: future tokens, including right padding, must not influence earlier
predictions.

EOS is resolved through the selected encoding, not assigned an arbitrary ID.
It is a delimiter, **not an attention barrier**: standard causal attention may
use earlier documents in a packed window. No segment-isolation mask is produced.
Training and validation always have separate streams, buffers and EOS tails.
Do not pass validation sources into the training loader.

Set `sequence_mode` to **`document`** to reproduce the original per-document
padding policy without adding EOS. The preview command also accepts
`--sequence-mode document` or `--sequence-mode packed`.

A one-token document is usable in packed mode because its target is EOS.
In document mode, it has no pair and emits an explicit warning.
Empty or malformed arrays, booleans, floats, negative IDs and IDs absent from
the vocabulary fail rather than being silently skipped.

Source/document order remains sequential, without shuffle or dropped tail
windows. An epoch rereads sources from their beginning and creates a fresh
packing buffer. Training-checkpoint/data-cursor resume and distributed
or multiworker sharding are not implemented. Workers/distributed training are
rejected rather than silently duplicating the dataset.

`max_line_bytes` bounds a document's serialized JSON size. Memory holds the
current document, a small range cache, at most `context_length + 1` packed IDs,
and the current batch, not the whole corpus.
`max_read_bytes` is a fetched-byte budget **per source per epoch**, not a RAM
allocation. Exceeding either limit fails explicitly.

## Install and check locally

Use the existing Python installation; no virtual environment is required.
From `kube_lm`, install dependencies:

```powershell
python -m pip install -r .\training_data_loader\requirements.txt
python -m unittest discover -s .\training_data_loader\tests
```

Use the appropriate PyTorch CPU/CUDA distribution for the machine. CPU wheels
are sufficient for the tests. Do not copy a Windows Python environment to a
Linux VM; install dependencies in the VM's own Python installation.

Unit tests do not fetch tokenizer vocabularies. Normal use calls
`tiktoken.get_encoding`; the first load may download its public vocabulary
unless already cached. It never uploads document text. Azure checkpoint
validation requires the same encoding name and installed tiktoken version as
the tokenization run; install the recorded version rather than bypassing a
mismatch. The loader does not perform tokenization itself.

For an existing local token JSONL fixture, preview shapes only:

```powershell
python -m training_data_loader.handlers.preview_training_batches --local .\path\to\token-ids-sample.jsonl --split train --context-length 16 --batch-size 2 --batches 1
```

Local arrays have no embedded split metadata. Their explicit split declaration
is the caller's responsibility, not a verified train/validation assignment.
Use separate loader instances for train and validation.

## Azure Blob Storage

The configured four blobs remain separate by source and split. Before reading
an Azure blob, the repository requires:

- An append blob with BPE checkpoint version 1, `complete: true`, and no pending write.
- Matching input name, split, encoding name and installed tiktoken version.
- Complete source progress and matching committed output byte length.
- A document count matching the checkpoint when the source reaches EOF.

Reads are pinned to the inspected output ETag; a changed blob or truncated range
raises an error. Counts are fully verified only when that source is exhausted,
not by a one-batch preview. No output blob is written or modified.
Repository instances retain their first source snapshot and reject a different
revision on subsequent reads, including between profiling and benchmarking.

The default authentication reuses an existing Azure CLI session, explicitly
scoped to the configured subscription. It does not sign in, change defaults,
request keys or assign roles. Running this command performs read-only Azure
access and is intentionally separate from writing/testing the code:

```powershell
python -m training_data_loader.handlers.preview_training_batches --blob processed-fineweb-train-token-ids.jsonl --split train --batch-size 1 --batches 1
```

## Run alongside training on an Azure VM

The VM must already exist and have storage network access and an identity with
blob-read permission. A managed identity avoids storing credentials or relying
on an interactive CLI session. Provisioning identities or roles is not part
of this loader.

```python
from azure.identity import ManagedIdentityCredential

from training_data_loader.entities.token_sources import AzureTokenSource
from training_data_loader.handlers.create_training_data_loader import create_training_data_loader
from training_data_loader.repositories.read_loader_config import read_loader_config

config = read_loader_config()
sources = [AzureTokenSource(name, "train") for name in config.train_blobs]

with ManagedIdentityCredential() as credential:
    train_loader = create_training_data_loader(
        sources, split="train", config=config, credential=credential,
    )
    for inputs, targets in train_loader:
        # The existing training loop moves these CPU tensors to its device.
        # Its causal model predicts inputs; loss compares directly with targets.
        pass
```

The caller owns an explicitly supplied credential and must keep it open during
iteration. Without one, the repository owns and closes its scoped CLI credential.
The loader uses the VM's CPU/system RAM; the model uses GPU memory after the
training loop transfers each batch. GPU compute precision such as BF16 does not
change token tensor dtype (`int64`). Reduce configured microbatch size if
necessary; gradient accumulation belongs to the trainer, not this loader.

## Credentials and safety

Never put passwords, account keys, SAS URLs, bearer tokens or connection strings
in code, JSON, command arguments, screenshots or reports. Storage account URLs,
container names and subscription IDs are deployment identifiers, not credentials.
Do not add secrets to `config.json`. `.env` files are ignored, but this code does
not load or require them. Use managed identity on the VM or existing Azure CLI
authentication locally. No credentials are persisted by this loader.

No Azure read, VM deployment, corpus download or training run is performed by
installing/importing the package. Explicitly iterating an Azure-backed loader
does make authenticated storage reads. The completed CPU profiling run below verified
managed-identity Blob access and CPU batching on an Azure VM. This does not
establish GPU capacity, model-training throughput or corpus content quality.

Keep generated review files/reports under `training_data_loader\results\`.
Do not commit data, caches or secrets. Maintain this README and `AGENTS.md`
as code and decisions change.

## Profile token counts, document lengths and loader throughput

The profiler streams all four configured blobs to EOF, validates token IDs and
document counts, and writes exact per-source and separate train/validation
totals. It does not save document token arrays or mix held-out validation into
training. The length histogram has explicit upper bounds in
`profiling_config.json`; its final bucket contains lengths above the last bound.

Report format version 2 distinguishes raw corpus IDs (`tokens`) from inserted
EOS IDs (`inserted_eos_tokens`) and their sum (`stream_tokens`). In packed mode,
the complete split has `stream_tokens - 1` adjacent next-token targets.
The split layout is calculated after combining its sources, not by summing
standalone source-window counts; otherwise extra source-tail padding would be
incorrectly counted. Per-source layouts explicitly describe that source alone.

Reports retain `document_bounded_baseline` for comparison with the old policy:
each original document of `N` tokens has `max(N - 1, 0)` within-document targets.
Both policies report windows, full/tail windows, valid targets, allocated slots
and padding. Packed targets include EOS prediction and EOS-to-next-document
transitions. Raw source token counts and document-length histograms do not
include inserted EOS.

After the full profile, the command benchmarks at most `benchmark_batches`
through the real PyTorch loader for each split. The benchmark includes initial
Blob connection/range-read latency and CPU tensor construction; it reports first
batch latency and end-to-end throughput. It reads a sequential prefix, not a
representative random sample or the whole epoch, and is not GPU/model throughput.
The benchmark reuses the already profiled source revisions.

From `kube_lm`, use a new output directory for each authorized run:

```powershell
python -m training_data_loader.handlers.profile_training_data --auth azure-cli --output-dir .\training_data_loader\results\corpus-profile-run-01
```

On an Azure VM with an existing managed identity and blob-read permission, use
`--auth managed-identity`. The command does not create that identity or grant
roles. `--config` and `--profiling-config` accept alternative configuration files.

`source-1.json` through `source-4.json` appear only after the respective source
passes EOF/count validation. `report.json` appears only after every requested
source and benchmark succeeds. A recognized failure writes `failure.json`,
exits nonzero and does not present partial counts as a full-corpus result.
Neither filenames nor existing report directories are overwritten.

The configured runtime deadline is checked between documents and batches.
An in-flight SDK read can outlive that check; a cloud run therefore also needs
an external process timeout and VM deallocation/cleanup safeguards. The profiler
does not enforce an Azure monetary cap or stop/delete VMs. Shutting down an OS
alone does not stop VM allocation charges, and deallocated disks/public IPs can
still incur charges until deleted.

### Original document-bounded Azure CPU run: 2026-12-23

Code revision: `7ea92929a2c4b17fb32b20b4a57f1770ecde5de9`.
Reports are local, ignored outputs at
`training_data_loader\results\corpus-profile-20261223-2138\report.json`;
per-source reports and `execution.json` are beside it.

| Source | Split | Documents | Token IDs |
| --- | --- | ---: | ---: |
| FineWeb | train | 716,730 | 713,664,865 |
| Kubernetes | train | 735 | 221,416 |
| FineWeb | validation | 7,342 | 7,332,708 |
| Kubernetes | validation | 7 | 2,385 |

Training contains **713,886,281 token IDs**; validation contains **7,335,093**.
All four configured source revisions were read to EOF with checkpoint document
counts and valid token IDs checked: **724,814 documents / 721,221,374 IDs**.
This is structural validation, not a full text-decode or content-quality audit.

The original 10,240-token, document-bounded padding policy would allocate
7,403,089,920 training positions for 713,168,816 valid next-token targets:
**90.3666% of positions are padding**. Mean training-document length is about
995 tokens. This finding does not silently change the loader's packing,
boundary or EOS policies.

The profiling command took **283.85 seconds**, excluding VM provisioning and
dependency installation, on a four-vCPU `Standard_D4s_v5` in West US 2.
Runtime details are recorded in the report (Linux, Python 3.12.3, CPU PyTorch).
Each CPU loader benchmark read 64 batches / 512 sequences from the sequential
FineWeb prefix, not a representative sample of both source corpora:

| Split | Valid next-token targets/second | Sequences/second | First batch |
| --- | ---: | ---: | ---: |
| train | 388,948 | 425.74 | 0.101 seconds |
| validation | 588,465 | 537.61 | 0.078 seconds |

These are Blob-backed CPU loading measurements, not neural-network throughput.
The temporary VM, disks, networking and shutdown schedule were deleted, and
its container-scoped blob-reader role removed; cleanup was independently
verified at **2026-12-23 21:59:02 UTC**, before the approved deadline. Existing
datasets were unchanged. Final Azure billing can lag cleanup; the execution
report records the public compute price reference, not a final invoice.

### EOS-packed rerun on local CPU: 2026-12-23

Reports are at
`training_data_loader\results\packed-corpus-profile-20261223-224621\report.json`.
`comparison.json` beside it checks the raw counts and all four source snapshots
against the original run. Source revisions, raw token counts, document counts
and document-length histograms are unchanged. No Azure data was rewritten and
no VM was created for this rerun.

| Split | Original windows | Packed windows | Original padding | Packed padding |
| --- | ---: | ---: | ---: | ---: |
| train | 722,958 | 69,786 | 90.3666% | 0.000685% |
| validation | 7,410 | 718 | 90.3428% | 0.134366% |

The training virtual stream contains 714,603,746 IDs including 717,465 added
EOS IDs, yielding 714,603,745 next-token targets and 4,895 padded tail positions.
Validation contains 7,342,442 stream IDs including 7,349 EOS IDs, yielding
7,342,441 targets and 9,879 padded tail positions. Raw corpus counts remain
713,886,281 training IDs and 7,335,093 validation IDs.

The command read all sources to EOF, derived complete split layouts from their
counts, and ran 64 real packed batches per split. All 5,242,880 target positions
in each bounded prefix benchmark were valid, with zero padding in those
prefixes. Entire packed corpora were not materialized or saved.

This run took 508.20 seconds on the local Windows CPU, not the earlier Azure VM.
The loader measured approximately 1,019,977 valid targets/second for the training
prefix and 933,317 for validation. Different machines/network paths and prefix
content make these unsuitable for a direct speedup claim against the earlier
VM run. The reduction in allocated positions is a layout result, not a measured
GPU-training speedup.
