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

For context length 3, a document `[10, 20, 30, 40, 50]` produces:

```text
inputs:  [10, 20, 30]     targets: [20, 30, 40]
inputs:  [40,  0,  0]     targets: [50, -100, -100]
```

The loader slices targets one token ahead; it never wraps tokens around.
Every within-document adjacent pair appears once. Documents are never joined.
Short documents and tails are right-padded using `pad_token_id`; padded targets
use `ignore_index`. Configure the loss with that same ignore index and **do not
shift labels a second time**. The model must use causal attention: future
tokens, including right padding, must not influence earlier predictions.
Padding is batching machinery, not a new special token or a prediction target.

A one-token document has no next-token pair and emits an explicit warning.
Empty or malformed arrays, booleans, floats, negative IDs and IDs absent from
the vocabulary fail rather than being silently skipped.

These are initial implementation defaults, not finalized corpus/training
policies: sequential source/document order, no shuffle, no added EOS, no
cross-document packing and no dropped tail windows. An epoch rereads sources
from their beginning. Training-checkpoint/data-cursor resume and distributed
or multiworker sharding are not implemented. Workers/distributed training are
rejected rather than silently duplicating the dataset.

`max_line_bytes` bounds a document's serialized JSON size. Memory holds the
current document, a small range cache and current batch, not the whole corpus.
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
does make authenticated storage reads. Live Azure/VM interoperability remains
to be checked after authorization and available compute; synthetic tests do
not establish GPU capacity, training throughput or corpus quality.

Keep generated review files/reports under `training_data_loader\results\`.
Do not commit data, caches or secrets. Maintain this README and `AGENTS.md`
as code and decisions change.

## Profile token counts, document lengths and loader throughput

The profiler streams all four configured blobs to EOF, validates token IDs and
document counts, and writes exact per-source and separate train/validation
totals. It does not save document token arrays or mix held-out validation into
training. The length histogram has explicit upper bounds in
`profiling_config.json`; its final bucket contains lengths above the last bound.

Padding statistics model the current document-bounded loader, not hypothetical
cross-document packing: a document with `N` tokens has `max(N - 1, 0)` valid
next-token pairs. Each window reserves `context_length` slots. Reports record
valid pairs, allocated slots, padded slots, full/tail windows and padding fraction.
Token count includes the original document's first token; valid target count
does not.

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
