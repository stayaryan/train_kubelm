# KubeLM byte-pair encoding

This step converts each pretraining JSONL document's `text` into integer
token IDs. It does not train a tokenizer or a neural network.

## Completed Azure outputs

On 2026-12-21, all four published pretraining JSONL files were converted
using `o200k_base`. The token blobs are at the root of `pretraining-data`
in the `kubelmstorage01` storage account.

| Azure blob | Contents | Documents | Bytes |
| --- | --- | ---: | ---: |
| `processed-fineweb-train-token-ids.jsonl` | FineWeb-Edu general English, train | 716,730 | 3,404,219,521 |
| `processed-fineweb-validation-token-ids.jsonl` | FineWeb-Edu general English, validation | 7,342 | 34,976,946 |
| `processed-kubernetes-train-token-ids.jsonl` | English Kubernetes docs and code/configuration examples, train | 735 | 1,076,571 |
| `processed-kubernetes-validation-token-ids.jsonl` | English Kubernetes docs and code/configuration examples, validation | 7 | 11,558 |

Each line is one document's `text` encoded as an array of integer IDs.
Record IDs, source labels, split labels, and metadata were not tokenized.
The train and validation files remain separate; these JSONL blobs are
intermediate outputs, not the final binary training format.

All four Azure checkpoints reported `complete: true`, no pending writes,
and matching document counts and output byte sizes (724,814 documents
total). The first three documents from each output decoded exactly to
their original text. That was a 12-document sample check, not a full
decode audit.

## Code layout

| File | What it does |
| --- | --- |
| `read_text_from_pretraining_jsonl.py` | Opens a local file or reuses the bounded Azure reader in `data_engineering\sources.py`. Checks the existing split label and yields each document's original text. |
| `encode_text_with_tiktoken.py` | Takes an explicitly named, already-built `tiktoken` encoding, loads it once per stream, and yields one token-ID list per document. |
| `write_document_token_ids.py` | Writes one JSON array per document to a new local JSONL sample. It refuses to overwrite files and removes its partial output on an exception. A forced process stop can still leave an incomplete file. |
| `convert_pretraining_jsonl_to_token_ids.py` | Connects the reader, encoder, and writer for one input split; caps the total tokens and saves a local run manifest. |
| `convert_azure_pretraining_jsonl_to_token_ids.py` | Reads one published input blob in order and writes one resumable Azure append blob. |
| `append_token_batches_to_azure.py` | Checks pending writes, updates the checkpoint, and appends whole-document batches under a finite Azure lease. |
| `test_encode_and_write_document_token_ids.py` | Checks local round trips, document boundaries, and output safety without Azure or a vocabulary download. |
| `test_resume_azure_token_id_output.py` | Simulates interrupted Azure writes, conflicting data, and resume from the next JSONL record. |

## Why these choices

- Separate reading, encoding, and writing so the same encoder works with a
  local fixture or with Azure input, and a future binary writer can replace
  the sample writer without changing how text is read.
- Encode ordinary text, even if it contains a string that looks like a
  reserved control token. Do not add boundary tokens here: each output line
  already marks one document. A sample line might look like `[12,256,32]`
  (illustrative IDs only).
- Keep only the current document and its IDs in memory, not the whole corpus.
  Each writer call is for one file; do not mix train and validation. JSONL
  is readable for debugging, not a decision about the final training format.

## Run status

The reader, encoder, and writer are Python modules. From `kube_lm`, install
the encoder dependency into the existing Python installation with
`python -m pip install -r .\byte_pair_encoding\requirements.txt`.
The first load of a named encoding may fetch its public vocabulary if it is
not cached. It does not send document text to a service.

The reader takes an explicit total read budget and defaults to a 16 MiB
serialized line limit. An invalid record fails with its source and line
number, without printing its text. Azure reads use the existing scoped
Azure CLI identity; no automatic sign-in or writes are performed.

Run the local checks from `kube_lm`:

```powershell
python -m unittest discover -s .\byte_pair_encoding
```

## Convert a local sample

From `kube_lm`, substitute the path to an existing JSONL input and pick a
new output directory:

```powershell
python -m byte_pair_encoding.convert_pretraining_jsonl_to_token_ids --local .\path\to\train.jsonl --split train --encoding o200k_base --max-tokens 100 --output-dir .\byte_pair_encoding\results\local-100-token-sample
```

The cap is **100 token IDs total**, not 100 records. If the cap falls inside
a document, the final line contains only that document's token prefix. If
the input ends sooner, the sample contains fewer tokens. The run writes
`token-ids-sample.jsonl` and then `manifest.json`, which records the actual
count and whether the final document was truncated. A directory without the
manifest is not a complete sample; use a new directory for the next run.
`--max-read-mib` limits fetched source bytes independently of the token cap.

For an authorized read-only Azure sample, use `--blob` instead of `--local`
and pass `--subscription "Visual Studio Enterprise Subscription"`.
Output stays local in both cases. The command does not upload or produce the
final binary training format. `o200k_base` is an example, not a final choice.

## Convert a published Azure blob and resume after interruption

From `kube_lm`, install the existing Azure requirements as well as the
encoding requirements if they are not already installed:

```powershell
python -m pip install -r .\byte_pair_encoding\requirements.txt -r .\data_engineering\requirements.txt
```

Use an existing Azure CLI identity with read and write access to
`pretraining-data`. Start by authorizing at most one append block:

```powershell
python -m byte_pair_encoding.convert_azure_pretraining_jsonl_to_token_ids --blob processed-fineweb-train.jsonl --output-blob processed-fineweb-train-token-ids.jsonl --encoding o200k_base --subscription "Visual Studio Enterprise Subscription" --max-batches 1 --write-azure
```

The first run creates the output blob if absent. It never replaces an
existing blob. To continue, rerun with the same source, output name, and
encoding. Keep `--max-batches 1` for another bounded run, or remove that flag
when ready to process the rest. Use a different output name for each input
split. `o200k_base` is an example encoding; a resumed run must use the same
named encoding and installed `tiktoken` version.

The checkpoint is stored in the output blob's `tokenization_checkpoint`
metadata, not in a second blob. A renewable 60-second lease blocks competing
writers. The command records the pending batch's next input byte offset,
output length, and checksum **before** appending at the expected offset.
After a crash, it checks the pending batch under a new lease. A matching
batch is counted without writing it again. If no bytes landed, it resumes at
the previous input offset. An unexpected length or checksum stops the run.
Input reads are pinned to the published blob revision; a changed input is
not appended to the old output.

Output is one JSON array per complete document, in input order. It is an
intermediate format; consumers must wait for `complete: true` in the
checkpoint metadata. Batches are at most 4 MiB and contain whole records.
An encoded record exceeding that limit or Azure's 50,000-block limit stops
the run. This command is manual and does not provision or schedule compute.
