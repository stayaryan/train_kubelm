# KubeLM data preparation: inspection, samples and full JSONL conversion

Project-wide naming, folder, and workflow decisions are recorded in
`..\SKILL.md` and linked from the repository's `AGENTS.md`. This README
describes the implementation and its outputs.

## Goal and current status

Prepare two sources for eventual language-model pretraining:

1. FineWeb-Edu Parquet: general-English documents from its `text` column.
2. Kubernetes website ZIP: English documentation, retaining useful code and
   referenced configuration examples while removing website-specific formatting.

**Implemented: source inspection, local review samples, and a separate
full-conversion command with explicit Azure publication opt-in.** The full
command has been checked with local fixtures and mocked Azure behavior and
has converted both full Azure sources. The four JSONL outputs and completion
manifest were published and verified after the user resolved an initial
HTTP 403 permission failure. Publication is not final quality approval;
sample review found additional cleaning needs. Final training settings,
tokenization, cloud compute and model training are not implemented or selected.

**Run `create_pretraining_jsonl_samples.py` to create the sample files.** It
reads a few documents, calls the text-conversion helpers, and writes one JSON
object per line to a local `.jsonl` file. "Pretraining" describes what the text
will eventually be used for; no model runs here.

`inventory.py` is a different command: it shows a raw file's columns, archive
filenames, and example contents without converting it into training records.

```text
create_pretraining_jsonl_samples.py
    sources.py
    read_text_from_fineweb_parquet.py
    read_english_docs_from_kubernetes_zip.py
        convert_kubernetes_markdown_to_text.py
    normalize_deduplicate_and_split_text.py
    results\...
```

The names describe the actions. "Normalize" means standardize line endings;
"deduplicate" means remove repeated documents; "split" means label a document
for future training or validation. A record is simply one document's text
plus its ID, source information, and that label. It is not a neural-network
operation.

### Exactly what changes in Kubernetes text

The ZIP contains instructions for building a website mixed into its documents.
Those are different from the Kubernetes commands/configurations being taught:

| Input in a documentation file | What the converter does |
|---|---|
| Page settings such as `weight: 50` and `content_type: concept` between `---` lines at the start | Removes these settings from training text; keeps the page title as a heading |
| `{{< glossary_tooltip text="Pod" term_id="pod" >}}` | Replaces it with `Pod` |
| `{{% heading "whatsnext" %}}` | Replaces it with the heading `What's next` |
| A tag that includes a glossary definition | Reads that definition from the same ZIP and inserts its words |
| A tag that includes a YAML example | Reads the referenced example and inserts it as a code block |
| `<!-- overview -->` outside a code block | Removes this website-author comment |
| A YAML block beginning `apiVersion: v1` or a shell-command block | Keeps the code, including its line breaks and indentation |

It does not delete YAML merely because YAML is also used for page settings:
the position and surrounding delimiters distinguish page settings from code
examples. Unsupported website instructions are reported rather than guessed.

## Where to see the generated files

The sample commands generate local files under:

```text
C:\train_kubelm\kube_lm\data_engineering\results\
    fineweb\
        processed-fineweb-sample.jsonl
        manifest.json
    kubernetes\
        processed-kubernetes-sample.jsonl
        manifest.json
```

When generated, open the `.jsonl` files in VS Code. Each line is a complete document record;
`text` is the content intended for the model. The other fields identify the
source and explain how the record was prepared. These are sample outputs, not
the whole datasets.

Both reviewed samples contained five records. FineWeb read five source records and kept
five. Kubernetes read six documentation files, filtered one empty/navigation-only
page, and kept five. The Kubernetes sample covers Concepts, Cluster
Architecture, cgroup v2, Cloud Controller Manager, and communication between
nodes and the control plane. Each `manifest.json` records its source, counts,
settings, output hash, and limitations. The user subsequently requested removal
of the local dataset copies; their small reports remain. Generate a new sample
directory to inspect fresh local examples.

## File-change record: sample conversion

The sample-conversion implementation created:

| New file | Purpose in plain English |
|---|---|
| `create_pretraining_jsonl_samples.py` | The command you run: reads a few documents and saves a JSONL file plus a report of what happened |
| `read_text_from_fineweb_parquet.py` | Reads the Parquet `text` column and its original IDs, URLs, and scores |
| `read_english_docs_from_kubernetes_zip.py` | Reads English documentation and the example/glossary files it refers to, without unpacking the ZIP to disk |
| `convert_kubernetes_markdown_to_text.py` | Applies the exact text changes illustrated above; keeps code blocks intact |
| `normalize_deduplicate_and_split_text.py` | Standardizes line endings, removes repeated sample documents, adds document IDs, and labels train/validation |
| `test_jsonl_sample_creation.py` | Checks that JSONL is valid, duplicates are removed, code is not damaged, and existing outputs are not overwritten; it does not train a model |

It updated these existing files:

| Updated file | Change |
|---|---|
| `sources.py` | Allows an explicitly scoped subscription without changing Azure CLI's default |
| `inventory.py` | Accepts and passes through that subscription option |
| `requirements.txt` | Adds PyYAML for reading Markdown page metadata safely |
| `test_inventory.py` | Checks the explicit subscription option |
| `README.md` | Records the goal, module responsibilities, commands, and output locations |

These are the current filenames after the reader/action-name renames; imports
and commands were updated together. The four files under `results\` above are generated data/reports, not Python
source files. That sample-conversion step did not edit `AGENTS.md` or
`PROGRESS.md`; subsequent instruction updates are recorded in `..\SKILL.md`
and `..\AGENTS.md`. No virtual
environment was created; Azure blobs were only read. No Git commit or push was
performed.

Generated datasets, local manifests/reports, SQLite indexes and Python caches
are excluded from Git by this directory's `.gitignore`. They remain on disk;
cloning the code does not download the samples or full datasets. The commands
below show how to generate new samples without replacing existing results.

## Inspect a raw source

Run from `C:\train_kubelm\kube_lm\data_engineering` using Python 3.10+.
Install dependencies into your chosen environment:

```powershell
python -m pip install -r requirements.txt
```

The Azure CLI must already be signed in with blob read permissions.
`Visual Studio Enterprise Subscription` must be selected, or explicitly scoped
using `--subscription "Visual Studio Enterprise Subscription"`.
The script checks that subscription without changing authentication or the CLI
default. It uses
`AzureCliCredential`, never storage keys, SAS tokens, or Office authentication.

Inspect each pretraining blob separately:

```powershell
New-Item -ItemType Directory -Path .\results -Force | Out-Null
python inventory.py --blob fineweb-edu-001.parquet --report .\results\fineweb-inspection.json
python inventory.py --blob website-main.zip --report .\results\website-inspection.json
```

Reports contain source paths and text excerpts: review them locally before
sharing. Reports are not cleaned training datasets. Live inspection confirmed
the Parquet's `text` column and 726,000 rows, and 1,729 English documentation
Markdown files in the website ZIP; these are raw counts, not usable counts.

Local files and other supported archive types:

```powershell
python inventory.py --local 'C:\datasets\website-main.zip'
python inventory.py --local 'C:\datasets\example.tar.gz'
python -m unittest discover -s . -p 'test_*.py'
```

Format detection uses Parquet/ZIP/GZIP signatures; uncompressed TAR also requires
a `.tar` filename. GZIP must contain TAR, not an arbitrary compressed file.
Unsupported or malformed inputs fail explicitly. Nothing is extracted to disk.
Local reports are optional (`--report`); existing files are never overwritten.
Without that flag, JSON is printed to stdout.

## Code layout

| File | Responsibility |
|---|---|
| `inventory.py` | Command-line options, format selection, and JSON report output |
| `sources.py` | Local/Azure source access, existing Azure CLI authentication, bounded range reads, and connection cleanup |
| `parquet_inspector.py` | Parquet schema, metadata counts, and sample rows |
| `archive_inspector.py` | ZIP/TAR/TAR.GZ member listings, safe-path checks, expanded-byte limits, and text previews |
| `test_inventory.py` | Local fixtures and mocked Azure regression checks |
| `create_pretraining_jsonl_samples.py` | Runs sample creation and saves local JSONL and its report |
| `read_text_from_fineweb_parquet.py` | Reads Parquet text plus original IDs, URLs, language and scores |
| `read_english_docs_from_kubernetes_zip.py` | Reads English documentation and files referenced by that documentation |
| `convert_kubernetes_markdown_to_text.py` | Removes page settings and replaces supported website tags with their text |
| `normalize_deduplicate_and_split_text.py` | Standardizes line endings, removes repeated documents, assigns IDs and train/validation labels |
| `test_jsonl_sample_creation.py` | Checks the sample files and their creation logic; no model training |

`inventory.py` opens a source through `sources.py`, passes its byte reader to
the selected inspector, and writes the returned report. Inspectors do not
authenticate or connect to Azure. Existing command-line flags are unchanged.

## What is inspected

- Parquet: schema, exact footer row count and row-group count, plus up to three
  rows from `text` (or the first string column). `--columns` selects other columns.
  Row counts are not counts of usable training records. String previews are capped
  at `--sample-bytes` characters; archive previews use that many bytes.
- ZIP: member/file counts, declared expanded size, extensions, English-docs count,
  first paths, license paths, and selected text prefixes. Files under
  `content/en/docs/` are prioritized, then license files. Only selected prefixes
  are decompressed.
- TAR/TAR.GZ: sequential traversal with the same inventory fields and first
  matching text prefixes in archive order. Reaching later entries requires
  reading/skipping earlier payloads; there is no cheap random-access directory.

Defaults: 64 MiB fetched source bytes, 128 MiB expanded TAR traversal,
100,000 archive members, 16 MiB maximum sampled member size, three previews of
4,096 bytes. Source reads use 256 KiB blocks and an eight-block cache; evicted
ranges fetched again count again. Azure requests are pinned to the initial ETag
so a changing blob fails rather than mixing revisions.

Limits cause an explicit failure, not a success-shaped partial inventory.
Increase `--max-read-mib` or `--max-expanded-mib` deliberately if needed.
Parquet decoders may load an entire column chunk/page even for a few rows:
the fetched-byte limit is not a strict process-memory cap. ZIP directory metadata
is read before its member-count check. This tool is not an untrusted-file sandbox.
Oversized text members are listed as not sampled, and unsafe paths/links are
rejected. There is no full CRC/payload integrity scan, license determination,
representative quality estimate, or automatic Azure inventory across containers.

The inventory command is read-only; it does not upload, convert full datasets,
or tokenize. The separate full-conversion command is documented below.

## Read JSONL text for future tokenization

The separate [byte-pair encoding workstream](../byte_pair_encoding/README.md)
reuses `sources.py` for read-only access to these JSONL outputs.

## Generate a small JSONL sample first

Use the existing Python installation; no virtual environment is required:

```powershell
cd C:\train_kubelm\kube_lm\data_engineering
python -m pip install -r requirements.txt
python create_pretraining_jsonl_samples.py --source fineweb --subscription "Visual Studio Enterprise Subscription" --output-dir .\results\fineweb-next
python create_pretraining_jsonl_samples.py --source kubernetes --subscription "Visual Studio Enterprise Subscription" --output-dir .\results\kubernetes-next
```

Keep sample outputs under `results\`. The commands above use new `*-next`
directories so they do not overwrite the existing reviewed samples; choose a
new run name on subsequent runs. Both output directories must be new.
Each run produces
up to five complete documents, not truncated previews, in
`processed-fineweb-sample.jsonl` or `processed-kubernetes-sample.jsonl`, alongside
`manifest.json`. For local fixtures, replace `--subscription ...` with
`--local C:\datasets\source.parquet` or `--local C:\datasets\website-main.zip`.

The sample CLI refuses more than 100 kept records or 1,000 scanned candidates.
Defaults: five kept records, 100 scanned candidates, 100 minimum characters,
64 MiB source-read budget and 2 MiB maximum document/example size. Parquet
decoding has the same column-chunk memory caveat described above. These are
deterministic prefix samples, not random or representative samples. A directory
without a manifest is an incomplete run and must not be used.

Every JSONL line is one record with `id`, `source`, `text`, `split`, and
`metadata`. FineWeb metadata retains available original IDs, URLs, language and
quality scores; no score threshold or language filter is invented.
Kubernetes metadata retains the archive path, canonical URL (not a pinned
website revision), title, and referenced example/glossary paths. Source location/ETag,
read budget, counts, filter reasons/paths, output SHA-256 and caveats are in the
manifest. Only `text` is intended as the model's training content.

Normalization changes line endings and trims outer whitespace; it does not
reflow code. Empty/short or invalid text is filtered and counted. Exact
normalized-text duplicates are removed within each sample. IDs and provisional
train/validation assignments use SHA-256 of normalized content: the first 16
hex digits modulo 100 equal to zero select validation, otherwise train. This
keeps exact duplicate content in one split across sources, but does not detect
near-duplicates or benchmark overlap. Small samples may have no validation
records. The split fraction and thresholds are sample defaults, not a finalized
training recipe.

Kubernetes cleaning removes YAML front matter, HTML comments outside fenced
code, and heading anchor markup. It renders supported glossary tooltips and
definitions from the same ZIP (with a recursion and cumulative reference-byte
limit), the "What's next" heading, feature-state notices, diagram alt text,
note/warning/details wrappers, and
`code`/`codenew` example references. Referenced text examples are read from
`content/en/examples/` in the same archive and embedded in fenced code blocks;
unreferenced YAML is not appended. Original fenced code/YAML/shell commands
are preserved. Navigation-only pages with no body are filtered; substantive
`_index.md` pages are eligible.

Unsupported shortcodes/HTML, missing referenced examples, malformed front
matter, invalid UTF-8, and oversized documents are explicitly recorded as
filtered with their document path. The cleaner is deliberately not a full Hugo
renderer; review exclusions before any full conversion. Unsafe archive paths,
links, duplicate members, source read-budget exhaustion and schema errors fail
the run instead of generating success-shaped partial results. A sample shorter
than requested is warned about; zero kept records fails.

Review the sample and licensing before authorizing any full run. The sample
command performs no independent license clearance, corpus-wide deduplication,
benchmark-leakage check, model training, or Azure publication.

## Full conversion and final Azure storage

The intended flow is:

```text
Raw Azure blobs
    -> read, clean and deduplicate documents
    -> JSONL in Azure Blob Storage
    -> cloud tokenizer reads JSONL
    -> tokenized data stored in Azure
    -> cloud model training reads tokenized data
```

Only the data-preparation and JSONL-publication parts are implemented here.
Tokenization turns text into numerical token IDs; model training learns from
those IDs. Neither is "neural-network cleaning." No tokenizer, vocabulary,
binary format, training configuration or cloud compute service is selected.
The program can be invoked locally or from suitable cloud compute: **final
dataset storage is Azure when `--publish` is explicitly supplied**, regardless
of where Python runs. The current implementation stages outputs on that
machine's disk before publication; it needs enough local/scratch disk for the
JSONL and deduplication index. It does not require loading the corpus into RAM.

### Commands for a future authorized run

Run from `C:\train_kubelm\kube_lm\data_engineering`. These are instructions,
not evidence of an executed full run. Do not execute them until a full run is
authorized and dataset licensing/requirements have been reviewed.

Prepare all selected documents into a new local staging/review directory,
without uploads:

```powershell
python convert_pretraining_sources_to_jsonl.py --source both --subscription "Visual Studio Enterprise Subscription" --output-dir .\results\full-pretraining-review
```

For an explicitly authorized conversion **and upload**, use a different new
run directory and add `--publish`:

```powershell
python convert_pretraining_sources_to_jsonl.py --source both --subscription "Visual Studio Enterprise Subscription" --output-dir .\results\full-pretraining-publish --publish
```

`--source both` is the default; `fineweb` and `kubernetes` can be selected
individually. A single-source run deduplicates only that source, not against
previous runs or existing Azure datasets. For local fixture testing, substitute
`--fineweb-local C:\datasets\fineweb.parquet` and
`--kubernetes-local C:\datasets\website.zip` for Azure source access.
Without `--publish`, no output Azure client is opened. With it, every target
blob (including the completion manifest) is checked before reading raw data.

The code uses only existing `AzureCliCredential` authentication, scoped to
`Visual Studio Enterprise Subscription`. It never logs in, changes the default
subscription, grants roles, uses storage keys, or falls back to another
credential. Cloud invocation currently requires Python/dependencies, Azure CLI
and an already authenticated permitted identity in that environment; managed
identity support is not implemented. Existing verified read access does not
prove write access. Publication needs permission to create blobs in
`pretraining-data`; no identity or permissions are provisioned by this code.

### Exact output and report locations

For the publication command above, local staging and reports are:

```text
data_engineering\results\full-pretraining-publish\
    processed-fineweb-train.jsonl
    processed-fineweb-validation.jsonl
    processed-kubernetes-train.jsonl
    processed-kubernetes-validation.jsonl
    filtered-documents.jsonl
    deduplication.sqlite3
    manifest.json
    run-status.json
```

Only selected source files are created. An empty split still has an empty
JSONL file. `filtered-documents.jsonl` streams the exact excluded document
paths/IDs and reasons; it is a local review report, not uploaded training data.
`deduplication.sqlite3` is the on-disk processing index, not model input.
The manifest records read/kept/filtered/duplicate and split counts per source,
source location/ETag/last modification/fetched bytes for Azure inputs,
settings, exclusions caveats, output byte sizes and SHA-256 hashes.
The manifest also retains dataset credits, upstream links, license links
and transformation notices: FineWeb-Edu declares ODC-By-1.0; the Kubernetes
website LICENSE declares CC-BY-4.0. This is source attribution, not independent
clearance of every underlying web page or permission for public redistribution.
Local fixture provenance is a local path, not an Azure ETag.

Final blobs are at the **root** of `kubelmstorage01` / `pretraining-data`:

```text
processed-fineweb-train.jsonl
processed-fineweb-validation.jsonl
processed-kubernetes-train.jsonl
processed-kubernetes-validation.jsonl
processed-pretraining-manifest.json
```

Source blobs are never overwritten. These destination names are fixed; a
conflict fails instead of silently replacing data. A future versioning or
replacement policy requires a separate decision.

### Full-corpus handling and limitations

Readers exhaust the selected source rather than stopping at sample limits.
FineWeb uses batches of 32 records. The existing Kubernetes cleaner is reused:
it retains code/YAML and supported referenced examples/glossary definitions,
but filters unsupported Hugo templates/HTML and malformed/oversized documents
with explicit reasons. Full scanning does not mean every raw document is
usable, or that a complete Hugo website renderer has been implemented.

Normalization and record fields match the sample workflow. A disk-backed
SQLite table tracks SHA-256 digests of normalized text across the entire run.
For `both`, FineWeb is processed first, then Kubernetes; the first copy wins,
including its source metadata. Exact duplicate documents are not written
again, including across those two sources. Split assignment is content-based
and deterministic, so exact duplicates cannot appear in both train and
validation. Near-duplicate removal, evaluation overlap checks and deduplication
against separately published runs are not implemented.

The 100-character minimum, 2 MiB document/reference limit, and content-hash
1% validation assignment remain provisional defaults, not a finalized corpus
quality policy or training recipe. `--min-chars`, `--max-document-mib` and
`--max-read-mib` make processing bounds explicit; the default fetched-byte
budget is 8,192 MiB **per source**, including repeated range fetches.
Budget exhaustion is failure, not successful partial conversion.
Parquet may decode whole column chunks/pages despite small batches; there is
no strict process-memory ceiling. The ZIP directory is held in memory and
limited to 100,000 entries. Issue details and output records are streamed;
SQLite's page cache is limited to approximately 8 MiB.

No license clearance, FineWeb score threshold or language classifier is
invented. Review exclusions/counts and licensing before treating outputs as
the final approved training corpus.

### Completion, failure and publication safety

`run-status.json` starts as `in_progress`, changes to `publishing` during
uploads, and becomes `complete` only after the requested work succeeds.
A conversion/publication exception records `failed`, available counts and
recovery guidance, then exits unsuccessfully. A killed process may leave
`in_progress`/`publishing`; that is incomplete, not success.
A local conversion manifest can exist while publication is pending or failed:
**always check run status and publication status**, not just file existence.
Existing local run directories are refused, including incomplete ones.

Publication streams staged files with bounded 4 MiB SDK transfer buffers and
one upload worker. It checks local hashes before transfer, uses Azure transport
content validation and `overwrite=False`, then checks stored sizes and SHA-256
metadata. This is transport/metadata verification, not an independent download
and rehash of the remote corpus. Raw sources are read with their initial ETag
pinned; a changed source fails.

The cloud completion manifest is uploaded **last**, after every selected
JSONL upload succeeds and its size/hash metadata is checked. Cloud consumers
must require that manifest and use its listed blobs/ETags rather than treating
an isolated JSONL blob as a completed dataset. A group of blob uploads is not
transactional: failure can leave some output blobs without a manifest.
The code does not delete them, retry an uncertain run automatically, or
overwrite concurrent writers. Inspect Azure destinations after a failure or
lost acknowledgement before authorizing any recovery. A cloud manifest
upload itself may be unconfirmed even if Azure stored it; inspect rather
than blindly retrying.

### Files changed for full conversion

| File | Change |
|---|---|
| `convert_pretraining_sources_to_jsonl.py` (new) | Full-run command, selected sources, local status/manifests and explicit publication opt-in |
| `deduplicate_and_write_pretraining_jsonl.py` (new) | Streams split records and exclusion details; keeps the full-run duplicate index on disk |
| `publish_pretraining_jsonl_to_azure.py` (new) | Root-only Azure destination checks, immutable uploads, verification and manifest-last publication; reports safe HTTP status/error codes on failure |
| `test_full_pretraining_conversion.py` (new) | Full local fixtures, cross-source duplicates, deterministic outputs, source provenance and mocked upload safety/failures |
| `normalize_deduplicate_and_split_text.py` | Shares normalization/filtering/record construction between sample and full workflows |
| `read_text_from_fineweb_parquet.py` | Supports exhausting batches without a sample scan limit |
| `sources.py` | Shares the existing explicitly scoped Azure CLI credential with the publisher; retains ETag-pinned reads |
| `README.md` | Documents the actual commands, staging/final storage, safety and remaining work |
| `..\SKILL.md` | Records the confirmed end-to-end cloud-storage flow and distinguishes full-run defaults from finalized decisions |
| `..\AGENTS.md` | Notes the implemented full-conversion command and actual full-run/publication status |

The original sample CLI, reviewed sample files and historical `PROGRESS.md`
were preserved by the implementation. Local generated dataset copies were
subsequently removed at the user's request; source code and reports remain.
No dependencies were added for full conversion and no virtual environment created.
Run focused local checks from this directory:

```powershell
python -m unittest discover -s . -p "test_*.py"
```

Remaining workstreams: improve and review corpus quality/coverage, choose a
cloud compute environment and its permitted identity, settle the tokenizer
and tokenized storage format, then implement cloud tokenization and model
training separately. SFT, evaluation conversion and RL are not implemented.

## Actual full run: conversion and Azure publication complete

The user authorized full conversion and Azure publication. Run
`results\full-pretraining-20261213-0225` scanned the full FineWeb shard and
all English documentation candidates. The verified staged files were later
published to the root of `kubelmstorage01` / `pretraining-data`:

| Output file | Records | Bytes |
|---|---:|---:|
| `processed-fineweb-train.jsonl` | 716,730 | 3,853,988,292 |
| `processed-fineweb-validation.jsonl` | 7,342 | 39,604,046 |
| `processed-kubernetes-train.jsonl` | 735 | 1,349,633 |
| `processed-kubernetes-validation.jsonl` | 7 | 13,885 |

FineWeb: 726,000 read, 724,072 kept, 439 filtered for invalid text characters,
1,489 exact duplicates removed. Kubernetes: 1,729 read, 742 kept, 987 filtered,
no duplicates. Kubernetes exclusions were 434 unsupported shortcodes,
409 unsupported HTML, 3 unsupported template expressions, 134 empty/short
documents, 6 missing references and 1 unterminated code fence.
The 846 unsupported-construct exclusions are a substantial cleaner coverage
limitation, not evidence that those documents are unneeded or unusable.

Preflight found all five destination names unused and about 857 GB free on
the staging disk. The first upload failed. After read-only inspection confirmed
no committed destinations or staged blocks for that blob, a staged-only
publication attempt returned HTTP 403 `AuthorizationPermissionMismatch`.
No authentication, role, subscription-default or resource changes were made.
The identity initially had blob read permission but not write permission.
After the user granted write access, the publisher's explicitly scoped
credential was checked for an active blob-write permission. All destination
names were freshly checked absent before reusing the staged files, without
reconverting the raw data. The program did not grant roles or change the
default authentication/subscription.

Successful publication uploaded all four JSONL files with no overwrite, then
`processed-pretraining-manifest.json` last (3,721 bytes).
Verification confirmed remote sizes, SHA-256 metadata and receipt ETags
matched the local manifest; the entire cloud completion manifest was read
back and agreed with the local manifest. ETag-pinned reads of up to 3 MiB
per JSONL parsed real records: 639 FineWeb train records, 531 FineWeb validation
records, and all 735/7 Kubernetes records. Large FineWeb outputs were not fully
re-downloaded and independently rehashed. Both raw sources remained unchanged:
FineWeb ETag `"0x8DF48788C311DDB"`, ZIP ETag `"0x8DF487B3CBB1351"`.
Every staged JSONL record was parsed/recounted and its content ID and split
checked; all local file sizes and SHA-256 hashes matched the conversion
manifest. Counts in the table are independently verified local record counts
bound to the uploaded files, not counts from re-scanning remote FineWeb output.

Reports are beside the staged files in
`data_engineering\results\full-pretraining-20261213-0225`:
`manifest.json` and `run-status.json` now record successful publication;
`filtered-documents.jsonl` lists every exclusion;
`azure-publication-success-verification.json` records the successful read-back
checks; and `publication-verification.json` retains the earlier failed-attempt
inspection as history. These generated reports are local and excluded from Git.
After successful publication, the user requested deletion of only the generated
local datasets. The two sample JSONL files, four full-run JSONL files and
`deduplication.sqlite3` were removed; the small manifests, status/verification
reports and exclusion report remain. Azure datasets were kept. The writer is
still required for future safe, bounded-memory staging before upload; it is
not obsolete code. Existing destination blobs must not be overwritten by
rerunning the conversion/publication command.

A separate read-only review of the first 100 rows per published file (all seven
for Kubernetes validation) found no null rows, blank lines or missing/null/empty
text, and no exact text/ID overlap within those samples. It also found web
boilerplate, damaged text/math, document fragments and technical/content issues
requiring further review. These prefix samples are not a representative corpus
audit or privacy/factual-accuracy clearance. The known Kubernetes coverage gap
remains separate from sample quality. Tokenization and training have not started.
