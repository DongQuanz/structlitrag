# Evaluation evidence protocol

StructLitRAG retains evaluation evidence through an internal, UI-neutral boundary. The
protocol is designed to make a future execution reproducible and retrospectively
diagnosable without retaining secrets, raw provider envelopes, prompts, paper text, or
machine-specific paths.

## Identities and schema versions

Evaluation manifests use schema version 1 and the application's canonical JSON and SHA-256
identity conventions. A manifest ID binds the normative evaluation case: code revision,
source mode, selected versioned papers, corpus and chunk identities, index generation and
artifact hashes, dimensions, policies, models, prompt hashes, client policy, execution mode,
safe environment fingerprint, expected artifact roles, pricing-policy identity when used,
and resume-policy version. Timestamps and output locations are not manifest identity inputs.

The identities serve different purposes:

- A corpus identity binds authoritative paper, parser, chunking, and chunk-set facts.
- An index identity binds a corpus to one embedding and index configuration.
- A request identity binds one topic, dimension, corpus, index, and analysis-policy request.
- A logical run key adds software, model, prompt, and client-policy identities to a request.
- A run ID identifies one execution instance of a logical run.
- An evaluation manifest identifies the complete normative evaluation case across its runs
  and retained artifacts.

Supported source modes are `fixed_local` and `topic_selected`. Fixed-local evaluations use a
validated rights-safe local corpus. Topic-selected evaluations bind the exact selected paper
identities and versions; a dynamic search ranking is not benchmark truth.

## Safe environment fingerprint

The manifest may record the Python implementation and version, operating-system family,
machine architecture, selected installed package versions, and application schema or policy
versions. Package metadata is read locally. Values are normalized and sorted.

Usernames, hostnames, IP addresses, environment-variable values, credentials, absolute or
parent-relative paths, shell state, and full package-freeze output are forbidden. The
fingerprint is intended to be portable and reviewable, not a machine identifier.

## Retained dimension evidence

A dimension evidence record uses schema version 3. Version 3 adds a required canonical
`AnalysisRun` reference and SHA-256 digest to the record identity. It binds a manifest, the
manifest's exact selected-paper IDs, request, logical run, execution instance, corpus, index,
topic, and canonical dimension. Its sanitized projection retains:

- retrieval status and retrieval-reference, chunk, paper, and rank identities;
- retrieved and usable paper counts;
- per-paper extraction status, source chunk IDs, retrieval references, bounded warnings, and
  stable fallback reasons;
- synthesis status, generation mode, fallback reason, contract state, deterministic
  validation failures, and observed word and sentence counts;
- citation-validation state, cited-paper identities, missing-citation sentence indexes,
  unknown keys, and malformed-citation count;
- repair eligibility, attempt state, provider completion state, validation outcome, and
  repair validation failures;
- stable provider category, stage, attempt number, latency, retryability, and completion
  state; and
- final outcome, retrospective classification, usage, and portable artifact hashes.

The `AnalysisRun` is authoritative. Record construction derives or exactly verifies request,
logical-run and run identities; code, corpus and index identities; topic and dimension;
policies, models, prompt hashes and client policy; final outcome; retrieval snapshot;
extraction state; synthesis validation, citation and repair state; and sanitized provider
diagnostics. Unsupported or inconsistent projections fail closed. Fields that the accepted
run does not retain exactly are not reconstructed from caller claims; for example, the
evaluation projection currently retains no independent warning list when the authoritative
run cannot establish one.

The final outcome supplied when projecting an `AnalysisRun` must exactly equal that run's
authoritative accepted status. Retrieval and final outcomes are inputs to classification;
execution state can never be inferred as successful solely from apparently valid synthesis
fields. Deterministic precedence is: reject contradictory structure, retrieval failure,
insufficient evidence, extraction degradation, repair failure, citation-contract failure,
synthesis validation failure, authoritative provider failure, successful synthesis after
repair, then normal successful synthesis. A non-success outcome with no retained supporting
cause is rejected instead of being assigned an unrelated cause. Successful provider stages
may use the stable category `none`; failed stages retain only a stable safe category.

The classification contract therefore distinguishes retrieval failure, insufficient
evidence, extraction degradation, synthesis validation failure, citation-contract failure,
repair failure, provider failure, normal successful synthesis, and successful synthesis
after repair. A successful classification requires successful retrieval and final outcome,
at least two usable papers, compliant synthesis, validated citations, and no authoritative
failed provider diagnostic. Provider diagnostics use stable categories rather than exception
text; only the latest attempt for each stage is authoritative.

Every retrieved paper has exactly one extraction record. Extraction paper IDs, retrieval
references, and source chunk IDs must match the same paper-specific retrieval-snapshot
bindings. Unknown, cross-paper, missing, duplicate, or empty usable bindings fail closed. One
central rule counts `success` and `degraded` extraction records as usable, while `unavailable`
and `failed` records are not usable. Model-call completion and evidence availability are distinct:
a successful extraction call that returns the explicit `N/A` sentinel is projected as
`unavailable`, while the successful provider completion remains retained in the authoritative
analysis run and provider diagnostics. The recorded usable-paper count must equal that derived
count.

Citation IDs must be selected by the manifest. A citation marked `validated` must also refer
to a retrieved paper whose extraction is usable. Duplicate, unselected, unretrieved,
unavailable, or failed-paper citations cannot pass as validated.

Raw request or response envelopes, prompt text, credential-shaped fields, full paper text,
source passages, exceptions, tracebacks, stack traces, unsanitized messages, and absolute
paths are rejected.

## Usage, tokens, elapsed time, and cost

Usage status is explicit:

- `not_executed` records null measurements; zero values are not used as pretend observations.
- `observed` requires consistent positive provider work, attempts, token totals, elapsed time,
  currency, and non-placeholder observed cost.
- `conservatively_computed` has the same complete measurements and requires a deterministic
  frozen pricing-policy identity with explicit input and output rates and token units.
- `unavailable` truthfully marks incomplete operational accounting and cannot pass as measured
  evidence.

Tokens are nonnegative integers and totals must equal input plus output. Currency values use
deterministic decimal strings rather than binary floating-point identity. Values must be
finite and internally consistent. Pricing is never looked up from the network or inferred
from a current provider price.

## Artifact inventory and retention

An artifact inventory uses schema version 2 and binds one manifest to an exact closed set of
portable semantic roles, logical references or direct retained filenames, byte sizes, and
SHA-256 hashes. A semantic role may occur more than once, while every reference is globally
unique. Each run keeps the exact `analysis_run` role and each dimension record keeps the exact
`dimension_evidence` role; dimension names are obtained from typed content rather than encoded
in ad hoc role names. Entries are sorted by role and reference, so their inventory identity is
deterministic. Retained files are rehashed during validation. Missing, changed, duplicate,
unexpected, or manifest-disagreeing artifacts fail validation. Index binaries may be
represented by their already-supplied manifest hashes; the evidence layer does not rebuild an
index.

The retention store has no default output location. A caller must supply an explicit private
root. JSON is serialized as deterministic UTF-8 canonical JSON and written through a
same-directory temporary file, flushed, and atomically replaced. Reload validation follows
every typed write. An exact repeated write is idempotent; different content at an existing
identity fails closed. Direct-child filenames, symlink traversal, and path traversal are
strictly checked. Incompatible retained evidence is never deleted or silently overwritten.
Typed dimension-record writes require the manifest and an already retained canonical
`AnalysisRun` artifact. They rehash and parse that run, validate the record's complete
authoritative projection before writing, and repeat validation after reload. Closed benchmark
inventories parse every `analysis_run` and `dimension_evidence` artifact, require exactly one
pair for each selected dimension, forbid missing, extra, duplicate, orphaned or multiply used
runs and records, and reject lookalike roles or noncanonical typed content.

One manifest directory contains an immutable manifest, optional per-dimension records, the
closed inventory, and result or export artifacts declared by that manifest. Runtime evidence
belongs in a private external execution location, not tracked product data.

## Resume compatibility

Resume requires exact agreement on manifest schema and ID, software revision, source mode,
papers and versions, corpus and chunks, index and generation, dimensions, policy versions,
models and revisions, prompt hashes, client policy, environment compatibility, pricing policy
when applicable, and resume-policy version. It then revalidates the closed inventory, every
retained file hash, every typed run and record, each record-to-run digest and identity binding,
and exact selected-dimension coverage. A stable `resume_incompatible:<field>` failure
identifies the first manifest mismatch without exposing private content. Records from
different manifests or runs cannot be mixed.

## Offline dry-run gate

The dry-run gate accepts fully supplied synthetic identities, builds and atomically retains a
manifest, reloads it, writes a manifest-only result, creates and validates a closed inventory,
accepts exact resume, and proves that a deliberate code-identity change rejects resume. The
manifest-only rule is explicit for `dry_run` mode: no run or dimension evidence is claimed or
required. Its provider usage is `not_executed`, and its operation proof explicitly records
that network, provider, model, download, embedding, and index-build work did not run.

The dry run proves only the evidence and compatibility infrastructure. It is not a benchmark,
human evaluation, semantic-score run, provider execution, review-quality result, or claim of
output superiority or reliability.

## Default UI boundary

Evaluation manifests, internal records, IDs, diagnostics, inventories, and benchmark controls
are not imported or displayed by the default Gradio experience. Later internal benchmark
or debugging callers may use the retention boundary directly while the default user interface
continues to show only presentation-safe review outcomes and downloads.

Dimension-evidence schema version 2 and artifact-inventory schema version 1 are incompatible
with these bindings and fail closed; no migration is implied. These are internal,
evaluation-only schema changes. Application run, Sprint 3 export, and public result formats are
unchanged.

## Frozen paired review benchmark v2

Review benchmark v2 is an additive pre-execution contract in `benchmark/cases_v2.json` and
`benchmark/questions_v2.json`. It does not change evaluation-manifest schema version 1,
dimension-evidence schema version 3, artifact-inventory schema version 2, or their retention and
resume rules.

The owner-selected v2 strategy uses the exact ordered local subset `1809.04281v3`,
`2002.00741v1`, `2206.03003v2`, `2209.15001v3`, and `2309.01692v1`. The ten legacy questions for
unversioned `2605.*` papers remain a separate v1 artifact and cannot be used with this corpus.

Every v2 logical case expands into the source pair `fixed_local`, then `arxiv_replay`. Both
members must have identical paper-set identity, paper order, expected source IDs, topic,
questions, and dimensions. The replay member is a frozen offline metadata authority. A current
or future live arXiv result, rank, or search order cannot replace or reorder that authority.
Live discovery smoke is excluded from frozen quality cases and has zero T01 network budget.

The suite freezes six logical cases: one review over all five canonical dimensions and five
one-dimension reviews. This yields twelve paired source runs and twenty scheduled dimension
runs. With five extraction calls, one synthesis call, and at most one repair call per dimension,
the machine-checkable ceiling is 140 logical provider calls and, with zero transport retries,
140 transport attempts. The frozen monetary budget is USD 0 and paid execution is not
authorized by T01.

Question benchmark v2 contains two audited items per canonical dimension. Exactly one pre-output
support item per dimension is selected by the declared lexicographic rule. Any later change to a
question, reference, relevance label, support subset, case, authority, paper order, protocol, or
budget requires a new protocol version and suite identity; retained output cannot be relabeled
under a changed subset.

The corpus follows Mode C local-only handling. Exact source metadata and hashes may be tracked,
but PDF, extracted text, chunks, and index redistribution remains prohibited while per-paper
licenses are unknown. The frozen authority records the historical freeze-time state as not execution-ready. A later
Evaluation Task 1 prepared the private exact-five corpus/index and emitted the portable readiness
receipt `artifacts/evaluation/benchmark-v2-corpus-readiness.json`. Validation requires the exact
five versioned PDF hashes, exact ordered paper set, accepted per-paper chunk counts, aligned
chunk/index metadata, a 179-vector 384-dimensional `IndexFlatIP`, reloadable corpus/index
manifests, and unchanged Mode C local-only rights. Private PDFs, chunks, and index artifacts stay
under ignored `data/evaluation/benchmark-v2/` and are never retained in Git. The receipt is a
pre-execution gate only; it does not authorize benchmark or paid provider execution.

`BenchmarkSuiteV2` validates the cases and question artifact together. It uses the accepted
canonical JSON and SHA-256 rules and fails closed on schema, hash, source authority, paper-set,
order, dimension, subset, budget, path, secret, and raw-content disagreement. V2 case metadata is
internal evaluation input and is not imported or displayed by the default Gradio interface.
