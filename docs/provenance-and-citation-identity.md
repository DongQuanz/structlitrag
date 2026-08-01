# Provenance and citation identity

StructLitRAG stores a retrieval snapshot before extraction. Each snapshot record identifies
the retrieved chunk and canonical paper, records its score, points to the chunk text by a
stable text reference, and retains a character offset only when the retriever supplied one.
The full chunk text is not duplicated in the snapshot.

Each new per-paper extraction records `source_chunk_ids` and matching `retrieval_refs` for
the exact retrieved chunks whose text entered that paper's bounded extraction prompt. A
consumer can therefore resolve an evidence or future matrix record back to the retrieved
paper and chunk set. Older results remain readable, but are exposed with
`provenance_status=unavailable` and empty link lists; missing provenance is never inferred.

This lineage establishes evidence-set derivation, not sentence-level or claim-level proof.
An extraction summarizes a bounded set of retrieved chunks, and a synthesis cites the
paper-level extraction. The links do not assert that every generated clause is entailed by
every listed chunk. Page numbers, DOI resolution, and claim-entailment graphs are outside
this contract.

Citation grounding keys are generated from a registry sorted by canonical `paper_id`.
Same-author/same-year collisions receive deterministic alphabetic suffixes. Canonical paper
ID, grounding key, and one-based render number remain separate so later numeric rendering
cannot change the internal grounding identity.
