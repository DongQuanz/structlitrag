# Provenance and citation identity

StructLitRAG stores a retrieval snapshot before per-paper extraction. Each snapshot record identifies the canonical paper and retrieved chunk, records its ranking value, points to source text through a stable reference, and retains a character offset only when one is available. Full chunk text is not duplicated in the snapshot.

Each extraction records the source chunk identifiers and retrieval references associated with its bounded evidence input. A consumer can therefore resolve a matrix or synthesis record back to the paper and chunk set used to construct it. Older records without this lineage remain readable but are marked as unavailable rather than reconstructed by inference.

This lineage establishes evidence-set derivation, not sentence-level proof. It does not assert that every generated clause is entailed by every linked chunk. Page numbers, DOI resolution, and claim-entailment graphs are outside the current contract.

Citation keys are generated from a registry sorted by canonical paper identifier. Same-author and same-year collisions receive deterministic alphabetic suffixes. Canonical paper identity, citation key, and display order remain separate so later rendering cannot change the internal grounding identity.
