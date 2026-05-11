# Baseline Comparison

## Topic
Vision Transformer for Image Classification

---

# Elicit

## Prompt Design

### Main Prompt

```text
Analyze recent papers (2020–2026) on efficient Vision Transformers for image classification.

Focus on methods that improve efficiency through:
- sparse attention
- token pruning or token reduction
- hierarchical architectures
- distillation
- linear attention
- lightweight transformer design
- efficient training strategies

For each paper, extract and summarize the following fields in a structured table:

1. Paper title
2. Year
3. Main method
4. Efficiency technique used
5. Dataset(s)
6. Accuracy / Top-1 performance
7. FLOPs or computational reduction
8. Main contribution
9. Key limitation

Return at least 10 representative papers.
```

---

### Follow-Up Prompts

```text
Compare the extracted papers and identify common trends in efficient Vision Transformer research.
```

```text
Group the papers into categories based on their efficiency strategy.
```

---

# What Elicit Does Well

## 1. Fast Paper Discovery and Filtering

Elicit quickly retrieved a highly relevant set of papers related to efficient Vision Transformers, particularly works focused on:

- token pruning
- token fusion
- sparse token selection
- lightweight inference

The system was effective at identifying recent papers (2021–2025) and prioritizing influential publications from major venues such as:

- CVPR
- ICCV
- arXiv

This significantly accelerates the early exploration phase of a literature review.

---

## 2. Strong Extraction of High-Level Contributions

For many papers, Elicit successfully extracted:

- the main idea
- efficiency strategy
- FLOPs reduction
- reported accuracy improvements
- datasets used

### Example Insights Extracted

- **Multi-Criteria Token Fusion** reduced FLOPs by **44%** while slightly improving accuracy.
- **TinyDrop** achieved up to **80% FLOPs reduction** with minimal performance degradation.
- Token merging approaches preserved semantic information better than hard pruning strategies.

These outputs are particularly useful for:

- rapid literature review
- survey initialization
- identifying promising research directions
- generating thematic overviews

---

## 3. Good Trend Synthesis

The follow-up prompts produced meaningful higher-level summaries.

Elicit successfully identified several major research trends:

- dominance of token pruning and reduction methods
- transition from simple pruning toward multi-criteria token fusion
- emergence of training-free efficiency approaches
- common optimization target of **30–60% FLOPs reduction** with minimal accuracy loss

### Category Grouping Quality

The category clustering was also reasonably structured:

- Dynamic token pruning
- Token fusion / merging
- Semantic token representation
- Sparse regularization + pruning
- Guided token reduction
- Survey and framework papers

This helps transform a raw paper list into organized thematic insights.

---

# Limitations

## 1. Incomplete Structured Extraction

Although the prompt explicitly requested **9 structured fields**, many extracted papers contained missing information such as:

- missing FLOPs values
- missing datasets
- missing limitations
- incomplete performance metrics

Some papers were returned only as short summaries rather than complete structured entries.

### Example

> “Efficiency 360” only provided a general description without detailed evaluation metrics.

As a result, manual verification and paper reading are still necessary.

---

## 2. Bias Toward Token Pruning Papers

Despite requesting multiple efficiency categories:

- sparse attention
- hierarchical transformers
- linear attention
- distillation
- lightweight design

the returned papers were heavily concentrated on:

- token pruning
- token merging
- token sparsification

Coverage of the following areas was comparatively weak:

- linear attention
- distillation
- efficient training strategies
- hierarchical architectures

This suggests that Elicit tends to favor dominant clusters within the retrieved literature corpus rather than balancing categories requested in the prompt.

---

## 3. Weak Critical Analysis

Elicit summarizes papers effectively but provides limited deep critique.

The **“Key limitation”** field was often:

- missing
- vague
- overly generic

The tool rarely discussed:

- scalability issues
- hardware assumptions
- robustness trade-offs
- deployment limitations
- fairness of comparisons

Therefore, the outputs are useful for overview generation but less suitable for rigorous academic analysis.

---

# Example Output Characteristics

## Strengths of Output Format

- concise summaries
- readable structure
- easy-to-scan paper lists
- useful trend synthesis
- effective for rapid exploration

## Weaknesses of Output Format

- inconsistent table completeness
- uneven detail across papers
- missing quantitative metrics
- limited methodological depth
- weak citation formatting

---

# Overall Assessment

![Link to notebook](https://elicit.com/find-papers/f7b263c1-ba8b-4509-90d9-dfe96bc214fa)

Elicit performs well as an AI-assisted literature exploration tool for:

- discovering papers
- summarizing contributions
- identifying research trends
- rapidly building a preliminary survey

However, it still struggles with:

- fully structured extraction
- balanced coverage across subtopics
- deep methodological critique
- complete quantitative reporting

Therefore, Elicit is highly useful for accelerating the early stages of literature review, but researchers still need manual reading and validation for high-quality academic synthesis.

---

# Key Insight

This evaluation reveals an important gap in current AI literature-review systems:

Current tools are strong at:

- retrieval
- summarization
- trend identification

but weaker at:

- structured reasoning across papers
- consistent extraction pipelines
- critical comparison
- long-term knowledge organization

# 2. Consensus

## Prompt Design

### Main Prompt

```text
What methods improve Vision Transformer efficiency for image classification?
```

---

### Follow-Up Prompts

```text
What are the most common approaches used in efficient Vision Transformers?
```

```text
What are the trade-offs between token pruning, sparse attention, and hierarchical Vision Transformers?
```

```text
What limitations do current efficient Vision Transformer methods still face?
```

```text
Which efficient Vision Transformer methods maintain high ImageNet accuracy while reducing FLOPs?
```

---

# What Consensus Does Well

## 1. Strong Synthesis Across Many Papers

Consensus performs very well at aggregating findings across a large collection of papers and presenting:

- common techniques
- repeated conclusions
- shared efficiency trends

Instead of focusing on one paper at a time, the tool produces:

- thematic summaries
- comparative analysis
- consolidated findings

### Example Efficiency Categories Identified

Consensus successfully identified major efficient Vision Transformer strategies such as:

- token pruning
- sparse attention
- lightweight architectures
- quantization
- knowledge distillation
- CNN–Transformer hybrids

This makes Consensus particularly useful for:

- survey writing
- literature overview sections
- identifying dominant research directions

---

## 2. Excellent High-Level Organization

The output structure is significantly cleaner and more organized than many literature-review tools.

Consensus automatically grouped information into categories such as:

- architectural approaches
- token sparsification
- compression methods
- hardware-aware strategies
- trade-offs
- limitations

The system also generated:

- comparison tables
- categorized efficiency techniques
- summarized conclusions

This is highly useful when building:

- related work sections
- taxonomy sections
- comparison discussions

---

## 3. Strong Comparative Reasoning

Consensus handled comparative prompts particularly well.

### Example Prompt

```text
What are the trade-offs between token pruning, sparse attention, and hierarchical Vision Transformers?
```

The response clearly analyzed:

- advantages
- disadvantages
- implementation complexity
- adaptability
- hardware implications

The tool also compared:

- flexibility
- speedup potential
- information preservation
- deployment difficulty

This level of comparative reasoning is highly valuable for:

- discussion sections
- critical analysis
- identifying research gaps

---

## 4. Good Integration of Citations and References

Consensus provided:

- references
- publication venues
- citation counts
- linked papers

This improves:

- traceability
- credibility
- navigation between papers

### Example Papers Frequently Referenced

- EfficientViT
- DynamicViT
- CvT
- CrossViT
- T2T-ViT
- DiffRate
- MiniViT
- BinaryViT
- SPViT
- Sparsifiner
- LookupViT

This makes the tool effective for rapidly expanding a reading list.

---

# Limitations

## 1. Limited Deep Technical Detail

Although Consensus synthesizes literature effectively, the explanations are often:

- broad
- survey-like
- high-level

The tool usually does not explain:

- implementation details
- optimization procedures
- mathematical formulations
- training dynamics
- architecture internals

### Example

Token pruning methods were summarized conceptually, but exact pruning strategies or equations were rarely discussed.

As a result, users still need to read the original papers for deep technical understanding.

---

## 2. Some Outputs Are Overly Generalized

Consensus tends to compress findings into broad statements such as:

- “30–70% compute reduction”
- “minimal accuracy drop”
- “competitive performance”

However, important contextual details are often omitted, including:

- exact benchmarks
- evaluation settings
- backbone differences
- hardware assumptions

This can reduce the rigor of quantitative comparisons.

---

## 3. Weak Consistency in Numerical Reporting

Different papers use:

- different backbones
- different ImageNet variants
- different FLOP counting methods
- different inference hardware

Consensus aggregates these findings together without fully normalizing comparisons.

As a result:

- direct comparisons become difficult
- reported efficiency gains may appear misleading

Manual validation is still necessary for rigorous benchmarking.

---

## 4. Retrieval Can Become Too Broad

Consensus sometimes expands beyond the original topic and retrieves:

- survey papers
- remote sensing transformer variants
- video transformers
- edge deployment studies
- general transformer compression papers

While useful for exploration, this broad retrieval can reduce focus when users specifically want:

- only image-classification Vision Transformers
- only efficient attention methods

The system prioritizes breadth over precision.

---

# Example Output Characteristics

## Strengths

- highly organized summaries
- strong thematic grouping
- comparative reasoning
- broad literature coverage
- excellent survey-style writing
- useful references and citations

## Weaknesses

- limited mathematical depth
- generalized quantitative claims
- inconsistent benchmark normalization
- weaker implementation detail
- sometimes overly broad retrieval scope

---

# Overall Assessment

![Link to notebook](https://consensus.app/search/vision-transformer-efficiency-methods/WqfwrDPeRWqvZr0WRJ-XQw/?utm_source=share&utm_medium=clipboard)

Consensus is highly effective as a:

- literature synthesis tool
- survey assistant
- comparative reasoning engine

Compared to Elicit:

- Consensus is stronger for thematic organization and cross-paper reasoning
- Elicit is stronger for structured extraction from individual papers

Consensus excels at:

- identifying research trends
- grouping techniques
- summarizing trade-offs
- building literature review narratives

However, it is weaker for:

- detailed technical extraction
- rigorous quantitative benchmarking
- implementation-level understanding

---

# Key Insight

This evaluation highlights an important research gap.

Current literature-review tools are strong at:

- retrieval
- summarization
- thematic synthesis

but still weak at:

- structured scientific reasoning
- benchmark normalization
- reproducible comparison pipelines
- unified knowledge representation across papers

---

# 3. Perplexity Academic

## Prompt Design

### Main Prompt

```text
Survey recent methods (2020–2026) that improve the efficiency of Vision Transformers for image classification.

Include:
- sparse attention
- token pruning
- hierarchical transformers
- distillation
- linear attention
- lightweight architectures

For each category:
- explain the core idea
- discuss advantages and disadvantages
- mention representative papers
- compare trade-offs in FLOPs, memory, and accuracy
```

---

### Follow-Up Prompts

```text
Create a taxonomy of efficient Vision Transformer methods for image classification.
```

```text
Compare token pruning methods and sparse attention methods in efficient Vision Transformers.
```

```text
What are the main unresolved challenges in efficient Vision Transformer research?
```

---

# What Perplexity Academic Does Well

## 1. Best Narrative-Style Synthesis

Among the tested tools, Perplexity Academic produced the most readable and cohesive survey-style explanation.

Instead of only listing papers, it:

- organized methods into categories
- explained motivations
- summarized trade-offs
- connected methods conceptually

The generated content already resembled:

- a literature review section
- a taxonomy section
- a survey paper summary

This makes it highly useful for:

- drafting related work
- brainstorming survey structure
- rapidly understanding a research area

---

## 2. Strong Taxonomy Generation

Perplexity was particularly effective at building hierarchical organizations of methods.

### Example Taxonomy

- Attention Optimization
  - Sparse Attention
  - Linear Attention
- Token Management
  - Token Pruning
- Hierarchical Processing
- Model Compression
  - Distillation
- Lightweight Architectures

The system also explained:

- why these categories exist
- how they differ
- where hybrid approaches emerge

This is extremely valuable when writing:

- survey papers
- methodology overviews
- background sections

---

## 3. Better Conceptual Explanations

Compared to Elicit and Consensus, Perplexity provided stronger conceptual descriptions of:

- how methods work
- why they improve efficiency
- where trade-offs arise

### Example Conceptual Explanations

- Token pruning shortens sequence length.
- Sparse attention restricts pairwise interactions.
- Hierarchical transformers progressively merge features.
- Linear attention approximates softmax attention using kernel methods.

The explanations were:

- concise
- technically meaningful
- easy to understand

This improves usability for:

- learning new topics
- quickly entering a research area
- educational summaries

---

## 4. Strong Comparative Analysis

The comparison between:

- token pruning
- sparse attention
- hierarchical transformers

was especially strong.

Perplexity clearly discussed:

- FLOPs reduction
- memory savings
- throughput
- adaptability
- hardware implications
- accuracy trade-offs

The comparison tables were concise and practical.

### Example Comparison

| Method | FLOPs Reduction | Accuracy Impact |
|---|---|---|
| Token Pruning | 35–45% | ~0–0.5% drop |
| Sparse Attention | 40–50% | <1% drop |
| Lightweight Architectures | 50%+ | Neutral |

This style is highly useful for:

- quick benchmarking
- discussion sections
- identifying design trade-offs

---

## 5. Better Research-Gap Discussion

Perplexity produced stronger “open challenges” analysis than Elicit or Consensus.

The system discussed:

- deployment limitations
- instability on edge devices
- robustness issues
- interpretability gaps
- data requirements
- lack of theoretical understanding

This is useful when writing:

- future work sections
- motivation sections
- problem statements

---

# Limitations

## 1. Quantitative Claims Are Often Oversimplified

Perplexity frequently uses generalized ranges such as:

- “35–45% FLOPs reduction”
- “minimal accuracy drop”
- “2–7× speedup”

However:

- experimental settings differ
- backbones differ
- datasets differ
- FLOPs counting methods differ

The tool compresses these differences into simplified summaries.

This reduces benchmarking rigor.

---

## 2. Citation Precision Is Weaker

Compared to Elicit and Consensus:

- paper-to-claim alignment is less explicit
- individual claims are not always tightly grounded
- some statements are synthesized from multiple sources without clear separation

This can make:

- verification harder
- academic citation less reliable

Users still need manual validation.

---

## 3. Occasional Hallucinated Generalization

Perplexity sometimes:

- extrapolates trends too aggressively
- overstates conclusions
- simplifies nuanced findings

### Examples

- broad statements about edge deployment
- generalized robustness claims
- universalized efficiency improvements

The generated text is persuasive, but not always sufficiently precise for rigorous academic writing.

---

## 4. Limited Implementation-Level Detail

Although conceptually strong, Perplexity still lacks:

- equations
- architecture diagrams
- optimization details
- training procedures
- kernel implementations

It explains ideas better than exact mechanisms.

Users still need the original papers for:

- reproduction
- implementation
- deep technical understanding

---

# Example Output Characteristics

## Strengths

- excellent readability
- survey-style organization
- strong taxonomy generation
- clear conceptual explanation
- useful trade-off analysis
- strong research-gap discussion
- practical comparison tables

## Weaknesses

- weaker citation grounding
- simplified quantitative comparisons
- occasional over-generalization
- limited implementation detail
- less rigorous benchmarking consistency

---

# Suggested Screenshots

Include screenshots of:

- Main survey-style response
- Taxonomy generation output
- Token pruning vs sparse attention comparison
- Open challenges discussion
- Comparison tables

### Recommended Visuals

- hierarchical taxonomy section
- trade-off comparison table
- unresolved challenges summary
- category explanation section

---

# Overall Assessment

Perplexity Academic is the strongest tool among the three for:

- survey-style synthesis
- conceptual explanation
- taxonomy construction
- comparative discussion
- identifying research directions

### Comparative Strengths

- **Elicit** → strongest for structured extraction
- **Consensus** → strongest for aggregation and cross-paper synthesis
- **Perplexity** → strongest for narrative reasoning and survey generation

However, Perplexity still struggles with:

- rigorous quantitative normalization
- exact citation grounding
- implementation-level detail
- reproducibility-oriented analysis

---

# Key Insight

![Link to notebook](https://www.perplexity.ai/search/survey-recent-methods-2020-202-Wxcv5kibQgG126Xa14AQxg#3)

This evaluation again highlights a major gap in current literature-review systems.

Existing tools are strong at:

- retrieval
- summarization
- thematic explanation
- high-level comparison

but weaker at:

- structured scientific reasoning
- unified benchmark tracking
- reproducible evidence grounding
- consistent cross-paper knowledge representation

---

# Comparative Analysis

| Tool | Strength | Weakness |
|---|---|---|
| **Elicit** | Strong structured extraction, efficient paper discovery, useful trend summarization, good for rapid literature exploration | Incomplete extraction fields, weak critical analysis, biased retrieval toward dominant paper clusters, limited methodological depth |
| **Consensus** | Excellent thematic synthesis, strong comparative reasoning, organized survey-style summaries, broad literature coverage | Weak technical depth, generalized quantitative claims, inconsistent benchmark normalization, retrieval can become overly broad |
| **Perplexity Academic** | Best narrative-style explanation, strong taxonomy construction, strong conceptual reasoning, useful trade-off analysis and research-gap discussion | Weaker citation grounding, occasional over-generalization, simplified benchmarking, limited implementation-level detail |

---

# Research Gap

Current literature-review tools provide:

- fast paper retrieval
- high-level summarization
- thematic organization
- trend identification
- survey-style synthesis
- comparative discussion support

However, they still lack:

- structured scientific reasoning across papers
- unified benchmark normalization
- reproducible comparison pipelines
- consistent knowledge representation
- reliable paper-to-claim grounding
- preservation of technical implementation details

Existing systems are generally optimized for:

- retrieval
- summarization
- readability

rather than:

- rigorous scientific comparison
- evidence consistency
- reproducible literature analysis
- long-term knowledge structuring

As a result, researchers still need substantial manual effort for:

- validating quantitative claims
- comparing methods fairly
- tracing evidence back to original papers
- organizing literature systematically
- maintaining reproducible literature-review workflows

---

# Motivation for StructLitRAG

StructLitRAG aims to address these limitations by introducing a more structured and research-oriented literature analysis pipeline.

The goal is not only to retrieve and summarize papers, but also to:

- structure scientific knowledge consistently
- normalize benchmarks across papers
- preserve methodological and technical detail
- support cross-paper reasoning
- maintain citation-level evidence grounding
- improve reproducibility of literature analysis

Compared to existing tools, StructLitRAG is intended to function as:

- a retrieval system
- a structured knowledge base
- a comparative reasoning engine
- a reproducible scientific analysis framework

This positions StructLitRAG as a potential next-generation system for AI-assisted literature review and scientific knowledge organization.
