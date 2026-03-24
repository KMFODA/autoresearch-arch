# LLM Architecture Reference

A curated summary of architectural patterns from modern LLMs (2024-2026), distilled from
[rasbt/llm-architecture-gallery](https://github.com/rasbt/llm-architecture-gallery/blob/main/models.yml).
Focus is on techniques testable at small scale in single-file architecture search.

## Attention Mechanisms

### Grouped-Query Attention (GQA)
Used by: Qwen3, Gemma 3, OLMo 3, Llama 4, GPT-OSS, MiniMax M2, SmolLM3, Tiny Aya
- Share K/V heads across multiple Q heads (e.g. 8 KV heads for 32 Q heads)
- Reduces KV cache and parameter count with minimal quality loss
- The current default for most new models

### Multi-head Latent Attention (MLA)
Used by: DeepSeek V3/R1, Kimi K2, Mistral 3 Large, GLM-5, Sarvam 105B
- Compresses K/V into a low-rank latent space before projecting back
- Dramatically reduces KV cache size vs GQA
- Uses joint up-projection for queries and keys from compressed representation

### QK-Norm
Used by: OLMo 2/3, Qwen3, MiniMax M2/M2.5, Gemma 3, Sarvam 30B
- Apply RMSNorm or LayerNorm to Q and K after projection, before attention
- Prevents attention logit growth and improves training stability
- nanochat already does this; consider tuning the scaling factor

### Gated Attention
Used by: Arcee Trinity, Qwen3-Next, Qwen3.5
- Add a learnable gate that modulates attention output before residual addition
- Qwen3-Next uses "Gated Attention" layers interleaved with Gated DeltaNet

### Attention Scaling
- q*1.2, k*1.2 scaling (nanochat current) — sharpens attention distribution
- sqrt(head_dim) scaling (standard) — the classic approach
- Learnable per-head or per-layer attention temperature

## Sliding Window / Local-Global Attention Patterns

### Common Ratios
- 3:1 sliding/global (OLMo 3, Arcee Trinity, Tiny Aya, Step 3.5 Flash)
- 5:1 sliding/global (Gemma 3, Xiaomi MiMo-V2-Flash)
- 7:1 linear/MLA (Ling 2.5 — for hybrid linear-attention models)
- nanochat uses SSSL = 3:1 pattern

### Window Size Choices
- Xiaomi MiMo-V2-Flash: unusually small 128-token local window
- Gemma 3: standard local window with infrequent global layers
- Try varying the short window size (currently seq_len/4 in nanochat)

### Attention Sink
- GPT-OSS: uses attention sink mechanisms for stable long-context
- Dedicated sink tokens that always receive attention

## Position Encodings

### RoPE (Rotary Position Embeddings)
Used by: Nearly all modern models
- nanochat uses base=100000; standard is 10000
- Higher base theta enables longer context extrapolation

### NoPE (No Position Encoding) Layers
Used by: SmolLM3, Arcee Trinity, Kimi Linear, Sarvam 105B
- Periodically omit position encodings from some layers
- SmolLM3: every 4th layer has no RoPE
- Arcee Trinity: RoPE+NoPE hybrid
- Hypothesis: some layers learn better without positional bias

### Partial RoPE
Used by: MiniMax M2
- Apply RoPE only to a subset of head dimensions, leave rest position-free
- Combines benefits of positional and position-free representations

## Normalization

### Pre-Norm (standard)
Used by: Most models (Qwen3, Llama 3, Gemma 3, etc.)
- RMSNorm before attention and MLP
- nanochat uses this

### Post-Norm / Inside-Residual Post-Norm
Used by: OLMo 2, OLMo 3
- Norm applied after sublayer but inside the residual connection
- Reported to improve training stability at scale

### Sandwich Norm
Used by: Arcee Trinity
- Norm both before and after the sublayer (double normalization)
- Extra normalization may help with gradient flow

## MLP / FFN Variants

### ReLU² (current nanochat)
- Square of ReLU activation
- Sparse activations, potentially better feature selection

### SwiGLU
Used by: Llama 3/4, Qwen3, Gemma 3, Mistral, OLMo 3, most modern models
- Gate * Swish(x) with a gated linear unit
- Generally considered better than ReLU² but uses more parameters (3 matrices vs 2)
- Expansion ratio typically 8/3 instead of 4 to match parameter count

### GeGLU
- Gate * GELU(x) — similar to SwiGLU but with GELU activation
- Another strong gated alternative

### Parallel Attention + MLP
Used by: Tiny Aya
- Run attention and MLP in parallel instead of sequential
- `x + Attn(norm(x)) + MLP(norm(x))` instead of `x + MLP(norm(x + Attn(norm(x))))`
- Saves one sequential dependency, can improve throughput

## Residual Connections

### Per-Layer Scalars (current nanochat)
- resid_lambdas: scales residual stream per layer
- x0_lambdas: blends initial embedding back in
- Decaying init: stronger residual at early layers

### Smear / Previous-Token Mixing (current nanochat)
- Mix previous token's embedding into current position
- Cheap bigram-like information injection

### Backout (current nanochat)
- Subtract mid-layer residual before final norm
- Removes low-level features from logit computation

## Value Embeddings

### ResFormer-Style Value Residual (current nanochat)
- Alternating layers get value embeddings from token IDs
- Gated mixing into attention values
- Consider: frequency of VE layers, gate initialization, channels

## Hybrid Architectures (Linear Attention)

### Gated DeltaNet
Used by: Qwen3-Next, Qwen3.5, Qwen3-Coder-Next
- Linear attention variant that replaces most standard attention layers
- 3:1 ratio of DeltaNet to standard attention layers
- Significant efficiency gains for long context

### Lightning Attention
Used by: Ling 2.5
- Another linear attention mechanism
- 7:1 ratio with MLA layers

### Mamba-2 / State Space
Used by: Nemotron 3 Nano, Nemotron 3 Super
- Replaces most attention layers with Mamba-2 blocks
- Very sparse use of actual attention (e.g. only a few GQA layers in 54-layer model)
- Dramatic memory savings for long sequences

## Multi-Token Prediction

Used by: Step 3.5 Flash (MTP-3), Nemotron 3 Super
- Predict multiple future tokens simultaneously
- Can improve training signal density and inference throughput
- Step 3.5 Flash uses it during both training and inference

## Ideas to Try (Prioritized)

These are concrete experiments ordered roughly by expected impact and ease of implementation:

1. **SwiGLU MLP** — Replace relu² with SwiGLU (most common modern choice)
2. **NoPE layers** — Remove RoPE from every Nth layer (SmolLM3 style)
3. **Deeper model** — Increase DEPTH (more layers, possibly narrower)
4. **Parallel attention+MLP** — Tiny Aya style, saves sequential depth
5. **Vary sliding window ratio** — Try 5:1 (Gemma style) or all-local with fewer global
6. **Post-norm** — OLMo-style inside-residual post-norm
7. **Partial RoPE** — Apply RoPE to only half the head dimensions
8. **Attention temperature** — Learnable per-layer scaling instead of fixed 1.2
9. **Sandwich norm** — Double normalization per sublayer
10. **Remove smear/backout** — Test if these actually help (simplification wins)
11. **Vary VE frequency** — Every layer vs every 3rd vs none
12. **Smaller window size** — Try 128-token local window (MiMo style)

## Source

Full architecture catalog with configs and papers:
https://github.com/rasbt/llm-architecture-gallery/blob/main/models.yml
