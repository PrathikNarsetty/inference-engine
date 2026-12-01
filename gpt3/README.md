# GPT-3 Small architecture study

The 125M configuration in the GPT-3 paper has 12 blocks, 12 heads, 768 features per token and a 2,048-token context. Section 2.1 describes alternating dense causal and locally banded causal attention. The existing GPT-2 engine provides the block math and a dense baseline.

## First experiment

Compare the two attention patterns at the same model width, context length, precision and hardware. In a dense layer, position t can read keys and values from positions 0 through t. For a local window W that includes the current token, read positions max(0, t − W + 1) through t. Record W as an experimental setting.

For prefill, apply these bounds to each query row. For decode, use the same bounds when reading the layer's KV cache. Check that a local window covering the entire prefix reproduces dense attention. Measure prefill latency and decode time per token separately.

The existing GPT-2 export supplies 1,024 learned position vectors. It can serve as a controlled surrogate within that context limit. A pretrained GPT-3 inference run requires matching weights, including the position table.

[Brown et al., Language Models are Few-Shot Learners, section 2.1 and table 2.1](https://arxiv.org/html/2005.14165v4)
