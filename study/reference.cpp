// Cross-check the new backends against the repository's original FP32 engine.
#include "helpers.h"
int main() {
    auto tokens = load_floats("/work/exports/token_embeddings.bin", 50257ULL*768);
    auto pos = load_floats("/work/exports/position_embeddings.bin", 1024ULL*768);
    auto gamma = load_floats("/work/exports/final_ln_weight.bin",768);
    auto beta = load_floats("/work/exports/final_ln_bias.bin",768);
    std::vector<BlockWeights> blocks;
    for (int l=0;l<12;++l) blocks.push_back(load_block("/work/exports",l,768));
    auto scores=forward({464,3139,286,4881,318},tokens,pos,blocks,gamma,beta,768,12);
    std::ofstream output("/tmp/study_reference.bin", std::ios::binary);
    output.write(reinterpret_cast<const char*>(scores.data()),scores.size()*sizeof(float));
    return !output.good();
}
