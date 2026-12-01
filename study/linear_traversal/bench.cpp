#include "comparison_helpers.h"
#include <algorithm>
#include <array>
#include <iomanip>

int main() {
    constexpr std::size_t d = 768;
    const std::vector<int> prompt{464, 3139, 286, 4881, 318};
    const auto token_embeddings = load_floats("exports/token_embeddings.bin", 50257 * d);
    const auto positions = load_floats("exports/position_embeddings.bin", 1024 * d);
    const auto gamma = load_floats("exports/final_ln_weight.bin", d);
    const auto beta = load_floats("exports/final_ln_bias.bin", d);
    std::vector<BlockWeights> blocks;
    for (std::size_t i = 0; i < 12; ++i) {
        blocks.push_back(load_block("exports", i, d));
    }

    auto logits = [&](const std::vector<int>& tokens) {
        return forward(tokens, token_embeddings, positions, blocks, gamma, beta, d, 12);
    };
    contiguous_linear = false;
    const auto reference = logits(prompt);
    contiguous_linear = true;
    const auto actual = logits(prompt);
    double max_abs_error = 0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        max_abs_error = std::max(max_abs_error, std::abs(double(reference[i]) - actual[i]));
    }
    if (max_abs_error > .001) return 1;
    std::cerr << "First-step maximum absolute logit error: " << max_abs_error << '\n';

    std::cout << std::setprecision(9) << std::fixed;
    std::cout << "configuration,repeat,total_s,linear_s,other_s,linear_calls,generated_tokens\n";
    std::vector<int> expected_sequence;
    // Both implementations already ran one untimed prompt forward above.
    for (int rep = 1; rep <= 3; ++rep) {
        for (const bool contiguous : {rep % 2 == 0, rep % 2 != 0}) {
            contiguous_linear = contiguous;
            linear_elapsed = 0;
            linear_calls = 0;
            auto tokens = prompt;
            const auto start = std::chrono::steady_clock::now();
            for (int step = 0; step < 20; ++step) {
                const auto scores = logits(tokens);
                const auto next = std::distance(scores.begin(),
                    std::max_element(scores.begin(), scores.end()));
                tokens.push_back(static_cast<int>(next));
                if (next == 50256) break;
            }
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (expected_sequence.empty()) expected_sequence = tokens;
            if (tokens != expected_sequence || tokens.size() != prompt.size() + 20) return 2;
            std::cout << (contiguous ? "contiguous" : "strided") << ',' << rep << ','
                      << elapsed << ',' << linear_elapsed << ',' << elapsed - linear_elapsed
                      << ',' << linear_calls << ',' << tokens.size() - prompt.size() << std::endl;
        }
    }
    std::cerr << "Identical output IDs across all runs:";
    for (const int token : expected_sequence) std::cerr << ' ' << token;
    std::cerr << '\n';
}
