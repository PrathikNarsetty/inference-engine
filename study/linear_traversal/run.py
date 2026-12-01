"""Compile a matched comparison of the two historical GPT-2 Small linear loops."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = "be379e2"
OPTIMIZED = "3da2cc7"


def source(revision):
    return subprocess.check_output(["git", "show", f"{revision}:helpers.h"], cwd=REPO, text=True)


def linear(header, signature):
    start = header.index(signature)
    end = header.index("\n}\n", start) + len("\n}\n")
    return start, end, header[start:end]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="GPT-2 Small exports/ directory")
    parser.add_argument("--compiler", default="clang++")
    args = parser.parse_args()
    original = source(BASE)
    start, end, strided = linear(original, "\nstd::vector<float> linear(")
    _, _, contiguous = linear(source(OPTIMIZED), "\ninline std::vector<float> linear(")
    wrapper = """
bool contiguous_linear = false;
double linear_elapsed = 0;
std::size_t linear_calls = 0;
inline std::vector<float> linear(const std::vector<float>& input,
    const std::vector<float>& weight, const std::vector<float>& bias,
    std::size_t rows, std::size_t input_width, std::size_t output_width) {
    const auto start = std::chrono::steady_clock::now();
    auto result = (contiguous_linear ? linear_contiguous : linear_strided)(
        input, weight, bias, rows, input_width, output_width);
    linear_elapsed += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    ++linear_calls;
    return result;
}
"""
    with TemporaryDirectory(prefix="gpt2-linear-") as scratch:
        tmp = Path(scratch)
        (tmp / "exports").symlink_to(args.weights.resolve(strict=True), target_is_directory=True)
        header = ("#include <chrono>\n" + original[:start]
                  + strided.replace(" linear(", " linear_strided(", 1)
                  + contiguous.replace(" linear(", " linear_contiguous(", 1)
                  + wrapper + original[end:])
        (tmp / "comparison_helpers.h").write_text(header)
        executable = tmp / "compare"
        subprocess.run([args.compiler, "-std=c++17", "-O2", "-I", str(tmp),
                        str(HERE / "bench.cpp"), "-o", str(executable)], check=True)
        subprocess.run([str(executable)], cwd=tmp, check=True)


if __name__ == "__main__":
    main()
