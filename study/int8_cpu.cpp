// Output-major weights. Each worker owns an output and accumulates in FP32.
#include <cstdint>
extern "C" void weight_only(const float* x, const int8_t* weight, const float* scale,
                            const float* bias, float* out, int rows, int width,
                            int outputs, int threads) {
    #pragma omp parallel for collapse(2) num_threads(threads) if(threads > 1) schedule(static)
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < outputs; ++col) {
            float sum = 0;
            #pragma omp simd reduction(+:sum)
            for (int k = 0; k < width; ++k)
                sum += x[row*width+k] * static_cast<float>(weight[col*width+k]);
            out[row*outputs+col] = sum * scale[col] + bias[col];
        }
    }
}
