extern "C" __global__ void fill42(float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 42.0f;
}
