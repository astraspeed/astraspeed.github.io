// Simplified from Simon Boehm's kernel 2 (github.com/siboehm/SGEMM_CUDA, MIT): C = A * B, all N x N
__global__ void matmul(int N, const float *A,
                       const float *B, float *C) {
  int x = blockIdx.x * 32 + threadIdx.x / 32;  // row: same for a warp
  int y = blockIdx.y * 32 + threadIdx.x % 32;  // column: 32 neighbours
  if (x < N && y < N) {
    float sum = 0.0f;
    for (int k = 0; k < N; k++)
      sum += A[x * N + k] * B[k * N + y];
    C[x * N + y] = sum;
  }
}
// launch: matmul<<<dim3((N + 31) / 32, (N + 31) / 32), 32 * 32>>>(N, A, B, C);
