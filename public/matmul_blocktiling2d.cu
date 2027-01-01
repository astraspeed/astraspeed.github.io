// Simplified from Simon Boehm's kernel 5 (github.com/siboehm/SGEMM_CUDA, MIT): C = A * B, N x N, N a multiple of 128
__global__ void matmul(int N, const float *A,
                       const float *B, float *C) {
  __shared__ float As[128][8], Bs[8][128];         // the shelf
  int r = threadIdx.x / 16, c = threadIdx.x % 16;  // my 8x8 square starts at (8r, 8c)
  int x = blockIdx.x * 128, y = blockIdx.y * 128;  // block's first row, first column
  float sum[8][8] = {0.0f}, a[8], b[8];            // 64 totals and my hands: registers
  for (int t = 0; t < N; t += 8) {
    for (int i = threadIdx.x; i < 1024; i += 256) { // I load 4 of A and 4 of B
      As[i / 8][i % 8] = A[(x + i / 8) * N + t + i % 8];
      Bs[i / 128][i % 128] = B[(t + i / 128) * N + y + i % 128];
    }
    __syncthreads();
    for (int k = 0; k < 8; k++) {
      for (int i = 0; i < 8; i++) a[i] = As[8 * r + i][k];  // pick up 8 of A
      for (int j = 0; j < 8; j++) b[j] = Bs[k][8 * c + j];  // and 8 of B
      for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
          sum[i][j] += a[i] * b[j];                 // 64 multiply-adds
    }
    __syncthreads();
  }
  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 8; j++) C[(x + 8 * r + i) * N + y + 8 * c + j] = sum[i][j];
}
// launch: matmul<<<dim3(N / 128, N / 128), 256>>>(N, A, B, C);
