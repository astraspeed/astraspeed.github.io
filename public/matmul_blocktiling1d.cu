// Simplified from Simon Boehm's kernel 4 (github.com/siboehm/SGEMM_CUDA, MIT): C = A * B, N x N, N a multiple of 64
__global__ void matmul(int N, const float *A,
                       const float *B, float *C) {
  __shared__ float As[64][8], Bs[8][64];           // the shelf
  int r = threadIdx.x / 64, c = threadIdx.x % 64;  // my 8 rows from 8*r; column c
  int ar = threadIdx.x / 8, ac = threadIdx.x % 8;  // my spot in the A tile
  int x = blockIdx.x * 64, y = blockIdx.y * 64 + c;
  float sum[8] = {0.0f};                           // 8 running totals, in registers
  for (int t = 0; t < N; t += 8) {
    As[ar][ac] = A[(x + ar) * N + t + ac];         // load 1 number of A
    Bs[r][c] = B[(t + r) * N + y];                 // and 1 number of B
    __syncthreads();
    for (int k = 0; k < 8; k++) {
      float b = Bs[k][c];                          // pick up 1 number of B
      for (int i = 0; i < 8; i++)
        sum[i] += As[8 * r + i][k] * b;            // use it for 8 answers
    }
    __syncthreads();
  }
  for (int i = 0; i < 8; i++)
    C[(x + 8 * r + i) * N + y] = sum[i];
}
// launch: matmul<<<dim3(N / 64, N / 64), 512>>>(N, A, B, C);
