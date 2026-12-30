// Simplified from Simon Boehm's kernel 3 (github.com/siboehm/SGEMM_CUDA, MIT): C = A * B, N x N, N a multiple of 32
__global__ void matmul(int N, const float *A,
                       const float *B, float *C) {
  __shared__ float As[32][32], Bs[32][32];  // the block's shelf
  int r = threadIdx.x / 32, c = threadIdx.x % 32;  // my cell in the tile
  int x = blockIdx.x * 32 + r, y = blockIdx.y * 32 + c;
  float sum = 0.0f;
  for (int t = 0; t < N; t += 32) {         // slide along, tile by tile
    As[r][c] = A[x * N + t + c];            // load 1 number of A
    Bs[r][c] = B[(t + r) * N + y];          // and 1 number of B
    __syncthreads();                        // wait: shelf is full
    for (int k = 0; k < 32; k++)
      sum += As[r][k] * Bs[k][c];
    __syncthreads();                        // wait: everyone is done
  }
  C[x * N + y] = sum;
}
// launch: matmul<<<dim3(N / 32, N / 32), 32 * 32>>>(N, A, B, C);
