/*
 * Parallel bitonic sort using CUDA.
 *
 * Version 3: steps that stay inside one block of threads share a single
 * kernel launch, which means fewer trips through the whole array.
 *
 * Compile with
 * nvcc -arch=sm_86 src/merged_passes.cu -o merged_passes
 *
 * Starting code: https://gist.github.com/mre/1392067
 * Based on http://www.tools-of-computing.com/tc/CS/Sorts/bitonic_sort.htm
 * License of the starting code: BSD 3
 */

#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <chrono>

/* Array size must be power of 2 */
/* The published timings sort 2^30 values. */
#define ARRAY_SIZE (1<<30)
#define THREADS 256
#define BLOCKS ((ARRAY_SIZE/2 + THREADS - 1) / THREADS)
#define NUM_VALS ARRAY_SIZE

float random_float()
{
  return (float)rand()/(float)RAND_MAX;
}

void array_print(float *arr, int length) 
{
  int i;
  for (i = 0; i < length; ++i) {
    printf("%1.3f ",  arr[i]);
  }
  printf("\n");
}

void array_fill(float *arr, int length)
{
  srand(time(NULL));
  int i;
  for (i = 0; i < length; ++i) {
    arr[i] = random_float();
  }
}

bool verify_sorted(const float *arr, size_t length) {
  for (size_t i = 0; i < length - 1; ++i) {
    if (arr[i] > arr[i + 1]) {
      printf("Sort error at indexes %zu and %zu\n", i, i + 1);
      return false;
    }
  }
  printf("Array sorted correctly\n");
  return true;
}

/* Single step kernel used when cross-block synchronization is required */
__global__ void bitonic_step(float *dev_values, unsigned int j, unsigned int k)
{
  unsigned int tid = threadIdx.x + blockDim.x * blockIdx.x;

  unsigned int groupSize = j << 1;
  unsigned int index1   = (tid / j) * groupSize + (tid % j);
  unsigned int index2   = index1 + j;

  bool ascending = ((index1 & k) == 0);

  float val1 = dev_values[index1];
  float val2 = dev_values[index2];

  if (ascending ? val1 > val2 : val1 < val2) {
    dev_values[index1] = val2;
    dev_values[index2] = val1;
  }
}

/*
 * Merged launches. The kernel iterates over a range of j values with
 * __syncthreads() so that multiple minor steps are executed per launch when
 * data is contained within a block.
 */
__global__ void bitonic_block(float *dev_values, unsigned int j_start, unsigned int j_end, unsigned int k)
{
  unsigned int tid = threadIdx.x + blockDim.x * blockIdx.x;

  for (unsigned int j = j_start; j >= j_end; j >>= 1) {
    unsigned int groupSize = j << 1;
    unsigned int index1   = (tid / j) * groupSize + (tid % j);
    unsigned int index2   = index1 + j;

    bool ascending = ((index1 & k) == 0);

    float val1 = dev_values[index1];
    float val2 = dev_values[index2];

    if (ascending ? val1 > val2 : val1 < val2) {
      dev_values[index1] = val2;
      dev_values[index2] = val1;
    }

    __syncthreads();
  }
}

/**
 * Inplace bitonic sort using CUDA.
 */
void bitonic_sort(float *values)
{
  float *dev_values;
  size_t size = NUM_VALS * sizeof(float);

  cudaMalloc((void**) &dev_values, size);
  cudaMemcpy(dev_values, values, size, cudaMemcpyHostToDevice);

  dim3 blocks(BLOCKS,1);    /* Number of blocks   */
  dim3 threads(THREADS,1);  /* Number of threads  */

  using clock_type = std::chrono::high_resolution_clock;
  auto start = clock_type::now();

  unsigned int k;
  /* Major step */
  for (k = 2; k <= NUM_VALS; k <<= 1) {
    unsigned int j = k >> 1;

    /* First handle j values that require multiple blocks and thus cannot be
       combined inside a single kernel */
    while (j > THREADS) {
      bitonic_step<<<blocks, threads>>>(dev_values, j, k);
      j >>= 1;
    }

    /* Remaining j values are computed inside one kernel launch */
    bitonic_block<<<blocks, threads>>>(dev_values, j, 1, k);
  }

  cudaDeviceSynchronize();
  auto t2 = clock_type::now();
  cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess) {
    printf("CUDA error: %s\n", cudaGetErrorString(error));
    exit(-1);
  }
  std::chrono::duration<double, std::milli> ms = t2 - start;
  printf("Kernel wall time elapsed: %g ms\n", ms.count());

  cudaMemcpy(values, dev_values, size, cudaMemcpyDeviceToHost);
  cudaFree(dev_values);
}

int main(void)
{
  float *values = (float*) malloc(NUM_VALS * sizeof(float));
  array_fill(values, NUM_VALS);

  bitonic_sort(values);
  verify_sorted(values, NUM_VALS);

  free(values);
  return 0;
}
