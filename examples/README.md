# Cumo examples

Ports of the examples in the CuPy repository ([cupy/examples](https://github.com/cupy/cupy/tree/main/examples)) to [Cumo](https://github.com/sonots/cumo).

Every file keeps the directory and name of its CuPy original, with `.py` replaced by `.rb`. Command line options, printed lines and the CPU/GPU structure are kept where Cumo can express them. Where the CPU side of an example uses NumPy, the port uses Numo, and the same method runs on either library, as `cupy.get_array_module` lets it in the original.

`movie` is the exception. It holds examples of Cumo's own, and [its README](movie/README.md) tells how to run them.

## Requirements

* Ruby 3.2 or later
* `numo-narray` or `numo-narray-alt`, for the CPU side of the comparisons
* `cumo` 0.10.0 or later, for the GPU side (only loaded with `GPU=1`). `stream/cusolver.rb` needs 0.12.0 or later built with cuSOLVER, `stream/cufft.rb` needs 0.14.0 or later built with cuFFT, and `movie` needs 0.16.0 or later
* `ffmpeg` with `libx264`, for `movie`
* `numo-linalg` or `numo-linalg-alt`, optional, for BLAS `dot` in `cg` and `gmm` (without it their CPU side is about ten times slower)

## Running

`backend.rb` picks the GPU side the way [narray-llm](https://github.com/Watson1978/narray-llm) does: the `GPU` environment variable set to `1`, `on` or `true` loads Cumo and makes `XM` point at it, and anything else leaves `XM` at Numo and does not load Cumo at all. The CPU side always runs on Numo (`HM`).

```
ruby cg/cg.rb           # CPU side only, no CUDA needed
GPU=1 ruby cg/cg.rb     # CPU side on Numo, then GPU side on Cumo, as the CuPy original
```

Without `GPU=1` the ported examples run their CPU arm and print `Skipping GPU (set GPU=1 to run it on Cumo)` where the GPU arm would be, so they run on a machine without CUDA. The stubs behave the same either way. The examples with no CPU side, which is everything under `jit`, `custom_struct`, `stream` and `peer` plus `finance/monte_carlo*`, `gemm/sgemm` and `movie/pool`, load Cumo directly and ignore `GPU`. Run an example from its own directory or from the repository root.

## Status

23 of the 34 CuPy examples are ported and run. The 11 that are not need a CUDA library Cumo has no binding for, a cuFFT feature Cumo does not expose, or a Python library with no Ruby counterpart.

| Example | Status | Notes |
| --- | --- | --- |
| `cg/cg.rb` | Ported | Conjugate gradient, CPU on Numo and GPU on Cumo |
| `kmeans/kmeans.rb` | Ported | Including `--use-custom-kernel`; `--output-image` prints a notice instead of drawing |
| `gmm/gmm.rb` | Ported | `--output-image` prints a notice instead of drawing |
| `finance/black_scholes.rb` | Ported | Naive and `ElementwiseKernel` arms |
| `finance/monte_carlo.rb` | Ported | `ElementwiseKernel` with its own xorshift128+ in the preamble |
| `finance/monte_carlo_multigpu.rb` | Ported | `--gpus` takes a comma separated list |
| `gemm/sgemm.rb` | Ported | `sgemm.cu` launched with `Function#launch`, timed with events |
| `jit/*.rb` | Ported | The kernels rewritten in CUDA C, since `cupyx.jit` has no counterpart |
| `custom_struct/*.rb` | Ported | Structs passed by value as `pack`ed bytes, templates by name expression |
| `peer/peer_matrix.rb` | Ported | Prints nothing on a single GPU box, as the original does |
| `stream/cublas.rb` | Ported | |
| `stream/cupy_event.rb` | Ported | |
| `stream/cupy_kernel.rb` | Ported | |
| `stream/cupy_memcpy.rb` | Ported | Pinned host memory |
| `stream/map_reduce.rb` | Ported | Ten streams mapped, one reduce stream waiting on their events |
| `stream/thrust.rb` | Ported | |
| `stream/cufft.rb` | Ported | `Cumo::FFT` |
| `stream/curand.rb` | Ported | `RandomState` and `lognormal` written in the example, over `rand_norm` |
| `stream/cusolver.rb` | Ported | `Cumo::Linalg` |
| `stream/cusparse.rb` | Not ported | No sparse matrix or cuSPARSE binding in Cumo |
| `cufft/callback/*.rb` | Not ported | No cuFFT callbacks in `Cumo::FFT` |
| `cutensor/*.rb` | Not ported | No cuTENSOR binding in Cumo |
| `cusparselt/matmul.rb` | Not ported | No cuSPARSELt binding in Cumo |
| `interoperability/mpi4py_multiple_devices.rb` | Not ported | No CUDA-aware MPI for Ruby |

A file marked "Not ported" is a stub. Running it prints which CuPy API the original relies on and what Cumo lacks, then exits with status 1, so the tree stays one-to-one with CuPy's and each stub can be filled in once Cumo grows the feature.

## Differences from the CuPy originals

* The GPU arm is opt-in through `GPU=1`; the CuPy originals always run it.
* Where the CuPy originals synchronize the null stream around `time.time()`, the ports call `cudaDeviceSynchronize` around a monotonic clock.
* Reductions in Cumo return 0-dimensional arrays rather than Ruby numbers, so a scalar that steers control flow is read back with `Float(...)` or `Integer(...)`, which reads a Numo scalar too.
* `numpy.random.choice(n, k, replace=False)` is `(0...n).to_a.sample(k)`, and `numpy.where(cond, a, b)` is written as arithmetic on a 0/1 mask, since neither library has a direct counterpart.
* Assertions from `cupy.testing` are written inline.
* `kmeans.rb --use-custom-kernel` hands the distance kernel each centroid's x then y. The CuPy original swaps them, which clusters its sample data right only because that data is symmetric about y = x.
* `Cumo::Linalg.eigh` reads the upper triangle whatever `uplo:` says, as numo-linalg-alt does, where `cupy.linalg.eigh` reads the triangle that `UPLO` names.
