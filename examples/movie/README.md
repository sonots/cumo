# Movies

These examples are Cumo's own, not ports from CuPy.
Each one computes 600 frames of 1280x720 and hands them to `ffmpeg` through a pipe, which writes ten seconds of H.264.

| Example | What it shows |
| --- | --- |
| `ripples.rb` | Rings that spread over a tiled pool, seen from above. Only `NArray` expressions, so the same code runs on Numo and on Cumo |
| `pool.rb` | A pool in the sun, seen by a camera that moves around it. `NArray` moves the water, and an `ElementwiseKernel` in CUDA C traces a ray for each pixel |

```
GPU=1 ruby ripples.rb             # on Cumo, writes ripples.mp4
ruby ripples.rb                   # on Numo, which takes a while
ruby pool.rb                      # on Cumo, writes pool.mp4
ruby pool.rb another_name.mp4
```

They need an `ffmpeg` with `libx264` in `PATH`, and a file of the same name is overwritten.
