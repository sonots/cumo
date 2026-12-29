# 0.20.0 (2026/12/30)

Breaking changes:

* An Integer that is far too large for a size, an axis or an offset raises another exception. `reshape(2**70)`, `transpose(2**70, 0)` and `from_binary(s, 2**70)` raised `ArgumentError`, `sum(axis: 2**70)` raised `Cumo::NArray::DimensionError`, and `stride:` or `pad:` of the cuDNN methods raised `TypeError`. They raise `RangeError` now. `diagonal` and `trace` ignored an offset of `2**62` or more and answered for the main diagonal. They raise `ArgumentError`, or `RangeError` past 64 bits (PR #787)
* In the C API, `cumo_na_index_mark_filled`, `cumo_na_index_wait_fill`, `cumo_na_index_mark_derived`, `cumo_cuda_sync_epoch`, `cumo_cuda_sync_epoch_now`, `cumo_na_ndloop_wrote`, `cumo_bit_pos`, `m_count_true_cpu`, `m_count_false_cpu` and `CUMO_BIT_WHERE_MIN_KERNEL_SIZE` are gone. `cumo_bit_chunk` takes contiguous bits only, and `cumo_narray_view_t` and `cumo_cuda_stage_t` have other members. Rebuild every extension that uses the headers. To read the index array of a view on the CPU, use `cumo_na_index_host`, `cumo_na_index_host_at` or `cumo_na_ndloop_host_index`. In place of a write and `cumo_na_ndloop_wrote`, use `cumo_na_ndloop_write_element` (PR #780, PR #776, PR #775, PR #770)
* On WSL2 and Windows, numeric and `Bit` arrays are in memory that only the GPU can use. An extension has to copy the data before it reads it on the CPU. CUDA manages the memory pool there, so `Cumo::CUDA::MemoryPool.free_all_blocks` with a stream frees what every stream left, and `n_free_blocks` is only 0 or 1. On Linux nothing changes (PR #781)

Enhancements:

* Cumo runs on Windows without WSL2, with an mswin build of Ruby. Ruby 4.0 builds it with `cl`, and Ruby 4.1 needs `clang-cl`. RubyInstaller is not supported, because `nvcc` does not work with its compiler. This is new. Nearly all of the test suite has passed there with both, but on one PC only, and cuDNN has not been tried. See [docs/windows-native.md](docs/windows-native.md). Do not run 0.19.1 or older on Windows (PR #796, PR #794, PR #793, PR #792, PR #791, PR #789, PR #787, PR #785, PR #784, PR #783, PR #782)
* Add a guide to set up Cumo on Windows through WSL2, in [docs/windows-wsl2.md](docs/windows-wsl2.md). Update from 0.19.1 or older if you use WSL2. Those versions sometimes touch managed memory from the CPU while the GPU is running, as `map` does when another stream is busy, and WSL2 does not allow that (PR #774, PR #772, PR #771)

Fixes:

* Fix the comparisons of `Cumo::RObject` arrays, such as `eq` and `gt`, answering wrong when a kernel queued earlier writes to the same memory after them (PR #768)
* Fix storing an array with missing rows, such as `[]` or `[nil, nil]`, into a view of a `Cumo::RObject` array made with an index array. It could leave old values where zeros belong (PR #769)
* Fix a view such as `a[[3, 1, 5], true]` giving the wrong rows or crashing while another Ractor waits for the GPU (PR #770)
* Fix comparisons, `isnan` and the like, `argmin` and the like, and conversions of `Cumo::RObject` arrays when a method of an element starts a kernel. Storing such an array into a numeric or `Bit` array now writes nothing until every element is converted, so a conversion that raises no longer leaves a part of the values behind (PR #771)
* Fix an Enumerator that is dropped before its end keeping its copy of the array until the process exits (PR #780)
* Fix the memory pool reusing the memory of a freed array while a copy of it to a `Cumo::CUDA::PinnedMemory` still runs on a stream that was collected (PR #781)
* Fix `mask` and `a[bits]` returning a view that repeats one element when a custom `allocate` changes the shape of the values during the call. They raise `Cumo::NArray::ShapeError` (PR #776)
* Fix `Marshal.dump` of `Cumo::RObject` raising `invalid argument` on WSL2 (PR #773)
* Fix `gemm` of `Cumo::DComplex` crashing when Cumo is built with clang and the result has one element (PR #790)
* Fix `gem install cumo` failing when the path of the gems has a space in it (PR #788)
* Fix `require "cumo"` raising `LoadError` when RubyGems leaves `cumo.so` out of `lib`. The setting `install_extension_in_lib: false` does that today, and RubyGems plans to make it the default in 4.2 (PR #799)

Changes:

* Speed up `==`, `!=`, `count_true_cpu` and `count_false_cpu`, more than 20 times for 100,000 elements. The GPU counts now, where the CPU counted one bit at a time (PR #775)
* Speed up `where`, `where2` and `mask`, and so `a[bits]`, when the `Bit` is transposed or sliced. `where` on a transposed 1000x1000 mask is more than 10 times faster (PR #776)
* Speed up reading an array over 64 MB from Ruby. `to_a` of 4.3 million rows of 2 `DFloat` takes 0.35 seconds where it took 24. In return, `each` and the like keep the part they have read in CPU memory until the end. Converting a flat array of 72 MB to `Cumo::RObject` takes 1.3 to 1.8 times as long, and `each` over a view that picks scattered elements of an array that large about twice as long (PR #779)
* Speed up `map` and `map_with_index` by about 5 times for 100,000 elements. `inplace.map` still writes one element at a time and is not faster. `each` and `map` of a `Cumo::RObject` array of 200,000 elements are about 4 to 6 times faster (PR #780, PR #772)
* Speed up using an array on the GPU after it is loaded with `from_binary`, `store_binary`, `Marshal.load`, `Cumo::NArray.from_numo` or `set` with a String. Loading 1,000,000 `DFloat` and adding 1 is at least 5 times faster (PR #778)
* Speed up converting a numeric or `Bit` array to `Cumo::RObject` when the GPU has just written it (PR #777)
* These copies cost 6 to 7 microseconds per call, which shows on a small array that the GPU does not use. `from_binary` of 100 elements alone takes 7 microseconds where it took less than 1, but `from_binary` and an addition together are faster than before (PR #780, PR #778, PR #777)
* On WSL2, a wait for the GPU no longer takes longer the more memory the process holds. An array that does not fit in the memory of the GPU may not raise there. Windows can put the rest in the memory of the PC, where the GPU is several times slower. Cumo frees unused memory and runs the GC before it lets that happen (PR #781)

# 0.19.1 (2026/12/26)

Fixes:

* Fix a slowdown in programs that make many small calls. The checks added in 0.19.0 made decoding with small language models up to about 4% slower than on 0.18.0. The checks stay but cost less, most of all in `dot`, and the programs measured are within about 2% of 0.18.0 (PR #767)

# 0.19.0 (2026/12/26)

Breaking changes:

* `dot` raises `Cumo::NArray::ShapeError` when the two axes it sums over differ in length. The integer classes and `RObject` stretched an axis of length 1, so `Cumo::Int32.ones(2, 3).dot(Cumo::Int32.ones(1, 2))` gave an answer, and two 1-dimensional arrays did so in every numeric class. A number counts as an array of length 1, so `Cumo::Int32[1, 2].dot(2)` raises too. Numo still stretches the axis. For vectors use `a.mulsum(b)`, and for matrices `a[false, :new].mulsum(b[false, :new, true, true], axis: -2)`. The check costs `dot` of two 16x16 matrices about 10%, and larger ones less (PR #761)
* Storing an NArray into one that is too small for it raises `Cumo::NArray::ShapeError`. `Cumo::DFloat.new(1).store(Cumo::DFloat[4, 7])` kept the 4 and dropped the 7, and assigning several rows to `x[0, true]` kept one of them. `store`, `[]=`, `real=` and `imag=` are covered. Slice the source first to store a part of it. Values that broadcast to the receiver, and a Ruby Array, are stored as before (PR #729)
* The pooling and convolution methods raise `ArgumentError` for a negative `pad`. `max_pool` and `avg_pool` took it as a crop, so a sign mistake went unnoticed. Slice the array first to crop it. `conv` and `conv_transpose` raised `Cumo::CUDA::CUDNNError` (PR #718)
* `batch_norm`, `fixed_batch_norm` and `batch_norm_backward` normalize over the batch alone when `axis` is `[0]`, which is the default. Since 0.5.1 they normalized each channel instead on an array of three or more dimensions, and read only the first entries of `gamma` and the other parameters. To normalize each channel, pass every axis but 1, such as `axis: [0, 2, 3]`, and parameters of one element per channel. Any other `axis` raises `ArgumentError` or `Cumo::NArray::ShapeError`, and an array of more than five dimensions raises `ArgumentError` (PR #717)
* `gemm`, and `dot` of the floating-point and complex classes, broadcast the axes that stack matrices, as Numo's `dot` does. They paired the matrices by count, so (4, 1) stacked against (4) gave 4 matrices where it gives (4, 4) now, an axis of length 1 could be dropped from the answer, and (2, 4) against (4) raised. Axes that do not broadcast but hold as many matrices, such as (2, 3) against (6), now raise `Cumo::NArray::ShapeError` where they gave an answer. Reshape both to the same axes to pair the matrices in order (PR #715)
* In the C API, `cumo_na_step_sequence` takes `double *pend` before `pstep`, `cumo_na_store_rary_fetch` takes `bool *single` at the end, and `cumo_cuda_cudnn_GetBatchNormMode` takes the number of dimensions of the input first. Rebuild an extension that uses them (PR #754, PR #721, PR #717)

Fixes:

* Fix `cov` answering wrong values without an error. `Cumo::UInt16[0, 40000].cov(Cumo::Int16[0, 1])` read 40000 as -25536. Integers next to `HFloat`, `BFloat` or `SFloat` were rounded to that class first, so `Cumo::Int32[1000, 1001].cov(Cumo::BFloat[0, 1])` gave a covariance of 0 where it is 0.5. Weights of a narrow class wrapped or rounded, `HFloat` data overflowed in the sums, and an array with the `inplace` flag was overwritten. The class of the answer is the same as before (PR #766, PR #765, PR #746, PR #744)
* Fix `outer` counting `axis` in the receiver when the argument has more dimensions. A valid axis raised `ArgumentError`, or a negative one multiplied along another axis (PR #765)
* Fix `cov` raising for weights with 1-dimensional data, for `Bit` weights, for a 0-dimensional receiver, and for a Ruby Array as the second variable (PR #764, PR #746, PR #745)
* Fix `insert` putting the values of a negative index in the wrong places. `Cumo::Int32[1, 2, 3].insert(-1, [8, 9])` was [9, 1, 2, 3, 8], and is now [1, 2, 3, 8, 9] as with `Array#insert`. `insert` no longer changes the index array it is given, and takes a frozen one. A single position works with `axis` on an array of any number of dimensions. `insert` raises `IndexError` for an index before the start and `TypeError` for a `Bit` index, and `insert` and `delete` raise `ArgumentError` for an `axis` out of range (PR #764, PR #763, PR #748, PR #743)
* Fix `dot` of a 0-dimensional array with a number, which raised `NoMethodError`, and with an array of length 1, which raised on the floating-point and complex classes. `Cumo::RObject.asarray` of a single object now has the shape [1], as the other classes have (PR #763)
* Fix memory being shared between two arrays after a kernel launch fails inside `at`, and an invalid pointer being freed after an operation runs out of memory (PR #762)
* Fix the operation after a rescued `Cumo::CUDA::OutOfMemoryError` raising "out of memory" itself. It could also raise when the pool had freed unused memory and the allocation had worked in the end (PR #759)
* Fix `RObject` arrays losing elements to the GC, which crashed the process or turned an element into another object. It happened when the GC ran during `reshape!`, `tril!` or `triu!`, and during an operation on a view made with an index array (PR #758, PR #749)
* Fix the methods of `Cumo::NMath` crashing the process when given an Array of nils. They raise `TypeError`, as `Cumo::NArray.cast` now does (PR #757)
* Fix `bincount` with weights reading the wrong rows, or memory outside the array, when the values or the weights are a view of one row (PR #756)
* Fix an operator answering wrong when both operands have the `inplace` flag and overlap, as in `a.inplace + a.reverse.inplace`, and `Bit#mask` selecting the wrong elements when the mask has the flag and overlaps the values (PR #755)
* Fix the last element of an array made from a decimal step passing the end. `Cumo::DFloat[0.0.step(0.3, 0.1)]` ended with 0.30000000000000004, and now ends with 0.3 as `to_a` does. `Cumo::Int32[0...0]` is empty where it was [0], and `Cumo::Int32[0..4.35 * 100]` has 435 elements where it had 436 (PR #754)
* Fix the reductions of `RObject` ignoring `nan: true`. An element counts as a NaN when its `nan?` says so. Without `nan: true`, `min`, `max`, `minimum` and `maximum` now pass over a NaN as they do on `DFloat` (PR #753)
* Fix `&`, `|`, `^`, `~` and `reciprocal` of `RObject` raising `NoMethodError` for numbers. They call the operators of the element, and `reciprocal` is `1 / x` as Ruby computes it (PR #752)
* Fix `RObject#conj` returning `Complex` elements unchanged. It calls `conj` on each element, so it raises `NoMethodError` for an element that has none, such as a String, where it returned the array (PR #751)
* Fix a complex array converted to `RObject` holding the whole array in every element. Arithmetic, `dot` and `concatenate` of the two classes were wrong too (PR #750)
* Fix `Cumo::Linalg.expm` answering wrong for an array with the `inplace` flag. `norm`, `eig` with `left: true`, `lstsq` and `percentile` with an `axis` answered right but changed such an array, and so did `dot` and `fftconvolve` for a 0-dimensional one (PR #747)
* Fix `linspace` and `logspace`. One point gave NaN or an unrelated number and now gives the start, the last point could miss the end value, and the integer classes could come out one too low. `Cumo::Int32.linspace(-5, 5, 16)[9]` was 0 and is now 1. `seq` of the integer classes with a decimal step also came out one too low at times (PR #742, PR #741, PR #740)
* Fix `cumsum` and `cumprod` with `nan: true` keeping the NaNs before the first number, which are 0 and 1 now. A NaN that the computation itself makes, as Inf - Inf, now stays to the end instead of starting over (PR #739)
* Fix an operation on an array that was never initialized, such as `Cumo::DFloat.allocate`, reading invalid memory on the GPU. Every operation after it failed too. It now raises `RuntimeError` (PR #738)
* Fix operations reading or writing memory they do not own when a class overrides `allocate`, `cast` or `dup`. `gemm`, `bincount`, `add_at`, `quantize_symmetric`, the elementwise operations and storing an Array of arrays were affected. An answer of another element type raises `TypeError` (PR #737, PR #736, PR #735, PR #726)
* Fix `median` wrapping around or overflowing on an even count of large elements. `Cumo::Int32[2**30, 2**30].median` was negative (PR #734)
* Fix `Cumo::CUDA::ReductionKernel` raising `Cumo::CUDA::CompileError` for a long axis when its reduce expression, identity or post expression uses an input passed as a number (PR #733)
* Fix `to_i`, `to_f`, `to_c`, `Cumo::Linalg.norm` and `Cumo::Linalg.cond` raising `NoMethodError` under compatible mode (PR #732, PR #730)
* Fix `CUMO_DUMP_CUDA_SOURCE_ON_ERROR=1` hiding the compile error it was meant to explain (PR #731)
* Fix an Array that holds an empty row losing its last rows. `Cumo::DFloat.cast([[], [7]])` was [[0]], and is now [[0], [7]]. An empty row counts in the shape, so `Cumo::DFloat.cast([[7], []])` has the shape [2, 1] where it had [1, 1] (PR #728)
* Fix complex `asinh`, `asin` and `acos` losing digits at large values and near 0. `asinh(-1e4)` was -Infinity on `SComplex`. They take about 1.3 times as long on `DComplex` (PR #727)
* Fix `batch_norm` failing when the receiver or `y:` is an `HFloat` or `BFloat` view that starts at an odd element. Every operation after it failed too (PR #724)
* Fix `gemm` and the cuDNN methods, such as `conv` and `batch_norm`, answering garbage or raising when the array they write to shares memory with an input (PR #723, PR #722)
* Fix 0-dimensional arrays being dropped from an Array. `Cumo::DFloat[x.sum, y.sum]` was empty, `x.append([x.sum])` appended nothing, and `x[[x.max_index, 0]]` raised. `a[0..1, true] = [a[1, true], a[0, true]]` now swaps the two rows, where it left both alike. `RObject` takes the element out of such an array (PR #721)
* Fix `Cumo::CUDA::ElementwiseKernel` reading an input after an output overwrote it, when the same array is given for both (PR #720)
* Fix `divmod` answering wrong when an operand has the `inplace` flag, is an Array or is of another class. `Cumo::Int64[-7].divmod([3])` gave -2 and -1, and gives -3 and 2 (PR #719)
* Fix `percentile` with integers far apart wrapping around. `Cumo::Int16[-20000, 20000].percentile(50)` was -32768 (PR #716)

Changes:

* The setup in the README no longer adds the current directory to `CPATH`, `LIBRARY_PATH` and `LD_LIBRARY_PATH` when they are not set. If you copied the old lines into your shell profile, copy the new ones (PR #760)

# 0.18.0 (2026/12/12)

Breaking changes:

* Integer division on `Int8`, `Int16`, `Int32` and `Int64` rounds the quotient down, as Ruby's `Integer#/` does, where it truncated toward zero. `Cumo::Int64[-7] / 2` answers -4 where it answered -3, so `/` now agrees with `divmod` and `%`, which already followed Ruby. A quotient that is negative and not exact comes out one less than before. Numo truncates `/`, `%` and `divmod` alike. Code moved from Numo now gets a different quotient from `/` without an error, where only `%` and `divmod` differed before. Unsigned classes, floats and `RObject` are unchanged (PR #713)

Fixes:

* Fix `cov` dividing in integers when given integer weights. `Cumo::Int32[[0, 1]].cov(fweights: Cumo::Int32[1, 1])` answered 1 instead of 0.5. Integer `aweights` also made the correction to the divisor an integer division whatever the class of self, so `Cumo::DFloat[[1, 2, 4]].cov(aweights: Cumo::Int32[1, 2, 3])` answered 2.208 where numpy answers 2.409, and a narrow class such as `UInt8` wrapped when the weights were squared. Integer data is now computed in `DFloat`, as it already was without weights, and `cov` of a `Bit` array answers a `DFloat` where it raised `NoMethodError` (PR #714)
* Fix `dot` flattening the result of a vector with stacked matrices on the classes that go through `gemm`. `Cumo::DFloat.new(2, 2, 3).dot(Cumo::DFloat[1, 2, 3])` had shape [4], where the integer classes and numpy give [2, 2] (PR #712)
* Fix `Math.sinc` answering NaN at 0 on `DFloat`, `SFloat`, `DComplex` and `SComplex`. Fix complex `exp2` and `exp10` leaving ln 2 and ln 10 out of the phase, so `exp2(1i)` answered `Math::E ** 1i`. Fix complex `acosh` taking the branch with a negative real part wherever the real part of the argument is negative, so `acosh(-2)` gave -1.317+3.142i. On `SComplex`, `exp2` and `exp10` now compute in single precision throughout, so a large argument can come out a few ULP coarser than before (PR #711)
* Fix `bincount` without weights wrapping a count past `2**32 - 1` around in `UInt32`. It picked `UInt32` or `UInt64` by the number of bins alone, so `Cumo::UInt8.zeros(2**32 + 1).bincount` gave `UInt32` [1]. It now counts in `UInt64` when the bins or the last axis of self are longer than `2**32 - 1` (PR #710)
* Fix `Bit#where`, `where2`, `max_index`, `min_index`, `argmax`, `argmin` and `sort_index` answering negative positions on an array of more than `2**31` elements. They answered in `Int32` up to `2**32 - 1` elements, and now answer in `Int64` past `2**31` (PR #709)
* Fix a view reading or writing past or before its base after `marshal_load` made the base smaller. A view flattened from one with a reversed axis, an offset or a stride too large for its field could pass the check. Using such a view now raises, as a view that reaches past the end of the base already did (PR #707)
* Fix `**` on `RObject` crashing or answering wrong with an `Integer` exponent. `Cumo::RObject[2] ** 3` gave 2 and `Cumo::RObject[2] ** 8` crashed the process. Exponents past the `Int32` range work too (PR #706)

Changes:

* The API reference says what each method does, where many descriptions restated the method name, such as "Binary sub." for `-`. The descriptions come from running each method. Every reduction, cum and sort describes `axis` and `keepdims` the same way, 87 aliases that showed nowhere in the typed classes are listed, and the methods and constructors that had no summary have one (PR #705, PR #704, PR #703, PR #702, PR #701, PR #700, PR #699, PR #698, PR #697, PR #696)
* The gem links its documentation to rubydoc.info again, since gemdocs.org leaves out every description written in C, which is almost all of Cumo's (PR #695)

# 0.17.0 (2026/12/08)

Breaking changes:

* `initialize_copy` raises `ArgumentError` when the receiver is a view, raises `RuntimeError` before it stores anything when the source cannot be read, and lets a 0-dimensional cast lose the value it was holding lazily when the shape changes, as `initialize` does (PR #689)
* `NArray#free` answers `false` rather than freeing the buffer while an operation walks the array, and `reshape!` is refused on such an array and on every view of it. The C API drops `cumo_na_release_lock`, and `cumo_na_lock` and `cumo_na_unlock` take a `cumo_narray_t *` (PR #688)
* `Cumo::CUDA::Device.get_currend_id` is gone, and the method is now `Device.current_id` (PR #666)

Fixes:

* Fix a cuDNN batch norm writing its output through a descriptor built for a shape the output no longer has. A `y`, a `gx`, a `ggamma` or a `gbeta` reshaped from inside another argument's `allocate` now raises `Cumo::NArray::ShapeError` (PR #694)
* Fix `conv`, `conv_transpose`, `conv_grad_w`, `pooling_forward` and `pooling_backward` reading past the end of an argument's shape. The key the algorithm cache is looked up with reads as many dimensions as the call was set up with, so an argument reshaped to the same number of elements and fewer dimensions, from inside another argument's `allocate` or inside the `to_int` of a `stride`, left it reading heap it does not own. Such an argument now raises `Cumo::NArray::ShapeError` (PR #693)
* Fix the eight cuDNN methods computing with another array's memory. Giving an argument its device buffer runs `allocate`, and making one contiguous runs `dup`, so the Ruby in either could free or reshape an argument whose pointer had already been taken, and the memory pool handed that block to the next array. Of ten paths measured, seven ran without a word, and `conv` answered the values of the array that took the freed block. `batch_norm` also no longer accepts a `running_mean` or a `running_var` with no buffer, since it blends them with what they already hold (PR #692)
* Fix the thirteen cuSOLVER routines computing with another array's memory, for the same reason. `Cumo::Linalg.eigh` answered the eigenvalues of a matrix of zeros rather than of the one it was given, and six of the eleven routines that take more than one array were measured overwriting another live array's memory (PR #691)
* Fix the CUDA bindings using memory and handles that Ruby freed while the arguments were being converted. A kernel launch refuses an array frozen inside `allocate`, `Cumo::CUDA::Driver.narray_view_layout` raises `RuntimeError` for a view with no buffer, and NVRTC refuses a string that gained a NUL after it was checked (PR #690)
* Fix `initialize_copy` writing outside the buffer it allocated when the source is read through Ruby, which could take the receiver apart in between (PR #689)
* Fix a segmentation fault when the method of an RObject element frees, reshapes or replaces the array the loop is walking. Six such paths were reproduced (PR #688)
* Fix `divmod` on an RObject array refusing an element whose `divmod` answers an object that is not exactly a two-element Array, which Ruby itself accepts (PR #687)
* Fix the memory of a destroyed stream going to another stream before the work on it is done. `Stream#destroy` now waits for the whole device (PR #686)
* Fix a stream destroyed in another Ractor taking the process down at the next launch, which now raises `ArgumentError` (PR #685)
* Fix `[]=` silently writing nothing where an index array of more than one dimension points (PR #684)
* Fix `gemm` returning uninitialized memory when `beta` is given with no `c` for it to scale, which now raises `ArgumentError`. `Cumo::Blas.gemm` is affected too (PR #682)
* Fix `rand` with a range returning its upper bound, which rounding could reach (PR #681)
* Fix work queued after `Stream.null.with` overtaking the work inside it on a non-blocking stream (PR #677)

Changes:

* The constants and methods meant for Cumo's own use are no longer part of the API reference, and such a constant raises `NameError` where it used to answer a value (PR #665)

# 0.16.1 (2026/11/23)

Changes:

* The gem links its documentation to the page of its own version on gemdocs.org, since rubydoc.info is down (PR #664)

# 0.16.0 (2026/11/22)

Breaking changes:

* `ElementwiseKernel` raises `ArgumentError` when a raw output is left out, unless `size:` gives its length, as CuPy does. It allocated one with the shape of the loop, which the kernel could leave partly uninitialized or write past. A call that left out a raw output and wrote only inside the loop has to pass the output now (PR #650)
* `ElementwiseKernel` no longer broadcasts a raw output against the inputs or lets it decide how many elements the kernel runs over, as in CuPy. A raw output larger than the inputs gets only the elements the kernel writes, a raw output smaller than the loop is no longer refused, so the kernel has to stay inside it, and a call whose arrays are all raw needs `size:` (PR #648)

Fixes:

* Fix out-of-bounds reads and writes when the `to_int` of a subscript reshapes the array it indexes. With `x` of shape [3, 2] and an `i` that reshapes it to [1, 6], `x[[2, i], true]` read and wrote past the buffer. Indexing now raises `RuntimeError` when the shape changed while the subscripts were read. Indexing an array made by `Class#allocate` no longer crashes (PR #662)
* Fix out-of-bounds reads and writes when a 0-dimensional array is indexed by an index array. `Cumo::DFloat.cast(7)[Cumo::Int32[0, 0]]` read past the array, and `z[2][[0, 0]] = 1` also wrote to `z[3]`. Every entry now selects the one element, and an entry out of range raises `IndexError` as before (PR #661)
* Fix `Bit#where`, `Bit#where2` and indexing by a Bit array possibly writing into freed memory when the memory pool ran short, since the retry runs `GC.start` and a finalizer could free a buffer the kernels were about to fill (PR #657)
* Fix device memory growing without bound in a loop that drops views made by indexing. Such a view owns an index array that the GC was never told about, so reversing a view indexed by 10^7 Int64 values 50 times grew the memory pool by 4 GB without running the GC (PR #653)
* Fix `ElementwiseKernel` allocating a raw output it was not given with the shape of the loop (PR #650)
* Fix `ElementwiseKernel` reading a raw input in place while an output overwrites it. A raw input that overlaps any output is now read from a copy (PR #649)
* Fix `ElementwiseKernel` raising `ArgumentError` for a raw output shaped unlike its inputs, such as a larger array a kernel adds rows into with `atomicAdd`. An input that is not raw and shares memory with a raw output is read from a copy (PR #648)
* Fix a beginless range such as `a[..3]` or `a[(..3).step(2)]` raising `TypeError` as a subscript. It starts at the first element for a positive step and at the last for a negative one (PR #645)
* Fix an Enumerator subscript ignoring its step, so `(0..4).enum_for(:step, 2)` selected every element and `(4..0).enum_for(:step, -1)` none. The step of an Enumerator has to be a nonzero Integer, as that of an ArithmeticSequence does, so a step of 0 or 2.0 raises `ArgumentError` (PR #644)

Changes:

* Add `add_at(*index, values)`, numpy's `add.at`, which adds every value of a place selected more than once. It takes the subscripts of `[]=`, casts the values to the type of the array first, and takes no subscripts on a 0-dimensional array, as numpy does. An Int32 or Int64 index array into an array that is not a view is read where it sits, which for 10^7 indices into 1000 places is about 1.6 to 1.9 times faster than going through a view and runs no GC (PR #663, PR #659)
* Add `searchsorted`, numpy's `searchsorted`, with its `side:` and `sorter:`, its order with NaN after every number, and its promotion, which unlike Cumo's arithmetic compares UInt32 with Int32 in Int64 and SFloat with Int64 in DFloat. For 5 million sorted doubles and as many values it is about 8.7 times faster than a concatenation and `sort_index` (PR #658)
* On Ruby 3.3 and later, an array whose buffer is 1 MiB or more is not write-barrier protected, as every array was up to Ruby 3.2. A large temporary is freed by the next minor GC, where it could keep its device memory until a major GC and bring that major GC sooner. Steps that make many large temporaries run up to about 1.5 times faster, and an old container that holds such an array is scanned at every minor GC (PR #660)
* `Bit#where`, `Bit#where2` and indexing by a Bit array of fewer than 8192 elements compact on the device when the walk is one segment, where they walked the bits on the host. On 1000 elements this is about 22 to 34 times faster (PR #657)
* `sort` and `median` of float arrays sort the keys alone. Sorting 10^7 SFloat is about 1.6 times faster, 10^7 HFloat about 1.7 times and 10^6 DFloat about 1.6 times, and the median of 10^7 SFloat about 1.45 times. NaNs now come out in the order of their bits rather than their input order, so the median of a row of NaNs can be a NaN with other bits (PR #656)
* `bincount` with few bins counts in shared memory first. 10^8 items in 10 bins are counted about 4.3 times faster, 7.0 times with float weights and 5.8 times with double weights. Weighted sums are added per block, so their rounding differs from before, as the order of the atomic adds already made it vary (PR #655)
* An Int32 or Int64 index array is read where it is rather than copied into a new Int64 array. Gathering 10^7 elements by an Int64 index is about 1.66 times faster, 10^5 elements about 1.23 times, and storing through 10^7 indices about 1.17 times (PR #654)
* `diff` with `n` of 1 subtracts the two slices once on the built-in numeric types, about 2.5 to 3.9 times faster on SFloat and DFloat with the same bits for real and integer types. A complex result no longer gets a NaN part from an infinite operand, and a zero part can take the other sign, as in numpy (PR #652)
* Building an array from ranges or arithmetic sequences reads each one's end once, which is about 1.3 times faster for 20,000 ranges and about 1.24 times for 20,000 arithmetic sequences. A Range subclass that overrides `exclude_end?` is read in array data and axes as subscripts read it (PR #647)

# 0.15.0 (2026/11/02)

Breaking changes:

* A subscript of an empty array is read as it is for any other array, where every subscript of an empty array raised `Cumo::NArray::ShapeError`. `a[true, 1]` of a 0 x 3 array answers an empty view, and a subscript that names an element raises as it does for any array, so `a[0]` raises `IndexError`. An empty range now selects nothing when it starts where an element could be inserted, as with `Array#[]`, so `b[2...2, true]` of a 2 x 3 array answers a 0 x 3 view where it raised `RangeError`. The README lists where this differs from Numo (PR #641)
* `Cumo::RObject` no longer has `store_binary`, `to_string`, `hton` or `Cumo::RObject.from_string`, and `set` with a String raises `NoMethodError` for it. They read or wrote the object references of an RObject as raw bytes, so the next garbage collection could crash, and `to_string` gave out heap addresses. Calling the methods of `Cumo::NArray` on an RObject through `bind_call` raises `TypeError` (PR #638)

Fixes:

* Fix `require "cumo"` under `ruby -w` warning "method redefined; discarding old %". Cumo no longer defines `Range#%` again, which Ruby has had since 2.6 and which works the same (PR #643)
* Fix a crash, possible since 0.7.0, when storing an Array whose NArray row of another type is followed by a row that raises, such as one with the wrong number of dimensions. The garbage collector could free the cast copy of the row before the store let go of it (PR #642)
* Fix a range with a negative step and an excluded or missing end selecting the wrong elements: `(4...1).step(-1)` selected 5 elements of a 5-element array where it should select 3, and `(3..).step(-1)` none. Fix a stepped range that selects nothing returning elements, as `(1..0).step(2)` returned one and `(3...3).step(-1)` two (PR #641)
* Fix `to_a` and `format_to_a` aborting when Cumo is compiled with `RUBY_DEBUG` against a Ruby whose headers check the index of `RARRAY_AREF`, as Ruby master does since ruby/ruby@61261bf5c4 (PR #640)

Changes:

* CI builds against CUDA 13.4.3 on Ubuntu 26.04 where it built against 13.4.1 on Ubuntu 24.04, and the CUDA 12.9.2 job builds for sm_121 where it built for sm_120 (PR #639)
* The first `sort`, `median` or `sort_index` of a type loads the sort kernels of that type alone, where the first of a process loaded those of all twelve types. On SFloat the first `sort` is about 5.7 times faster, `median` about 9 times and `sort_index` about 3 times (PR #636)
* The first `cumsum` or `cumprod` of a process no longer loads every sort kernel, which makes the first SFloat `cumsum` about 2.1 times faster and keeps the peak RSS 57 MB lower (PR #635)
* `sum`, `mean`, `max`, `min` and the `dot` of two vectors have a kernel module of their own, so the first of them on a type no longer loads every reduction of the type. The first SFloat `sum` or vector `dot` of a process is about 8.6 times faster (PR #634)

# 0.14.1 (2026/10/22)

Fixes:

* Fix a host loop such as `each` yielding the old values of an array after its block wrote the array through `store_binary`, an in-place `cumsum` or `cumprod`, or an in-place `map` or `map_with_index`, also one paused by an Enumerator (PR #631, PR #630)
* Fix an in-place `map_with_index` over a view that reaches an element more than once, such as `x[[0, 0, 0]]`, reading the element as it was before its own write. It now reads its own write, as `map` and numo do (PR #631)
* Fix the release gem recording the tag of the previous release as `Cumo::REVISION`, as the 0.14.0 gem does with `"v0.13.0-11-gafd8ead9"`. `rake release` now makes the tag before it builds the gem, so this gem gives `"v0.14.1"` (PR #626)

Changes:

* `+`, `-`, `*` and `/` between a complex array and a real array of the same precision, in either order, read the real array as it is rather than casting it to a complex array first. On 4M elements this makes SComplex with SFloat about 1.7 to 1.8 times faster, and DComplex divided by DFloat about 1.4 times. The answers are the same but for the sign of a NaN (PR #632)
* A host loop such as `each` whose block writes to the device copies the rest of the row, or of the array, again at once when copying the elements one at a time would cost more. With one write early in an `each_with_index` over 100,000 elements, the loop is about 90 times faster and about as fast as with no write. With a write at every 100th element it is about 12 times faster, and with a write at every other element about 16% slower (PR #631)

# 0.14.0 (2026/10/18)

Breaking changes:

* `cumo.h` no longer defines `CUMO_VERSION` or `CUMO_VERSION_CODE`. `Cumo::VERSION` and `Cumo::NArray::VERSION` are defined in Ruby. The new `Cumo::REVISION` tells a release gem from one built from a checkout. A release gives its tag, and a gem built at a later commit gives something like `"v0.14.0-3-g1a2b3c4d"`. The 0.14.0 gem was built before its tag was made, so it gives `"v0.13.0-11-gafd8ead9"`. `rake release` makes the tag before the gem from the next release on (PR #617, PR #626)

Fixes:

* Fix a host loop such as `each_with_index` yielding the old values of an array after a kernel launched from its block through `Function#launch`, `ElementwiseKernel` or `ReductionKernel` wrote the array (PR #625)

Changes:

* Add `Cumo::FFT`, the functions of `numpy.fft` on cuFFT with numpy's arguments as keywords: `fft`, `ifft`, `rfft`, `irfft`, `hfft`, `ihfft`, `fft2`, `ifft2`, `rfft2`, `irfft2`, `fftn`, `ifftn`, `rfftn`, `irfftn`, `fftfreq`, `rfftfreq`, `fftshift` and `ifftshift`, and `fftconvolve`, which answers the full linear convolution as `scipy.signal.fftconvolve` does. Load it with `require "cumo/fft"`. Single precision stays single, as in CuPy. cuFFT is loaded the first time a transform runs, and `Cumo::CUDA::Cufft.available?` says whether it can be. A thread keeps up to 16 plans for each device, which `Cumo::CUDA::Cufft.plan_cache_info` and `clear_plan_cache` show and let go (PR #623, PR #622, PR #621, PR #620)
* Add `Cumo::Pocketfft`, the functions of `Numo::Pocketfft` from numo-pocketfft on `Cumo::FFT`, with the same arguments, return types and errors. Load it with `require "cumo/pocketfft"`. A 0-dimensional array raises `Cumo::NArray::DimensionError`, where numo-pocketfft fails on it in a different way in each function (PR #623)
* Add `Cumo::NArray.from_numo` and `Cumo::NArray.to_numo`, which copy an array between Numo and Cumo and keep its type, where `Cumo::NArray.cast` read the elements one by one through a Ruby Array and turned an SFloat into a DFloat (closes issue #87, PR #619)
* `Cumo::Linalg.expm` of a dense matrix that needs squaring skips the check for a triangular matrix that 0.13.0 added, which makes a 64 x 64 expm about 8% faster in SFloat and 6% in DFloat (PR #618)

# 0.13.0 (2026/10/12)

Breaking changes:

* An integer array raised to a negative integer power raises `Cumo::NArray::ValueError`, where it answered 0 even for a base of 1 or -1. numo-narray-alt now raises here too, as NumPy does. A signed integer exponent held in an array is checked on the device, so such a `**` now waits for its kernel, as integer division by an array does. An exponent array that holds `2**31` or more is no longer narrowed to 32 bits, so `Cumo::Int64[1] ** Cumo::Int64[2**31]` answers `[1]` where it answered `[0]` (PR #614)

Fixes:

* Fix `inspect` printing `(empty)` for a scalar cast to an array, such as `Cumo::DFloat.cast(5.0)`, and for its views, which it did since 0.5.10. Its value and the operators on it were right. Fix such an array that is frozen, as `Ractor.make_shareable` leaves it, raising `FrozenError` when read, and then answering 0 to some operators and its value to others (PR #616)
* Fix a crash, or a read of the wrong memory, when a 0-dimensional array is indexed with nothing but `false`, `:rest` or `:~`, such as `Cumo::DFloat.cast(5.0)[false]` (PR #615)
* Fix the cuDNN algorithm caches and the counters that deferred host reads and index fills wait on, which two Ractors could update at once. They now take a lock or advance atomically (PR #613)
* Fix two Ractors calling `rand` or `rand_norm` at the same time drawing the same numbers. A single thread draws what it drew before, so `srand` still reproduces a sequence (PR #612)
* Fix wrong results, an illegal memory access, or a process stuck at full GPU load when two Ractors call cuSOLVER at once, as `Cumo::Linalg.svdvals` and `eigvals` do. Each thread keeps its own workspace and frees it when it ends (PR #611)
* Fix `Cumo::Linalg.expm` of a triangular matrix whose elements off the diagonal are far larger than those on it answering 1 on the diagonal. The diagonal and the first off-diagonal are now reset to their exact values after each squaring, as scipy does (PR #609)
* Fix `Cumo::Linalg.expm` raising `FloatDomainError: Infinity` for a finite matrix whose 1-norm overflows. It still refuses such a matrix, and now says that its 1-norm overflowed (PR #603)
* Fix `Cumo::Linalg.lu` and `matrix_power(a, 0)` raising `NoMethodError` for a Bit matrix. `P` and the identity are Bit matrices (PR #602)
* Fix `Cumo::Linalg.lu` raising `ShapeError` for an empty matrix. It answers `P`, `L` and `U` of m x m, m x 0 and 0 x n, the shapes a nonempty matrix gets. numo-linalg-alt raises here (PR #601)

Changes:

* The first elementwise call on a type loads the kernels of one family rather than every elementwise kernel of the type. The families are arithmetic, common math functions, rare math functions, comparisons, stores from other types, and random numbers with polynomials. A first SFloat add takes 28 MB of host memory where it took 86 MB (PR #610)
* `require "cumo"` no longer loads NVRTC. It is loaded from the CUDA that cumo was built against the first time `ElementwiseKernel`, `ReductionKernel` or `RawKernel` builds a kernel, which takes about 34 MB off the RSS after `require` (PR #607, PR #606)
* `Cumo::Linalg.norm` of ord 1, -1, Infinity and -Infinity takes the magnitudes as it reduces rather than through `abs`, which makes it about 2.4 times faster on a 4096 x 4096 DFloat (PR #605)
* `Cumo::Linalg.norm` of ord 2, -2 and `"nuc"` over stacked matrices of up to 32 rows and columns computes them in one batched call, about 7 times faster for 1000 DFloat matrices of 8 x 8. A stacked matrix that holds NaN or Infinity answers NaN, as the matrices past 32 do (PR #604)
* `Cumo::Linalg.expm` of a small matrix reads its three norms in one wait, which makes it about 3% faster on a 64 x 64 DFloat (PR #600)
* The factorizations in `Cumo::Linalg` free their column-major copies once used, so a small call reuses memory the GPU has touched: `lu_solve` of a 256 x 256 SFloat is about 8% faster (PR #599)
* `repeat` builds its index in one Array: `repeat(2)` of a million elements is 3.4 times faster, and `repeat` with an Array of counts 2.2 times. The development setup checks `lib` with rubocop-performance (PR #598, PR #597)
* `Cumo::Linalg.eig` and `svd` give cuSOLVER pinned host memory to work in, kept for the process up to 256 MiB: `eig` of a 4096 x 4096 SFloat is about 8% faster, and `svd` of an 8192 x 2048 SFloat about 5% (PR #596)
* `Cumo::Linalg.expm` frees its temporary matrices as it goes rather than leaving about 40 a call to the garbage collector, which makes it about 15% faster on a 1024 x 1024 SFloat of large norm (PR #595)
* The API docs show the parameters of overloaded methods such as `cast`, `store_binary` and `layer_norm`, where YARD warned 1,419 times (PR #608)

# 0.12.0 (2026/10/04)

Fixes:

* Fix a stream left current in a thread that ended never being destroyed. Neither `Stream#destroy` nor the finalizer could free it, so about 0.5 MiB of device memory stayed behind per such stream, and under M:N threads the next Ruby thread on the same native thread inherited it. The current stream now lives on the Ruby `Thread`, which adds about 2% to the fixed cost of a launch (PR #593)
* Fix a device memory leak each time a thread that used cuBLAS, cuSOLVER or cuDNN ends: 64 MiB per thread for cuBLAS, 32 MiB more for cuSOLVER and about 8 MiB for cuDNN. An ending thread now leaves its handles to the next one, so device memory stays at what the most threads alive at once needed (PR #591)
* Fix `x.inplace.cumsum` and `cumprod` answering a new array and leaving `x` as it was, which they did since 0.10.0 (PR #582)

Changes:

* Add `Cumo::Linalg`, the functions of `Numo::Linalg` from numo-linalg-alt 0.10.1 on cuSOLVER and cuBLAS, with the same names, arguments, return values and errors: `blas_char`, `dot`, `matmul`, `matrix_power`, `solve`, `inv`, `det`, `slogdet`, `lu`, `lu_fact`, `lu_solve`, `lu_inv`, `cholesky`, `cho_fact`, `cho_solve`, `cho_inv`, `ldl`, `qr`, `eig`, `eigvals`, `eigh`, `eigvalsh`, `svd`, `svdvals`, `pinv`, `lstsq`, `matrix_rank`, `orth`, `null_space`, `norm`, `cond` and `expm`. Load it with `require "cumo/linalg"`. Cumo builds it when the toolkit has cuSOLVER's 64-bit API, and `Cumo::CUDA::Cusolver.available?` says whether it did. `eig` and `eigvals` need `cusolverDnXgeev`, which CUDA 11 does not have, and `ldl` of a Hermitian complex matrix needs `cusolverDnXhetrf`, which CUDA 11 and 12 do not have. Where it differs from numo-linalg-alt on purpose, as in `expm`, `norm` and `cond`, the README says how (PR #594, PR #592, PR #589, PR #588, PR #587, PR #586, PR #584, PR #581, PR #580, PR #577, PR #576, PR #575, PR #574, PR #573, PR #572, PR #571, PR #570, PR #569, PR #568, PR #567)
* `require "cumo"` sets `CUDA_MODULE_LOADING` to `LAZY` unless it is set already, as PyTorch does. Drivers before 535 otherwise load every kernel module when CUDA starts, which adds about 2.2 GB of RSS. Child processes inherit the setting (PR #590)
* `triu`, `tril`, `triu!` and `tril!` clear the triangle of a contiguous array with an Integer `k` in one kernel rather than through an index array: `triu` of a 16 x 16 DFloat takes 0.006 ms where it took 0.49 (PR #585)
* The first kernel of a type costs less host memory. Each type builds separate modules for its reductions, their nan-aware forms and `mulsum` against another type, so DFloat adds 88 MB of RSS for elementwise work and 137 MB once it reduces, where its first kernel of any kind added 181 MB. Every fatbin image is compressed, which takes `cumo.so` from 120 MB to 112 MB (PR #583)
* The API docs show the NArray methods defined in C, such as `shape` and `NArray.zeros`, and keep the docstrings of the typed-class methods. `.yardopts` keeps the build-time code generators out of the docs, and the gemspec names rubydoc.info as the documentation (PR #579, PR #578)
* The gem no longer ships the test suite, `bench/` and the files for working on cumo (PR #566)

# 0.11.0 (2026/09/27)

Breaking changes:

* `sort`, `sort_index`, `cumsum` and `cumprod` raise `ArgumentError` on `keepdims:`, which they accepted and ignored, since they keep the shape of their input. They take `axis:` and `nan:`, and `nan:` stays on every type as it does for `sum` and `median`. Numo still accepts `keepdims:` here without a word (PR #552)
* `reverse` raises `ArgumentError` on `keepdims:` and `nan:`, which it accepted and ignored, and takes `axis:` only. Numo still accepts both without a word (PR #551)

Fixes:

* Fix a store from an overlapping part of the same array, such as `a[0...-k] = a[k..]`, writing wrong values, since threads read elements other threads had already overwritten. With 10 million SFloat elements and a shift of 1024 every run was wrong, on every path and every dtype. The source is now copied first when it shares an element with the destination, which gives numpy's answer (PR #553, PR #542)
* Fix `ElementwiseKernel` and `ReductionKernel` racing when an input shares memory with an output but is not read element for element, such as a contiguous input shifted against its output. Such an input is copied first (PR #535)
* Fix a leak of the new shape when `expand_dims` cannot allocate its strides (PR #563)

Changes:

* `cumsum` and `cumprod` down axis 0, or along a transposed view, gather and scatter their buffer through a shared-memory tile: on a 2048 x 2048 SFloat, `a.cumsum(axis: 0)` spends 133 us on the GPU where it spent 315, and the gather for `a.transpose.cumsum(axis: 1)` takes 51 us where it took 154 (PR #565)
* An elementwise op on a view built on an index array gathers it into a buffer a typed element at a time rather than with a memcpy of a run-time size: `a[idx, true] + 1` on a 512 x 512 SFloat spends 2.75 us in the gather where it spent 5.2 (PR #564)
* Say in the API docs of `MemoryPool.used_bytes` and `total_bytes` what each counts and when, and in the README that `used_bytes` waits for the garbage collector where CuPy's `used_bytes()` and PyTorch's `memory_allocated()` do not (PR #562)
* `ElementwiseKernel` and `ReductionKernel` accept `Cumo::HFloat` and `Cumo::BFloat` as `float16` and `bfloat16`, CUDA's `__half` and `__nv_bfloat16`. A Ruby number handed to one is rounded on the host the way `Cumo::HFloat[x]` and `Cumo::BFloat[x]` round it (PR #561)
* CI builds against CUDA 13.4.1 and 12.9.2 where it built against 13.2.1, and keeps 12.8.1 (PR #560)
* `concatenate`, and `hstack`, `vstack` and `dstack` through it, write every part in one kernel launch when every part is a contiguous array of the result's class, and no longer fill the result with zeros first: `hstack` of six SFloat parts of 1500 x 64 takes 5.2 us where it took 18.3 (PR #559)
* Elementwise ops, bias adds and math functions such as `gelu` move 16 bytes of each operand a thread when the last axis is contiguous in every operand: at 1500 x 384 and 1500 x 1536 SFloat, an add takes 4.18 us where it took 5.67, a bias add 15.1 where it took 27.4, and `gelu` 16.7 where it took 23.7. An HFloat add is 2.3 times faster and an Int8 add 3.6 times. Integer `div`, `mod` and `reciprocal`, and DComplex, keep the old loop (PR #558)
* Say in the README and in comments why one spelling is faster than another rather than the timings of one GPU, which read as wrong on another card (PR #557, PR #556)
* `layer_norm` and `rms_norm` hold a row in registers when it divides into sixteen-byte vectors and fits in eight of them a thread, and read it once: `layer_norm` over 1500 x 384 takes 6.7 us where it took 18.5. `layer_norm` takes the variance about the mean in a second pass, which is also more accurate, and a row whose sum overflows near the top of the range stays finite (PR #555)
* `softmax` holds a row of up to 16 elements a thread in registers and reads it once: 1500 x 1500 takes 18.8 us where it took 34.4. SFloat and DFloat answers move by a few ulp, and HFloat and BFloat come closer to the reference, since `exp` is no longer rounded to half precision before the scale (PR #554)
* `sort`, `sort_index`, `cumsum`, `cumprod` and `reverse` accept an empty array and answer an empty array of the same shape, where they raised. A missing axis still raises `DimensionError` (PR #550, PR #549)
* A copy that the wide byte copy cannot take, as reductions, `argmax` and `sort` make of a non-contiguous input, goes a typed element at a time: `argmax` over a column slice runs 1.9 times faster and a copy of a column slice 1.3 times (PR #548)
* A kernel over a view of 2 to 4 dimensions whose offsets fit an int32 does its address arithmetic in 32 bits: a store with a cast, `abs` or `clip` on such a view runs 1.17 to 1.32 times faster (PR #547)
* A DFloat `logseq` of base 10 or 2 calls `exp10` or `exp2` rather than `pow`: 200,000 elements take 20 us where they took 84 (PR #546)
* The rank switch of every generated kernel launcher comes from one helper in the kernel generator, and the generated sources are token for token what they were (PR #545)
* `logseq` writes a strided, index or transposed view in one launch rather than one per row: a 6250 x 32 DFloat view takes 87 us where it took 14 ms (PR #544)
* A reduction along a last axis of 16 elements or fewer gives a row that spans more than one 32-byte sector two threads: `Cumo::SFloat.ones(1536, 64)[true, 0...16].sum(axis: 1)` takes 2.18 us where it took 4.20, and `max`, `mean`, `mulsum` and `argmax` over short rows run 1.2 to 1.8 times faster (PR #543)
* A store between views of the same type moves 16, 8, 4 or 2 bytes a thread over a run contiguous and aligned on both sides, through one set of kernels the copy behind `dup` shares: the store of an im2col unfold runs about 2 times faster (PR #541)
* `cumsum` and `cumprod` no longer wait for the GPU. A 1-D scan shorter than 8192 elements ran on the host after a device synchronize, and every other shape waited for the stream to drain: `x = a * 1; x.cumsum + 1` takes about 9 us where it took 0.3 to 0.8 ms (PR #540)
* `rand`, `rand_norm` and `seq` write a view built on an index array directly rather than through a buffer copied out and back, and so do `real=` and `imag=`: `rand` into a `[6250, 1024][true, idx64]` SFloat view takes 12.7 us where it took 80.7. An axis of length one merges with its neighbour, so a `[N, 1]` column runs what a flat array runs. A seed draws the same values as before (PR #539)
* `ElementwiseKernel` and `ReductionKernel` read a reversed or stepped view, or a frozen array, where it is rather than copying it on every call, and `ReductionKernel` reads a transposed view the same way: a reduction along the first axis of a transposed 4000 by 4000 array no longer pays a copy that took longer than the reduction. An `ElementwiseKernel` input that is transposed is still copied, in tiles, which beats reading it across rows (PR #538, PR #535)
* `ReductionKernel` over a leading axis gives a block up to 32 outputs that lie end to end, so a warp reads neighbouring outputs: a sum over axis 0 of a [4000, 4000] SFloat takes 0.169 ms where it took 0.413, what Cumo's own `sum` takes (PR #537)
* `ElementwiseKernel` and `ReductionKernel` walk neighbouring dimensions that every array lays out end to end as one: a `ReductionKernel` sum over everything of a [160, 100, 1000] SFloat takes 0.162 ms where it took 0.193 (PR #536)
* Fix a stream test that failed about once in a thousand runs, since its fill on a non-blocking stream was not ordered before its launch on the null stream (PR #534)
* Say in the README where `CUMO_ALLOW_TF32` pays and where it does not: it speeds up matrix products and convolutions, buys nothing where reading the weights takes the time, and its rounding can push a training step past a tolerance single precision meets (PR #533)
* A number stored with `a[...] = x`, `a[] = x` or `store(x)` goes through `fill`, one kernel launch with nothing reserved, where it filled a 0-dimensional array first. `fill` writes a view built on an index array or a mask directly rather than through a copy of the whole view (PR #532)

# 0.10.0 (2026/09/22)

Breaking changes:

* `CUMO_COMPATIBLE_MODE`, `CUMO_SHOW_WARNING`, `CUMO_SHOW_WARNING_ONCE` and `CUMO_MEMORY_POOL` read `off`, `false` and `no` as a no, in any case, where anything but `OFF`, `0` and `NO` used to turn the flag on without a word. A value they do not recognise keeps the flag's default and warns, and an empty value reads as unset (PR #514)
* An empty array keeps its shape through everything that goes through ndloop: `Cumo::Int32.new(0, 3).copy` and `(a + 1)` answer `[0, 3]` where they answered `[0, 0]`. `to_a` nests down to the first zero and no further, the way numpy's `tolist` does, so `(3, 0)` is `[[], [], []]` and `(0, 3, 4)` is `[]` (PR #513)
* `Marshal.dump` of a subclass of `Cumo::RObject` writes its objects, where it wrote the raw addresses the buffer holds. Data the old dump wrote for such a subclass no longer loads, and what it held was addresses from a process that has since exited (PR #509)

Fixes:

* Fix `all?(axis: [])` answering a zero-dimensional `Cumo::Bit`, which is truthy whatever it holds, for an array it is false for. Whether an axis was named is now read off the reduction rather than off the list (PR #512)
* Fix `all?`, `any?` and `none?` answering a zero-dimensional `Cumo::Bit` when a default keyword such as `axis: nil` or `keepdims: false` is written out, so `Cumo::Bit[1, 1, 0].all?(axis: nil)` read as true (PR #510)
* Fix an axis reduction of an empty `Cumo::Bit` answering an empty array: `Cumo::Bit.new(0, 3).all?(axis: 0)` answers `[1, 1, 1]` and `count_true(axis: 0)` answers `[0, 0, 0]` (PR #508)
* Fix the five `Cumo::Bit` reductions answering false, or an Integer, for an empty array before reading their arguments. `Cumo::Bit[].all?` is true and `any?` false, as Ruby's are, `count_true` answers a `UInt64`, and an axis that is not there raises `DimensionError` (PR #507)
* Fix `CastError` for a subclass of a dtype, which broke `store`, arithmetic and the reductions, and put an element of one into an RObject array as one object repeated (PR #506)
* Fix `Device#with` running its block on the device it was already on, whichever device it was given (PR #499)
* Fix `reshape` writing the new shape over whatever the receiver's `dup` answered, which could leave an array claiming a size its buffer cannot hold. The answer `dup` gives has to be the same class, own its data and not be frozen (PR #494)
* Fix `gemm` walking a copy of a non-contiguous operand with the original's dimensions when `dup` answered something else (PR #493)
* Fix `marshal_dump` and `to_binary` handing out memory past the end of the array when a view's `dup` answered another shape, class or layout (PR #492)
* Fix `median` and `sort` ignoring the axes a view marked with `:sum`, so `f[:sum, true].median` answered the whole array. `median` keeps its receiver rather than standing its copy in its place, and no longer copies an operand it only reads, so the pool holds less afterwards (PR #489, PR #488, PR #487)
* Fix `Cumo::Bit#copy` answering its own receiver when the receiver is inplace, which let a write to the copy reach the original and gave every reduction that copies an index-backed view first the wrong rows (PR #486)
* Fix the interpreter abort when `all?` or `any?` reduces a `[:sum, true]` view (PR #485)

Changes:

* `compile_with_cache` answers the same module for the same source, options and device for the rest of the process, so it can be called wherever the kernel is launched: a repeated call costs 0.0009 ms where it read the cubin back and loaded a new module for 0.033 ms, nine times the launch itself. A module nobody holds any more is unloaded when Ruby collects it, and `Cumo::CUDA::Compiler.clear_modules` makes the next call read the disk cache or compile again (PR #531)
* The ports of the CuPy examples live in `examples/`, one Ruby file per original, with `backend.rb` running the CPU side on Numo and the GPU side on Cumo under `GPU=1`. The gem leaves them out (PR #530)
* Drop a dead first definition of `Compiler#save_cache` that `ruby -W` warned about (PR #529)
* Reading a result back from the device copies the range it needs into pinned host memory rather than reading managed memory in place, which faulted the page over and back once per read where a small block shares its page with others: `Float(r.sum)` takes 0.012 ms where it took 0.885, `to_a` of eight elements 0.016 ms where it took 0.97, and `to_binary` of 8 MB 2.3 ms where it took 7.6. `to_a`, `each`, `each_with_index`, `map_with_index`, `inspect`, `format`, `extract_cpu`, `aref_cpu`, `to_binary` and the RObject marshal all take the copy, and a block that writes the array it is walking still sees what it wrote (PR #528)
* `rand` and `rand_norm` fill an array whose last axis has length one in one kernel launch rather than one per row: a `[1048576, 1]` column takes 0.018 ms where it took 1799. A seed produces the same values as before whatever the layout (PR #527)
* A module answers a template kernel such as `kernel<float>` by its name expression: `NVRTCProgram.new` and `compile_with_cache` take `name_expressions:`, the mangled names are cached beside the cubin, and `Module#get_function` looks an expression up before asking the driver. Arrays of structs are arrays whose trailing axes are the fields, and a struct by value is a packed String. The cubin cache had been writing empty files where `/tmp` and the cache directory are different file systems, so every `compile_with_cache` compiled again; it now writes next to its place (PR #526)
* Add `Cumo::CUDA::PinnedMemory`, a page-locked host buffer read and written as bytes, and `NArray#set` and `NArray#get`, which copy through it asynchronously on the current stream or on `stream:` the way `cupy.ndarray.set` and `get` do. A copy in flight keeps both ends until it is done (PR #525)
* Add `Cumo::CUDA::Stream` and `Cumo::CUDA::Event`, after `cupy.cuda`: `Stream.new`, `with`, `use`, `synchronize`, `record`, `wait_event`, `Stream.null`, `Stream.current`, `Event.new`, `record`, `synchronize`, `done?` and `Cumo::CUDA.get_elapsed_time`, and `Function#launch` takes `stream:`. `Stream#with` orders the block after what the previous stream had queued and waits for the stream on the way out (PR #524)
* Every kernel, copy, cuBLAS and cuDNN call, thrust and CUB call goes to the current stream of the thread, which is the null stream until a `Stream` is used, so a stream a caller picks reaches all of it. `Runtime.cudaStreamCreateWithFlags`, `cudaStreamDestroy`, `cudaStreamSynchronize` and `current_stream=` are bound (PR #523)
* Add `Runtime.cudaDeviceCanAccessPeer` and `Device#can_access_peer?`. A CUDA error raised for a device that is not there no longer stays as the runtime's last error for the next kernel launch to read as its own (PR #521)
* The CI ccache ceiling is 2 GB, since one build no longer fit in 1 GB and the CUDA 12 jobs compiled again what had been evicted (PR #522)
* Add `Cumo::CUDA::ReductionKernel`, a reduction written as a map, a reduce and a post expression with an identity, called with `axis:` and `keepdims:`, after CuPy's. This is the last half of #106 (PR #520)
* Add `Cumo::CUDA::ElementwiseKernel`, a kernel written as one expression over a parameter list, with one-letter types resolved from the arguments and broadcasting, compiled once per set of types, after CuPy's. Bit, half precision and complex arguments are refused for now (PR #519)
* A kernel compiled with NVRTC can be launched: `Module#get_function` answers a `Cumo::CUDA::Function` whose `launch` takes the arguments, the grid, the block and the dynamic shared memory. An NArray hands over its device pointer, an Integer goes as a `long long`, a Float as a `double`, and a String as its bytes. On CUDA 12.4 or later the count and the sizes of the arguments are checked against the kernel before the launch (PR #518, PR #500)
* `CUMO_ALLOW_TF32` puts single precision `gemm` on the tensor cores as well as convolutions: a `[4096, 4096]` SFloat gemm goes from 17.8 to 28.4 TFLOP/s, and its answer moves from 4e-07 to 3e-04 of a double precision reference. Off, which is the default, answers bit for bit what it did. The flag is read in `cumo.c` as `Cumo.allow_tf32?` rather than in `cudnn.c`, so a build without cuDNN has it too (PR #517, PR #516)
* Every dtype's `gemm` goes through `cublasGemmStridedBatchedEx`, the entry point that can name a compute type. The answers are the same bytes, and no change in speed could be told apart from the noise (PR #515)
* `all?`, `any?` and `none?` on an empty `Cumo::Bit` with no axis named answer the identity without reserving anything or waiting on the device: 0.045 us a call where it took 12.3 and 512 bytes (PR #511)
* `sort_index`, and `sort` and `median` over a view, address by rank rather than through the run-time accessor: `sort_index` over a 4096 by 1024 SFloat takes 2.2 ms where it took 5.6, and an inplace `sort` over a column slice 2.0 ms where it took 6.5 (PR #505)
* `cumsum` and `cumprod` along an axis send every row to one scan keyed on its row rather than starting a scan per row, and a view no single stride reaches is gathered by a kernel that addresses by rank: over a `[512, 2048]` SFloat a column slice takes 25.7 us where 0.9.0 took 50.7, and a transposed view 45.2 us where it took 308.3. A reversed view is read through its stride and costs what a flat one does (PR #504, PR #503, PR #498, PR #496)
* The default cuDNN workspace ceiling is 128 MB rather than 8 MB, which reaches the faster convolution algorithms: the twenty convolutions of a ResNet-18 forward pass at batch 16 take 5.23 ms where they took 9.80, and a half precision convolution reaches its tensor core algorithms. The search reserves the whole ceiling while it runs, so the peak grows with it and goes back to the pool afterwards (PR #502)
* A single precision convolution stays off the tensor cores unless `CUMO_ALLOW_TF32` says yes, where cuDNN's default let the algorithm search move it there and round the operands to a 10 bit significand (PR #501)
* Say in the README that `contiguous?` answers true for a view whose length-one axis Numo counts as breaking contiguity, that copying a transposed operand beats handing it to cuBLAS as it is for most shapes, what the memory numbers of the pool and of `nvidia-smi` mean, where a bfloat16 integer index goes past 256, and that `quantize_symmetric` breaks ties away from zero where numpy and torch round to even (PR #497, PR #495, PR #491, PR #484)
* Say what routing `silu` through `sigmoid` would change, rather than a fraction that no dtype matches (PR #483)
* Add `Cumo::NMath.sigmoid`, which keeps a value where `1 / (1 + exp(-x))` written out gives out: single reaches zero at -104 rather than -89, double at -745 rather than -710 (PR #482)
* Add `Cumo::NMath.softplus`, which does not overflow where `log(1 + exp(x))` written out does, and answers `x` to the last bit past 11.09 in half and 88.7 in single (PR #481)

# 0.9.0 (2026/09/19)

Breaking changes:

* An integer array divided by a zero Ruby number raises `ZeroDivisionError` before the kernel runs rather than after it, so `a.inplace / 0` leaves `a` alone where it wrote over it first. The divisor was on the host all along, so the flag the device raised and the `cudaDeviceSynchronize` that read it back are gone: `Cumo::Int32.new(1, 768)` costs 2.34us for `a / 2` where it cost 9.27, and 2.20 for `a % 2` where it cost 7.88. `2 / a` and an array by an array keep the flag, the divisor really being on the device there (PR #466)

Fixes:

* Fix `mulsum` reducing everything where the receiver is a view that marked its axes with `:sum`, `:reduce` or `:+` and the operands have different dtypes. The marking lives on the array the method is asked of, and `mulsum` answers another class by putting a different array in the receiver's place, so `Cumo::Int8.new(4, 6)[:sum, true].mulsum(a_float)` answered a scalar where the same call with matching dtypes answers a row of six. numo answers the same wrong thing (PR #480)
* Fix an elementwise operation whose inplace receiver shares memory with an operand that walks it differently, `a.inplace + a.transpose` answering something new on every run: the element a thread reads is one another thread is writing, and nothing orders the two on a device. An operand sitting exactly where the output does is left alone, which is the common `a.inplace + a` (PR #473)
* Fix `to_binary` handing out whatever lay past the end of a `Cumo::Bit` array whose size is not a multiple of eight. `Cumo::Bit.new(24).fill(1)[0..3].to_binary` answered `[255]` where four bits belong to it, and a view copied first answered the memory pool's contents, so the same expression could answer differently from one run to the next. `marshal_dump` goes through here too (PR #471)
* Fix an inplace view built from an index array reducing from the wrong rows. The copy that makes such a view contiguous carried `CUMO_NDF_INPLACE`, so for an inplace receiver it answered self and the reduction walked the index-backed view it meant to have copied. `median` and `max_index` answered their own wrong rows the same way, and inplace survives an operation, so `(v.inplace * 2).sum(axis: 2)` reached it too (PR #461)
* Hold `layer_norm`, `rms_norm` and `softmax` to the same checks. `softmax` measured the result by its element count where the other two compare the shape, so an `allocate` that reshaped either side to the same count left every check true: reshaping the result answered the right values under the wrong shape, and reshaping the receiver normalized along the wrong axis (PR #459)

Changes:

* Add `rms_norm`, which normalizes a row in one kernel rather than the six it is written out of. This is `layer_norm` without the centring, the layer Llama and the models after it normalize with, so it takes no beta. On SFloat `[1, 768]` it goes from 14.2 to 2.9us and `[4096, 768]` from 122.5 to 38.5. No shape is slower (PR #458)
* Add `silu` to `Cumo::NMath`, which takes one kernel rather than the five it is written out of: 768 elements go from 13.4 to 3.6us. It follows `torch.nn.functional.silu`, answering within one unit in the last place of the true value at the nine double points measured, and matching it at the edges (PR #460)
* Add `quantize_symmetric`, which quantizes a row to `Cumo::Int8` in one kernel rather than the six it is written out of and hands the scale back. A launch costs about two microseconds whatever it is handed, so a short row pays for those rather than for its bytes (PR #476)
* Speed up `mulsum`. Operands of different dtypes are read where they already are and converted one element at a time rather than cast into an array of the wider type first, so `SFloat#mulsum(Int8)` at `[4096, 4096]` goes from 384 to 53us. A broadcast operand no longer falls off the fast path, `1000x12x64` against `1000x12x1` over axis 0 going from 13.5 to 4.9us, and the thread layout takes the shorter step of the two operands rather than the first one's, so `DFloat[64,1].mulsum(DFloat[64,1024], axis: 1)` goes from 16.26 to 5.68 whichever order it is written in (PR #479, PR #477, PR #475)
* Fix every allocation slowing down as the memory pool fragments, the arena having been rebuilt whenever an allocation emptied a bin. GPT-2 124M generating 256 tokens goes from 11.9 to 3.2 seconds in fp16, where the pool ends up with 4035 free chunks against fp32's 71 (PR #474)
* Range check an NArray index on the device rather than copying the indices to the host and back. `Cumo::SFloat.new(50257, 768)`, `a[idx, true]`: 4096 indices go from 58.2 to 22.2us and 64 from 20.8 to 13.8. Nothing reads managed memory from the host on that path any more, which is what breaks under Ractor (sonots/cumo#180) (PR #470)
* Copy a transposed view through the shared-memory tile the typed store has used since 0.7.0. `Cumo::SFloat.new(4096, 1024)`: `a.transpose.copy` goes from 338 to 97us, level with `a.transpose.dup` at 102, and `a.transpose.max_index(axis: 1)` from 362 to 107. Every reduction that needs a contiguous operand goes through this copy (PR #468)
* Reduce a view built from an index array without staging it in a buffer first. Copying a `[6250, 64]` view of a `[100000, 64]` array goes from 13.9 to 7.2us and reducing it from 25.1 to 18.3 (PR #462)
* Let `store_binary` reach a view it could only read back from. `to_binary` reads any view, so `v.store_binary(v.to_binary)` raised for the same `v` that had just produced the string. A view the bytes cannot move into directly now takes them through an array of its own class and shape (PR #472)
* Answer `respond_to?` for the methods `Cumo::NMath` dispatches. Every one of them arrives through `method_missing`, so `respond_to?` answered false for `sqrt` and `exp` alike, which code that checks for a feature before calling it reads as absence (PR #463)
* Take one Ruby method dispatch out of every ndloop call, the argument list always being a plain Array where `rb_obj_dup` took the general path: about 800 fewer retired instructions per operation, 3.4% of the 23,200 an operation takes (PR #465)
* Tell which array a type check rejected and what it wanted. It said "invalid NArray type (class)", naming neither, so two checks side by side read exactly alike; it now says "gamma must be Cumo::SFloat, not Cumo::HFloat" (PR #478)
* Say in the README that `reshape` answers a copy where slicing answers a view, priced across four shapes: on a GPU it is an allocation and a copy kernel every call, 58.1us and 12MB for a `4096x768` SFloat against 0.22us and nothing for `reshape!` (PR #457)
* Show the changelog, source and issue links on the gem page, and require multi-factor authentication to push the gem (PR #456)
* Share one body between the half and bfloat16 macros so a fix reaches both, 399 duplicated lines where it would have reached one. The compiled code is unchanged: the device SASS is identical (PR #464)
* Keep the index-array test in one place so copy and store cannot drift apart, 172 generated copies of it becoming one (PR #467)
* Drop the `Cumo::NMath::DISPATCH` rows no argument can reach. A bare Ruby numeric takes an NArray row, so the `Integer`, `Float` and `Complex` ones were never read: 944 calls over 16 kinds of argument reached them zero times (PR #469)

# 0.8.0 (2026/09/16)

Breaking changes:

* `sort` and `sort_index` with `nan: true` put every NaN last. The host comparator they used answered -1 for a NaN against anything, so the partition carried elements other than the NaN to the wrong side: of 4156 cases over lengths 5 to 129, 2121 came back with the numbers out of order. `nan:` no longer changes the answer, and 1M DFloat costs 0.405 ms rather than 73.0 (PR #447)
* `conv` and `conv_transpose` refuse a bias that is not one value per output channel. A bias of length 1 was broadcast over every channel and answered as if it had been right, and a bias of two dimensions passed whenever its size fitted (PR #443)
* `var` and `stddev` answer NaN for a row holding an infinity, where the answer turned on where the infinity sat and how long the row was (PR #430)

Fixes:

* Fix every `dot` after `Cumo::CUDA::Runtime.cudaSetDevice` raising `CUBLAS_STATUS_EXECUTION_FAILED` for the life of the process. Cumo took a context of its own when it loaded, and `cudaSetDevice` binds the device's primary one, so the event inside the cuBLAS handle was left in a context nothing ran in (PR #451)
* Fix the device memory a rejected kernel launch left in the pool, `rb_raise` leaving by longjmp past the free below it. A sort lost 24MB and a convolution given a bias of the wrong class 5MB, every time; reductions, `softmax`, `layer_norm`, `Cumo::Bit#count`, `where`, `poly` and a store from a Ruby Array lost theirs the same way (PR #439, PR #438, PR #437, PR #436, PR #434, PR #433, PR #432, PR #431)
* Fix two cuDNN descriptor leaks, one where `batch_norm` raises after building its descriptors and one where a convolution finds no algorithm inside `CUMO_CUDNN_MAX_WORKSPACE_SIZE` (PR #441, PR #440)
* Fix a `std::bad_alloc` from the convolution algorithm cache killing the process, `cudnn_impl.cpp` being one `extern "C"` block with no handler in it (PR #444)
* Fix the nine cuDNN methods and `layer_norm` reading the wrong memory when `dup` answers a different class, a different shape or a non-contiguous view; `conv` took a reversed view and read past it (PR #425)
* Fix the spelling of "propagate" and "position" in the `nan:` documentation on `sort`, `sort_index`, `median`, `argmin`, `argmax`, `min_index` and `max_index` (PR #446)

Changes:

* Add `Cumo::BFloat`, the bfloat16 dtype, aliased `Cumo::BFloat16`. It keeps a float's exponent and gives up mantissa bits for it, so it holds the magnitudes a `Cumo::HFloat` overflows on, which is how published weights are written. Everything the dtype has is generated: the four operations, the comparisons, the reductions, `Cumo::NMath`, `sort`, `rand`, `dot` through cuBLAS and the cuDNN methods, both with a float compute type. `BFloat` and `HFloat` promote to `SFloat` when they meet, neither format containing the other. The accelerated paths want compute capability 8.0 (PR #455, PR #453, PR #452, PR #450)
* Add `layer_norm`, which normalizes a row in one kernel rather than the nine it is written out of, and `softmax`, which takes one rather than five. On SFloat `[1, 768]` the first goes from 19.9 to 2.9us and the second from 11.0 to 2.2, and `[4096, 768]` from 198.3 to 31.4 and 109.6 to 31.6. No shape is slower (PR #428, PR #426, PR #424, PR #423)
* Add `gelu` and `gelu_tanh` to `Cumo::NMath`. Two of them because there are two: `gelu` is the error function form PyTorch answers by default, and `gelu_tanh` the approximation GPT-2 and the models after it were trained with. They differ by 4.1e-4 at most, too little to tell apart by eye and far too much to swap under trained weights (PR #427)
* Take one reciprocal instead of two divides in the moments accumulator, a double divide being what this class of card charges most for; `var` goes from 172.7 to 106.5us in DFloat and `layer_norm` from 179.6 to 138.0 (PR #429)
* Store a Ruby Array into a strided or indexed view through one buffer held by the loop rather than one a row, a row having cost 2.53 times what the same payload written contiguously does and now costing 1.04 (PR #445)
* Stop `Cumo::RObject#poly` stopping the whole device once per element. It runs with `CUMO_NO_LOOP`, so ndloop calls its iterator once an element, and there is nothing left there to wait for (PR #435)
* Say once what `conv` and `conv_transpose` had each grown a copy of, the run struct and the bias block, and build the bias descriptor from a shape rather than lending the narray one (PR #442)
* Declare the gem's license as MIT. RubyGems reads the gemspec, which said BSD-3-Clause while the `LICENSE.txt` inside the same gem has carried the MIT text from the start (PR #448)
* Skip the CUDA build matrix for a README, license or benchmark edit no build step opens, and give ccache a ceiling one build fits in (PR #454, PR #449)

# 0.7.0 (2026/09/13)

Breaking changes:

* `cumo_narray_data_t` no longer carries `owned` and `cumo_narray_t` no longer carries `elmsz`. Both ship in `narray.h`, so an extension compiled against 0.6.0 has to be rebuilt. `NArray#free` also refuses a frozen array, as the other release paths already did (PR #421)
* `gemm` raises `RangeError` for the sizes cuBLAS takes as `int`, where they wrapped and the call read outside its operands (PR #399)
* Taking a pointer refuses an `allocate` that leaves the array without a buffer, or hands back one already holding data, and `to_binary` measures the array by its type rather than by the `ELEMENT_BYTE_SIZE` its class names (PR #393, PR #392)
* `store_binary` refuses a non-contiguous view, and a `Cumo::Bit` view that does not begin and end on a byte. It copies the string it is given, so `NArray#free` answers true after a frozen one where it answered false (PR #390, PR #389)
* `Cumo::Int8.upcast(Cumo::UInt8)` answers `Cumo::Int16` where it answered `Cumo::Int8`, and `Cumo::Bit.upcast(Cumo::RObject)` answers rather than `nil`, the tables having been built before the classes they name existed (PR #378)

Fixes:

* Fix a view constructor that raises partway leaving `stridx` unreadable for the free hook, and leaking the index array it had just built (PR #407)
* Fix `Cumo::Bit#each`, `map` and `map_with_index` reading what the block queued before the device had run it, 7 of the 18 dtype and method pairs having answered differently from numo (PR #401)
* Fix `gemm` reading and writing far outside its operands when a matrix holds more than 2**31 elements, the batch strides reaching cuBLAS as `int` where cuBLAS takes `long long int` (PR #399)
* Fix `median(nan: true)` answering with a number when a NaN is present, the host quicksort it used leaving NaN unordered (PR #398)
* Fix `where`, `where2` and a masked `aref` writing past the index array they sized, `allocate` being free to resize it between the count and the walk (PR #397)
* Fix `Cumo::Bit#each_with_index` writing in front of the counter array on a zero-dimensional array, which ordinary code reaches since indexing a Bit answers a zero-dimensional Bit (PR #396)
* Fix the segfaults an `allocate` that takes no buffer, reshapes the array, or claims its own element size leaves behind, and `to_binary` handing back a 16KB String from a 32 byte allocation (PR #393, PR #392)
* Fix `store_binary` writing at the start of the base rather than through the view, and pointing the array at a frozen String's bytes, which a compaction moves out from under it (PR #390, PR #389)
* Fix storing a Ruby Array of sub-narrays: the rows came back as the first one repeated, a row short in an outer axis copied past its own end, and a row with no elements stored the loop's flag as a value, 8.5us a row down to 1.6 (PR #384, PR #383, PR #382)
* Fix flattening a `Cumo::Bit` view that walks an axis backwards reading near address zero, which `to_a`, `where`, `where2` and `mask` all reach (PR #380)
* Fix a length-1 axis costing a view its contiguity, and `reshape!` on one carrying a negative stride walking out of the allocation; of 288 views measured, 92 more answer `contiguous?` and none fewer (PR #379, PR #376)
* Fix `:new` in front of an index-backed dimension reading and writing outside the array, only a trailing new axis having been recognized as one (PR #375)
* Fix `min`, `max`, `minmax` and `ptp` answering a finite number for an array of infinities, the nan-aware forms seeding with the largest finite value the dtype holds (PR #372)

Changes:

* Add `Cumo::HFloat`, the 16-bit float dtype the GPU has had since Maxwell: the four operations, the comparisons, the reductions, `Cumo::NMath`, `sort`, `rand`, `dot` through cuBLAS with a float compute type, and the cuDNN methods, which now reach the tensor cores. A 1024x1024 `dot` fell to the mulsum fallback and was 285x slower before it, and `cumsum` stays undefined for half until the scan carries a wider accumulator (issue #107, PR #371, PR #370, PR #368, PR #367, PR #366, PR #365)
* Copy a transposed 2-d view, and run an elementwise op with a transposed operand, through a 32x32 shared memory tile; on 16M SFloat the copy goes from 177 to 380 GB/s and the op from 247 to 396 GB/s (PR #416, PR #415)
* Point a derived view at the index arrays it would have copied, one device allocation and one copy per dimension, and let `reverse` and `diagonal` borrow the dimensions they only pass through; on a 2**20 index `transpose` goes from 394us to 0.3us, `reverse(1)` from 327us to 0.2us and `diagonal` from 329us to 0.1us (PR #412, PR #410)
* Let any device synchronize settle a view's index rather than only the one the index code makes, and record the epoch in every constructor that fills an index; storing sub-narrays into an index-backed view goes from 11.7-18.0us to 5.9-8.9us, and a reversed, expanded or diagonal index view stops waiting once per read (PR #414, PR #388)
* Wait for a sub-narray index only when the row binds one, rather than whenever any argument uses one; a store into an index-backed destination goes from 6.3us to 1.7us a row (PR #387)
* Reverse a view's index array with a kernel instead of a host loop that stopped the whole device first; a 2**20 index turns around in 480us rather than 1600us (PR #406)
* Wait for the device once per row of a host sort instead of once per recursion, a 20000 element row having cost 4003 waits; over 200000 elements `sort(nan: true)` goes from 18.95 to 13.03 ms, `median` from 18.15 to 12.41 and `sort_index` from 20.99 to 14.39 (PR #394)
* Warn when a view is built holding an index array that nothing owns, which leaks it when that view is the last reference and dangles when it is not (PR #413)
* Say once what the duplicated templates and kernels had each grown a copy of: the transpose tile walk, the `with_index` block argument and its 0-dimensional clamp, the Bit pointer rebase rule, the min and max rules, the minmax pair, and the byte size a packed bit array takes (PR #422, PR #418, PR #409, PR #408, PR #381, PR #377, PR #374, PR #373)
* Carry the sub-narray reach per dimension and through the row's own shape rather than through the value channel the store templates read (PR #386, PR #385)
* Separate the cuDNN scalar, compute and parameter types from the tensor's dtype, so a dtype whose compute type differs is named in `gen/def` rather than in eight templates (PR #369)
* Delete the `dot` and cuBLAS option code no build compiles, the branch that called a view with no strides contiguous, the second spelling of whether a view's offset reaches a char pointer, and the wait in front of a blocking copy that already queues behind the fill it waited for (PR #417, PR #411, PR #404, PR #403)
* Count the waits a call makes in the sync probe and probe the block walks, run `Cumo::HFloat` through the structural, math and alt-coverage suites, skip the boundary tests on a machine too small for them, and name the message the gemm row count tests are there for (PR #420, PR #419, PR #405, PR #402, PR #400)

# 0.6.0 (2026/09/06)

Breaking changes:

* `divmod` and `%` floor the quotient and give the remainder the divisor's sign, as Ruby does, on every signed type: `Cumo::Int32[-7].divmod(3)` answers `[-3, 2]` where it answered `[-2, -1]`, and `-7 % 3` answers `2` rather than `-1`. Dividing a float by zero answers a quotient of `NaN` where it answered `Infinity`. Unsigned types are unchanged (PR #364)
* A view whose base has since been given a smaller shape raises `RuntimeError` instead of reading past what the base holds (PR #363)
* `marshal_load` and `initialize` leave an array unallocated when they take a new shape, so it reads as unallocated until something is stored in it, and both refuse a view. `initialize` also refuses a frozen array, as `marshal_load` already did (PR #361, PR #360, PR #355)
* A range subscript longer than `2**31` answers the length it names instead of an empty view, and one longer than `2**32` no longer answers with the low 32 bits of it (PR #354)
* `cov` rejects a 3-dimensional receiver or `y`, 2-dimensional or non-integer `fweights`, and any `ddof` but 0 or 1, where it answered from them; it warns and answers `nan` when the degrees of freedom come out at zero or below (PR #343)
* `Cumo::Bit#extract` answers with a zero-dimensional `Cumo::Bit`, as every other dtype does, rather than a Ruby Integer read back through a synchronize (PR #341)
* `batch_norm` and its backward reject an axis that names nothing in `x`, repeats a dimension, or is out of order, where they answered as though a different axis had been given (PR #336)

Fixes:

* Fix `RObject#divmod` reading the pair an element's `divmod` answered without looking at it: a bare Integer or a String took the process down, and a shorter Array handed back the words past its end as the quotient and the remainder (PR #359)
* Fix an out-of-bounds read when `initialize` is given a new shape through `send`, which left the buffer sized for the old one: 4096 elements were read out of 8, and the same on an `Cumo::RObject` crashed at the next collection (PR #361)
* Fix a memory leak when an Array subscript is rejected, the host buffer it is staged in being freed only after the loop that fills it, and the memory a subscript piles up before the collector takes it back (PR #357, PR #358)
* Fix `marshal_load` writing past a buffer sized for the shape it replaces, and the double free that came of releasing a buffer noted down before the shape's own `to_int` had run (PR #355, PR #356)
* Fix reading past a Ruby array or string that a conversion shrank underneath the walk: a subscript, a shape, an axis list, a marshal array and the string behind `from_binary` were each measured once and walked afterwards, and `to_int` is free to empty any of them (PR #353)
* Fix `Cumo::Bit#swap_byte` walking one byte per bit, eight times past the end of the packed buffer; `hton`, `to_network` and `to_swapped` reach the same loop (PR #352)

Changes:

* Add `argsort`, which answers positions along an axis rather than into the flattened array as `sort_index` does (PR #342)
* Add `mean`, `var`, `stddev` and `rms` to the integer types and to `Cumo::Bit`, which had only the float ones (PR #344, PR #345)
* Walk an elementwise function along the memory of the operand it writes rather than the shape it was given; on a transposed 1024x1024 SFloat view `a.inplace + 1.0` goes from 1180.6us to 78.3us (PR #351)
* Reduce along the contiguous axis with a contiguous group of threads, keep a reduction's operands out of local memory, and give a short strided row more elements per thread; `[1024, 4, 1024].sum(axis: 1)` goes from 142.0us to 23.4us and the same `mulsum` from 675.3us to 30.9us (PR #350, PR #347)
* Split a flat index in 32 bits where the array fits in them, the 64-bit division being a software routine on the GPU; a 4M SFloat `a[true, 1..-2] * 2.0` goes from 60.6us to 38.7us (PR #348)
* Reverse the bytes of an array in a kernel instead of on the host; a 4M SFloat `swap_byte` goes from 5617.0us to 13.0us (PR #335)
* Add `bench/cumo_shape_probe.rb`, which reads each shape of an operation against the same bytes moved along the best path it has (PR #349)
* Make every object depend on the headers it is built from, a header-only change having left stale objects behind (PR #346)
* Answer the four cuDNN TODOs left in the tree, and say what the memory pool's `TestRemoveFromFreeList` holds rather than what it waits for (PR #340, PR #339, PR #338, PR #337)

# 0.5.11 (2026/08/29)

Breaking changes:

* `conv` and `pooling` raise `ArgumentError` on a stride of zero, where the assert meant to catch it never ran under `NDEBUG` and the division by it raised SIGFPE (PR #307)

Fixes:

* Fix a numeric subscript into a view built from an index array reading the parent's index before the kernel that fills it, which answered with whatever the memory held (PR #333)
* Fix `mulsum` answering from the wrong bits when an operand is a `Cumo::Bit` view carrying an index array, `cumo_na_copy` moving whole bytes where a Bit element is one bit (PR #326)

Changes:

* Read a view's index array through one synchronize instead of one per row of an md-loop, one per element read, or one per one-element subscript; with twenty kernels queued, `rand` over a 2000-row gather goes from 11.2ms to 3.4ms, a second `a[idx, true][0, 0]` from 54.2us to 0.2us, and `a[[0], true] * 2.0` from 104.3us to 3.5us (PR #334, PR #332, PR #331)
* Gather a word of a `Cumo::Bit` operand from its rows rather than a bit at a time, and fold a Bit reduction by words within a row rather than only across a flat group; on a 512x2048 column slice `dst.store(slice)` goes from 18.0us to 8.9us and `count_true` from 22.2us to 8.8us (PR #328, PR #327)
* Reduce `Bit#count_true`, `count_false`, `all?` and `any?` in one kernel instead of one launch per output element; 512x2048 `count_true(axis: 1)` goes from 904.0us to 10.0us and `all?(axis: 1)` from 498.7us to 12.7us (PR #324, PR #323)
* Address a store's index array from its kernel instead of staging it through a contiguous buffer; a 512x2048 SFloat store into an indexed destination goes from 30.1us to 12.4us (PR #322)
* Copy an ndloop buffer one element per thread instead of one row; `a[idx, true] = b` on a 1024x1024 SFloat goes from 1567.3us to 67.5us (PR #319)
* Build `flatten`'s index array with a kernel instead of a host loop; a 512x2048 SFloat column slice goes from 2448.5us to 529.1us (PR #316)
* Reduce `mulsum` in one kernel instead of one per output element; 512x2048 SFloat `mulsum(axis: 1)` goes from 1758.8us to 13.6us (PR #315)
* Scatter one element per lane in the compaction behind `where`, `where2` and `mask`; at 4M elements `mask` goes from 193.8us to 106.2us and `where` from 131.4us to 74.1us (PR #313)
* Build a contiguous Bit output a word at a time with `__ballot_sync`, whatever the operand's layout; at 4M elements `a > 0.5` goes from 459.0us to 31.5us and `view & view` from 481.5us to 42.6us (PR #312, PR #311)
* Count bits a word at a time instead of one atomicAdd per element; 16M bits all set go from 227.0us to 17.9us (PR #309)
* Document that a Ruby Float in `Cumo::NMath` promotes the result to double, and that passing a 0-dimensional array keeps it single (PR #325)
* Drop the contiguity assert the cuDNN descriptors do not need (PR #308)
* Sweep every kernel family in `bench/cumo_probe.rb`, measure the kernel rather than the allocation it sits above, and read a run against a saved baseline (PR #330, PR #329, PR #321, PR #320, PR #318, PR #317, PR #314, PR #310)

# 0.5.10 (2026/08/23)

Breaking changes:

* An indexed assignment to a frozen view raises instead of writing through it; `store` and `fill` already raised (PR #306)
* The cuDNN and cuBLAS entry points turn away arguments they used to read or write out of bounds: `pooling_backward` requires `y` and `gy` to carry its own dtype and the pooling output shape of `x`, `gemm` requires a contiguous `c`, `batch_norm` requires the reduced size to cover x's channels, and `conv_grad_w` raises on a mismatched `gy` rather than asserting (PR #303, PR #302, PR #300, PR #278)
* `seq` on the unsigned types wraps a negative start and a start past 2**63 the way `fill` and `cast` do, where they collapsed to zero and clamped to INT64_MAX (PR #295, PR #294)
* A negative power of an unsigned array answers zero instead of spinning the device until SIGKILL (PR #293)
* A subscript that is a Cumo::RObject subclass, and an `expand_dims` past `CUMO_NA_MAX_DIMENSION`, raise instead of being taken (PR #272, PR #270)

Fixes:

* Fix `[]=` writing through a frozen view, the store going to a derived view whose data object is the root rather than the receiver (PR #306)
* Fix `at()` reading the accumulator in place of the subscript on a reversed view, which addressed far in front of the buffer (PR #305)
* Fix `cumo_cuda_cudnn_CreateBNTensorDescriptor` returning before it derived the descriptor, an inverted status check that no caller reached (PR #304)
* Fix `batch_norm`, `fixed_batch_norm` and `batch_norm_backward` reading and writing past their parameters, the sizes being checked against the reduced shape while cuDNN reaches x's channel count (PR #303)
* Fix `gemm` writing past its allocation when `c` is a non-contiguous inplace view, and over whatever the pool put next to it (PR #302)
* Fix `pooling_backward` reading past `y` and `gy`, and returning what it read in `gx` (PR #300)
* Fix `pow_int` negating INT32_MIN, which overflows and leaves the loop unbounded (PR #299)
* Fix the device free running for a subscript that allocated no index array (PR #297)
* Fix a NULL dereference from `at()` given a scalar subscript (PR #271)
* Fix an out-of-bounds write through an unchecked cuDNN output array (PR #269)
* Fix `gemm` reading past an operand that carries fewer batch dimensions (PR #268)

Changes:

* Pass a numeric operand to the kernel instead of casting it to a 0-dimensional array first, in the operators, `clip`, `pow`, the comparisons, the NMath functions and the coerced left-hand side; GPT-2 124M decode drops from 787 to 677 kernel launches a token (PR #296, PR #291, PR #290, PR #289, PR #288, PR #287)
* Run the NMath binary functions through the indexer loop instead of one kernel launch per row; 11x on a transposed operand and up to 60x on the cheap kernels (PR #292)
* Copy a reduction operand only when it carries an index array, where any non-contiguous view was copied whole (PR #286)
* Run the nan-aware reductions, the nan-aware index reductions, `kahan_sum` and `Bit#mask` on the GPU (PR #277, PR #276, PR #275, PR #273)
* Take a transposed batch of matrices with the cuBLAS transpose flag rather than duplicating it, which saves a temporary the size of the operand (PR #283)
* Emit indexer accessors up to eight dimensions (PR #284)
* Drop a free-list bin from the pool arena when `Malloc` empties it (PR #279)
* Check the cuDNN header and version, not just the library (PR #280)
* Document every method that returns a 0-dimensional NArray, and what keeping scalars on the device buys (PR #298, PR #282)
* Build two GPU architectures in CI instead of every one (PR #285)
* Add `fiddle` to the Gemfile (PR #281)
* Remove TODO comments whose questions have been answered (PR #274)
* Cover the Int32 array exponent in the INT_MIN power test (PR #301)

# 0.5.9 (2026/08/20)

Breaking changes:

* `sort_index` resolves ties to the lowest index, the GPU sort being stable, where the host quicksort left them in whatever order it produced (PR #261)

Fixes:

* Fix `a[[2, 1], true].store(array)` writing every row onto row 0, on every dtype: ndloop read the index array on the host before the kernel that fills it had run (PR #265)
* Fix a segmentation fault storing a Ruby Array into a reversed `Cumo::Bit` view that starts past the first word (PR #266)
* Fix `sort` in place of a view backed by an index array reading row 0 for every row (PR #262)
* Fix a `Cumo::RObject` store reading an index array before the kernel writes it, which answered zeroes from the second store onwards (PR #258)
* Fix a store of an Array of narrays into an indexed destination writing one element per row (PR #257)
* Fix the zero fill of a row stored from a shorter narray starting one element too far (PR #256)
* Fix grid-stride kernels hanging from about 2**32 elements, the step wrapping to zero (PR #240)
* Fix `Cumo::Bit` views with a negative step reading out of bounds (PR #238)
* Fix index reductions answering a later index on ties, where `Numo::NArray` answers the first (PR #236)
* Fix wrong values from reductions with `nan: true` (PR #234)

Changes:

* Run `sort`, `sort_index` and `median` on the GPU with `cub::DeviceSegmentedRadixSort`; 1M `SFloat` `sort` 115.7 -> 0.47 ms, `median` 107.8 -> 0.13 ms, `sort_index` 115.8 -> 1.69 ms (PR #259, PR #260, PR #261)
* Run `poly` on the GPU, which had called its iterator once per element behind a synchronization; 2^20 `DFloat` 163.8 -> 0.021 ms (PR #263)
* Run `bincount` on the GPU; 1M `Int32` 1.62 -> 0.05 ms (PR #255)
* Run `cumsum` and `cumprod` on the GPU (PR #242)
* Run `minmax`, `abs`, `isnan` and the rest of `cond_unary`, `modf` and `frexp` on the GPU (PR #230, PR #231, PR #232, PR #233)
* Run the `Cumo::Bit` operators, reductions, `where`, `where2`, `fill` and the stores on the GPU (PR #237, PR #239, PR #241, PR #252, PR #254, PR #264, PR #266)
* Run complex `real=` and `imag=` on the GPU; 2^22 `DComplex` 4.63 -> 0.45 ms (PR #267)
* Run the accumulating reductions and `mulsum` on more than one GPU thread, where they had been running device-side thrust in a single thread (PR #243, PR #244)
* Address a whole non-contiguous view in one kernel launch instead of one per row, in the elementwise templates, the stores, the copies and the Bit operands (PR #245, PR #246, PR #249, PR #251, PR #252)
* Read a flat reduction operand without the indexer, and reduce over an outer axis with host-side addressing; `sum(axis: 0)` on 4096x4096 2.01 -> 0.017 ms (PR #248, PR #253)
* Split a reduction with too few outputs across more blocks (PR #235)
* Build the C++ and CUDA sources with optimization: mkmf leaves `$(optflags)` out of `CXXFLAGS`, so every `.cpp` and the host half of every `.cu` had been built at `-O0`; `a + b` 2.86 -> 2.00 us (PR #250)
* Warn about the synchronization `a[idx]` and `inspect` perform (PR #247)
* Add benchmark scripts under `bench/` for a transformer block, k-means, a 2D Ising model, conjugate gradient, a particle simulation and the CPU/GPU crossover, and two probes for calls that synchronize or launch one kernel per row

# 0.5.8 (2026/08/17)

Breaking changes:

* Random numbers are generated on the GPU, so `srand` no longer reproduces `Numo::NArray`'s values for the same seed. Reproducibility within Cumo is unchanged and no longer depends on how the calls are split (PR #223)
* Integer division by zero raises `ZeroDivisionError` instead of returning whatever the hardware produced, matching `Numo::NArray` (PR #218)
* A numeric index into an unallocated NArray raises instead of returning a view nothing ever reads (PR #225)

Fixes:

* Fix `rb_raise` from inside a C++ catch leaking the exception object (PR #229)
* Fix a failed Array store leaking its staging buffer, as much as the destination holds per failure (PR #228)
* Fix the GC free hook raising when a device free fails, which surfaced at whatever line triggered the collection (PR #227)
* Fix `from_binary` and `store_binary` writing managed memory while a kernel was still reading it (PR #226)
* Fix integer `sum` and `prod` truncating every partial the reduction merged (PR #224)
* Fix `minmax` ignoring compatible mode and returning zero-dimensional NArrays (PR #220)
* Fix `nan` poisoning `max` and an all-`nan` `min` answering `DBL_MAX` (PR #219)
* Fix `reshape!` and `marshal_load` mutating the array before they validate their arguments (PR #217)
* Fix `ptp` answering 1 whatever the input (PR #216)
* Fix `mulsum` ignoring the accumulator and the operand strides, which faulted the GPU on 8-bit dtypes (PR #215)
* Fix `dot` handing `gemm` operands of a different dtype, an out-of-bounds read (PR #214)
* Fix view offsets being added in the wrong unit (PR #213)
* Fix interpreter abort on a zero-dimensional view (PR #212)
* Fix `Cumo::RObject#logseq` returning `Infinity` (PR #210)
* Fix `to_i`, `to_f` and `to_c` recursing forever on a one-element array (PR #208)
* Fix complex `log2` and `log10` discarding the logarithm on the GPU (PR #207)
* Fix segfault in `max_index` and `min_index` with `nan: true` (PR #206)
* Fix `poly` failing on every input from an uninitialized `ndfunc` dimension (PR #205)
* Fix out-of-bounds writes in `bincount` from an overflowing length and a stale scan (PR #204)
* Fix `bincount` raising `TypeError` for every input (PR #203)
* Fix host loops reading device memory without synchronizing, which silently corrupted `minmax`, the `nan: true` reductions, `kahan_sum`, `modf`, `frexp` and `set_imag` (PR #202)
* Fix out-of-bounds access from three unchecked `size_t` multiplications (PR #201)
* Fix segfaults from an unvalidated marshal payload (PR #200)
* Fix `store_array` reading a source Array that its own elements rewrite (PR #198)
* Fix CUDA initialisation statuses being ignored at `require` time (PR #196)
* Fix kernel launch errors being discarded, which let a rejected launch return an untouched buffer as success (PR #195)
* Fix wrong `Cumo::RObject` results from driving host memory with asynchronous CUDA work (PR #194)
* Fix device memory being invisible to the GC, which let a program churning temporaries run the GPU out of memory (PR #221)

Changes:

* Run `rand` and `rand_norm` on the GPU (PR #223)
* Run `clip` on the GPU (PR #222)
* Correct spelling in messages, docs and comments (PR #211)
* Add the math, extra and narray test suites `numo-narray-alt` has and cumo lacked (PR #207, PR #208, PR #209)
* Add a `store_array` regression test for a shrunk source Array (PR #199)
* Stop the ccache cache growing past the 10 GB limit in CI (PR #197)
* Add a benchmark script under `bench/` (commit 3127f84)

# 0.5.7 (2026/08/13)

Breaking changes:

* `reshape` raises `ArgumentError` instead of `RangeError` for a dimension above `INT_MAX` (PR #183)
* `parse` accepts only numeric literals and `true`/`false`/`nil`, so `parse("3/4")` raises `ArgumentError` instead of returning `[[0]]` (PR #190)

Fixes:

* Fix segfaults from CUDA handles the process did not create, and from destroying one twice (PR #192)
* Fix process abort from freeing NArray data with the wrong allocator, including a raise out of GC for `Cumo::RObject` (PR #191)
* Fix arbitrary code execution in `parse`, which ran `eval` on every token (PR #190)
* Fix stack buffer overflow in `Cumo::RObject#format` with an element longer than 47 characters (PR #189)
* Fix a freed chunk returning to the arena of the wrong stream (PR #187)
* Fix `Malloc` searching the free list with the default stream's index (PR #186)
* Fix data race on the memory pool chunk graph and on the per-device pool table (PR #185)
* Fix a SIGFPE on fractional range steps and an out-of-bounds read on newaxis (PR #184)
* Fix a SIGFPE and a silently corrupt shape from unchecked `reshape` arguments (PR #183)
* Fix segfault when `store_binary` receives a non-String (PR #182)
* Fix missing range check on NArray indices, which segfaulted on a negative one (PR #181)

Changes:

* Compile the memory pool test harness in CI, and run it from `rake test` (PR #188)

# 0.5.6 (2026/08/09)

Fixes:

* Fix out-of-tree build failing to create the narray/types object directory
* Fix segfaults from unchecked String arguments in Driver (#179)
* Fix out-of-bounds read of include_names in nvrtcCreateProgram (#178)
* Fix store into a strided view reading a released staging buffer (#177)
* Fix pinned host memory leak when indexing by an array (#176)
* Fix segfault in Module#get_global_var reading device memory as a host pointer (#174)
* Fix freeing pooled memory with cudaFree after disabling the pool (#173)
* Fix run-ctest failing to start the test binary (#172)
* Fix process abort when freeing device memory fails (#171)
* Fix memory pool handing out a tiny chunk for a huge allocation (#170)
* Fix out-of-bounds read of a shorter sub-narray in store (#169)
* Fix out-of-bounds device write in store when a sub-narray is too long (#168)
* Backport: fix na_flatten_dim for multi-dimensional empty arrays (#167)
* Backport: make qsort loop condition explicit to prevent incorrect optimization (#166)
* Backport: free previously allocated shape in cumo_na_alloc_shape (#165)
* Backport: free shape on deallocation regardless of size (#164)
* Backport: convert max to double in rand method of Cumo::RObject (#163)
* Backport: use an inline function to prevent double use of macro argument (#162)
* Fix out-of-bounds stridx access in at() when :new is given (#161)
* Backport: prevent out-of-bounds access to stridx when orig_dim exceeds ndim (#160)
* Backport: prevent negative array index in na_get_strides_nadata when ndim is zero (#159)
* Backport: use correct array index for mod result in divmod macro for Cumo::RObject (#158)

# 0.5.5 (2026/07/11)

Fixes:

* Backport: rename method: min_arg, max_arg => argmin, argmax
* Backport: fix NArray#concatenate: avoid exception when concatenating empty arrays
* Backport: fix boolean indexing in each axis

# 0.5.4 (2026/05/30)

Fixes:

* Backport: Fix to use rb_funcallv_kw in Ruby 2.7 and later
* Backport: define id_pow as "**" for all types except Bit
* Backport: define id_minus as "-@" for RObject
* Backport: duplicated id_eq and id_ne for RObject
* Backport: follow the change of INIT_PTR_BIT_IDX
* Backport: add test for empty bit array
* Backport: fix NArray::Bit#count_true/false: empty array should return zero
* Fix backport error
* Backport: minor fixes
* Backport: fix RObject#sum,prod
* Backport: NArray#from_binary: allow zero dimension
* Backport: Added test cases
* Backport: fix NArray#store: drop automatic 'to_a' conversion
* Backport: Numo::NArray.cast tries to convert to Array when it has to_a method
* Backport: use rb_respond_to()
* Backport: improve discrimination between int32/64
* Backport: missing declaration of id_ge
* Backport: support casting any object that responds to 'to_a'
* Backport: fix the range of int32 as `-2**31 .. 2**31-1`
* Backport: if int32_max is Bignum, it should be protected from GC
* fix: handle compiler flags included in RbConfig::CONFIG properly (#157)
* Backport: Added more percentile tests
* Backport: Use File.write in cogen to ensure file is closed
* Backport: Added percentile method
* Backport: Use INT2FIX to define m_data_to_num for 8 or 16-bit Int.
* Backport: raise error if compiler does not support  8 or 4-byte integer

# 0.5.3 (2026/04/26)

Fixes:

* Fix unsupported gpu architecture errors in CUDA 12.8 and 12.9 (#156)

# 0.5.2 (2026/01/25)

Fixes:

* Backport: Add support for copy on write with store_binary and frozen string
* Remove unnecessary debug code
* Fix capability list
* Build only with supported capabilities to reduce compilation time
* Fix SEGV when calling `mean`, `var`, `stddev` or `rms` on a single-element array (#154)
* Suppress warning message for deprecated declarations
* Fix variable typo in complex log2 and log10 functions (#152)

# 0.5.1 (2025/12/30)

Enhancements:

* Add CUDA 13 support (#153)
* Add cuDNN 9 support

Fixes:

* Backport: fix example code
* Backport: fix example code
* Backport: fix doc
* Backport: fix documents
* Backport: fix document of logseq
* Backport: trim comment out

# 0.5.0 (2025/11/01)

Fixes:

* Remove unnecessary numo-narray dependency
* Fix Errno::EXDEV for Invalid cross-device link
* Remove clobber from default task
* Enable parallel build by default
* Add magic comment for frozen_string_literal
* Backport: fix na_flatten_dim(): SEGV when flattening an empty narray view
* Backport: bug in reshape!: stridx in NArrayView should be reconstructed
* Backport: mask and masked arrays must have the same shape
* Backport: fix na_parse_range() to suppress warnings
* Backport: FIXNUM length is based on LONG, not VALUE
* Backport: fix bug in NArray#sort: qsort() does not support strided loop
* Backport: fix na_aref_md_protected(): na2->stridx should be zero-inizialized
* Backport: q[i].idx should be freed when i != ndim-1
* Backport: fix variable type
* Backport: add tests for Bit view arrays
* Backport: fix macro: STORE_BIT STORE_BIT_STEP: requires mask to leave the lowest bit
* Backport: fix NArray::Bit#any?,all?: empty array should return false
* Backport: fix NArray::Bit#count_true/false: empty array should return zero
* Backport: bug in NArray::Bit; fix bit operation in `tmpl_bit/{store_bit,unary,binary}.c`
* Fix typo
* Backport 135: Make all empty arrays equal
* Backport: minor fixes in na_get_result_dimension(), check_index_count()
* Backport 116: new method: NArray#fortran_contiguous?
* Backport 186: Fix NMath.sinc(0)
* Backport 188: Fix a typo
* Fix FrozenError
* Use add_dependency instead of add_runtime_dependency
* Remove unused variable
* Remove unused .travis.yml
* Remove unnecessary require to fix warnings of "loading in progress, circular require considered harmful"
* Remove unused variable
* Fix numo-narray library path
* Add extconf_compile_commands_json as development dependency
* Add extconf_compile_commands_json for clangd LSP
* Remove unnecessary loop if disable assert()
* Fix cross-platform negative value conversion for unsigned integer types
* Revert "Fix cross-platform negative value conversion for unsigned integer types"
* Remove unnecessary require
* Add Ractor support
* Update minimum CUDA version
* Update minimum ruby supported version
* Use rake-compiler
* Use absolute file path
* Allow convert nil to NaN in Numo::DFloat.cast
* Fix cross-platform negative value conversion for unsigned integer types
* Fix old-style function definitions
* Fix old-style function definition in qsort.c
* Add required_ruby_version in gemspec
* Use released version of power_assert gem
* Fix LoadError
* Quoted file path
* Add CUDA compute capability (#151)
* extconf.rb: Use File::PATH_SEPARATOR
* Fix build error with cuDNN features
* Link c++ library
* Fix link error with "multiple definition of `cumo_cuda_eCudnnError'"
* Fix failure with Ruby 3.3
* Fix keyword argument expansion
* Remove compute_35 because it was removed at CUDA 12
* Use NVCC_CCBIN env var to detect compiler for cuda code on GCC 15 environment
* Fix build error with GCC 15
* Use rb_cObject instead of rb_cData
* Remove unnecessary dependency
* at() method was rewritten in C.

# 0.4.3 (2019-06-11)

Fixes:

* Fix max|min\_index to behave like numo with CUMO\_COMPATIBLE\_MODE=ON

# 0.4.2 (2019-06-11)

Fixes:

* cond_unary.c: add cudaDeviceSynchronize to avoid bus error
* index.c: add cudaDeviceSynchronize to avoid bus error
* cum.c: add cudaDeviceSynchronize to avoid bus error

# 0.4.1 (2019-05-06)

Fixes:

* Fix `fixed_batch_norm`

# 0.4.0 (2019-05-04)

Released (same with 0.3.5)

# 0.3.5 (2019-05-04)

Fixes:

* Fix `each_with_index` to synchronize on each element

# 0.3.4 (2019-05-04)

Enhancements:

* Support cuDNN fixed\_batch\_norm (cudnnBatchNormalizationForwardInference)

# 0.3.3 (2019-05-02)

Fixes:

* Fix each to synchronize on each element

# 0.3.2 (2019-05-02)

Fixes:

* Fix max and max\_index for sfloat and dfloat

# 0.3.1 (2019-04-16)

Fixes:

* Fix batch\_norm\_backward
* Fix scalar.dot(scalar)
* Fix clip

# 0.3.0 (2019-04-10)

Enhancements:

* Support cuDNN
  * conv (cudnnConvolution)
  * conv\_transpose (cudnnConvolutionBackwardData)
  * conv\_grad\_w (cudnnConvolutionBackwardFilter)
  * batch\_norm (cudnnBatchNormalizationForwardTraining)
  * batch\_norm\_backward (cudnnBatchNormalizationBackward)
  * avg\_pool and max\_pool (cudnnPoolingForward)
  * avg\_pool\_backward and max\_pool\_backward (cudnnPoolingBackward)

# 0.2.5 (2019-03-04)

Enhancements:

* Support arithmetic sequence, which is available in ruby >= 2.6.0 (thanks to naitoh)

# 0.2.4 (2018-11-21)

Changes:

* Turn off `CUMO_SHOW_WARNING` as default

# 0.2.3 (2018-11-17)

Enhancements:

* Add some missing `synchronize` workarounds

# 0.2.2 (2018-11-13)

Enhancements:

* CUDA kernelize na\_index\_aref\_naview
* CUDA kernelize na\_index\_aref\_nadata
* CUDA kernelize diagonal
* CUDA kernelize copy

# 0.2.1 (2018-11-12)

Enhancements:

* Add `CUMO_SHOW_WARNING` and `CUMO_SHOW_WARNING_ONCE` environment variables to suppress cumo warnings (They are only for debug purpose, would be removed in future).

# 0.2.0 (2018-11-12)

All tests in red-chainer passed.

Fixes:

* Fix advanced indexing
* Fix accum\_index reduction (max\_index, and min\_index)
