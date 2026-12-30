# frozen_string_literal: true

require_relative "../test_helper"

module Cumo::CUDA
  class ReductionKernelTest < Test::Unit::TestCase
    include CumoDevices

    L2NORM = ReductionKernel.new("T x", "T y", "x * x", "a + b", "y = sqrt(a)", "0", "l2norm")
    SUM = ReductionKernel.new("T x", "T y", "x", "a + b", "y = a", "0", "plain_sum")

    def close(a, b, tol = 1e-4)
      (Cumo::DFloat.cast(a) - Cumo::DFloat.cast(b)).abs.max.to_f < tol
    end

    test "the map, reduce and post expressions run along the axis" do
      x = Cumo::SFloat.new(2, 5).seq
      y = L2NORM.call(x, axis: 1)
      assert_equal(Cumo::SFloat, y.class)
      assert_equal([2], y.shape)
      assert { close(y, [Math.sqrt(30), Math.sqrt(255)]) }
      assert { close(L2NORM.call(x), [Math.sqrt(285)]) }
      assert_equal([], L2NORM.call(x).shape)
    end

    test "each reads what the kernel wrote from its block" do
      x = Cumo::SFloat.new(3, 4).seq
      z = Cumo::SFloat.new(4).fill(-1)
      seen = []
      z.each_with_index do |v, i|
        SUM.call(x, z, axis: 0) if i.zero?
        seen << v
      end
      assert_equal([-1.0, 15.0, 18.0, 21.0], seen)
    end

    test "axis takes a negative, a list or nothing, and keepdims keeps the axes" do
      x = Cumo::DFloat.new(3, 4, 5).seq
      assert { close(SUM.call(x, axis: 0), x.sum(axis: 0)) }
      assert { close(SUM.call(x, axis: -1), x.sum(axis: 2)) }
      assert { close(SUM.call(x, axis: [0, 2]), x.sum(axis: [0, 2])) }
      assert { close(SUM.call(x, axis: [2, 0]), x.sum(axis: [0, 2])) }
      assert { close(SUM.call(x), [x.sum.to_f]) }
      assert_equal([3, 1, 5], SUM.call(x, axis: 1, keepdims: true).shape)
      assert_equal([1, 1, 1], SUM.call(x, keepdims: true).shape)
      assert { close(SUM.call(x, axis: 1, keepdims: true), x.sum(axis: 1, keepdims: true)) }
    end

    test "the sum agrees with Cumo's own on random data over every axis and length" do
      [[7], [1000], [4, 1000], [1000, 4], [3, 17, 33], [513, 2], [2, 513], [1, 2049]].each do |shape|
        x = Cumo::DFloat.new(*shape).rand(-1, 1)
        (0...shape.size).each do |axis|
          assert { close(SUM.call(x, axis: axis), x.sum(axis: axis), 1e-9) }
        end
        assert { close(SUM.call(x), [x.sum.to_f], 1e-9) }
      end
    end

    test "a one letter type follows the argument, and the output decides first" do
      [Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::DFloat].each do |dtype|
        x = dtype.new(4, 6).seq
        y = SUM.call(x, axis: 1)
        assert_equal(dtype, y.class, dtype.to_s)
        assert_equal(x.sum(axis: 1).to_a, y.to_a, dtype.to_s)
      end
      to_s = ReductionKernel.new("T x", "S y", "x", "a + b", "y = a", "0", "sum_to_s")
      y = Cumo::DFloat.new(4)
      assert_same(y, to_s.call(Cumo::Int32.new(4, 6).seq, y, axis: 1))
      assert_equal(Cumo::Int32.new(4, 6).seq.sum(axis: 1).to_a, y.to_a)
      assert_raise(TypeError) { SUM.call(Cumo::Int32.new(4, 6).seq, Cumo::DFloat.new(4), axis: 1) }
      assert_raise(TypeError) { SUM.call(Cumo::SFloat.new(3).seq, Cumo::DFloat.new(3).seq) }
    end

    test "a 16-bit float reduces in float or in itself" do
      omit("half arithmetic starts at compute capability 5.3") if Device.new.compute_capability.to_i < 53
      [[Cumo::HFloat, "float16", 749.0], [Cumo::BFloat, "bfloat16", 748.0]].each do |dtype, name, rounded|
        x = dtype.cast(Array.new(1000) { |i| (i % 7) * 0.25 })
        in_float = ReductionKernel.new("T x", "T y", "x", "a + b", "y = a", "0", "sum_in_float_#{name}", reduce_type: "float32")
        assert_equal([rounded], in_float.call(x).to_a, name)
        itself = ReductionKernel.new("#{name} x", "#{name} y", "x", "a + b", "y = a", "0", "sum_in_#{name}")
        assert_equal([10.5], itself.call(dtype.cast([1, 2, 3, 4.5])).to_a, name)
        into = ReductionKernel.new("float32 x", "float32 y", "x", "a + b", "y = a", "0", "sum_into_#{name}", reduce_type: name)
        assert_equal([10.5], into.call(Cumo::SFloat[1, 2, 3, 4.5]).to_a, name)
      end
    end

    # A long reduction folds its chunks in a second kernel, which has to know
    # the 16-bit type even when only an input has it.
    test "a 16-bit input reduces into float over a length that takes two passes" do
      k = ReductionKernel.new("T x", "float32 y", "x", "a + b", "y = a", "0", "two_pass_sum")
      [Cumo::HFloat, Cumo::BFloat].each do |dtype|
        assert_equal([1 << 20], k.call(dtype.ones(1 << 20)).to_a, dtype.to_s)
        assert_equal([1 << 18] * 4, k.call(dtype.ones(1 << 18, 4), axis: 0).to_a, dtype.to_s)
      end
    end

    test "reduce_type decides what the values are accumulated in" do
      x = Cumo::UInt8.new(300).fill(1)
      assert_equal([44], SUM.call(x).to_a)
      wide = ReductionKernel.new("T x", "int32 y", "x", "a + b", "y = a", "0", "wide_sum")
      assert_equal([300], wide.call(x).to_a)
      widest = ReductionKernel.new("T x", "T y", "x", "a + b", "y = a", "0", "widest_sum", reduce_type: "long long")
      assert_equal([44], widest.call(x).to_a)
      named = ReductionKernel.new("T x", "int32 y", "x", "a + b", "y = a", "0", "named_sum", reduce_type: "int64")
      assert_equal([300], named.call(x).to_a)
      lettered = ReductionKernel.new("T x, S w", "S y", "x * w", "a + b", "y = a", "0", "lettered_sum", reduce_type: "S")
      assert_equal([300.0], lettered.call(x, 1.0).to_a)
      mean = ReductionKernel.new("T x", "float32 y", "x", "a + b", "y = a / 300", "0", "mean_of", reduce_type: "double")
      assert_equal([1.0], mean.call(x).to_a)
    end

    test "kmeans' sum_kernel and count_kernel reduce a broadcast mask over the samples" do
      sum_kernel = ReductionKernel.new("T x, S mask", "T out", "mask ? x : 0", "a + b", "out = a", "0", "sum_kernel")
      count_kernel = ReductionKernel.new("T mask", "float32 out", "mask ? 1.0 : 0.0", "a + b", "out = a", "0.0", "count_kernel")
      n = 1000
      k = 3
      x = Cumo::SFloat.new(n, 2).rand
      pred = Cumo::Int32.new(n).rand(k)
      mask = Cumo::UInt8.zeros(k, n)
      k.times { |c| mask[c, true] = pred.eq(c) }
      sums = sum_kernel.call(x, mask[true, true, :new], axis: 1)
      counts = count_kernel.call(mask, axis: 1)
      assert_equal([k, 2], sums.shape)
      assert_equal([k], counts.shape)
      k.times do |c|
        rows = x[pred.eq(c).where, true]
        assert { close(sums[c, true], rows.sum(axis: 0), 1e-3) }
        assert_equal(rows.shape[0].to_f, counts[c].to_f)
      end
    end

    test "a number is a scalar of its declared type and the preamble is in scope" do
      k = ReductionKernel.new("T x, T shift", "T y", "square(x - shift)", "a + b", "y = a", "0", "shifted",
                              preamble: "__device__ inline T square(T v) { return v * v; }")
      x = Cumo::DFloat.new(2, 3).seq
      assert { close(k.call(x, 1.0, axis: 1), ((x - 1)**2).sum(axis: 1)) }
      assert { close(k.call(x, 1, axis: 1), ((x - 1)**2).sum(axis: 1)) }
    end

    test "inputs are broadcast against each other, a view is read where it is, and an axis of length zero gives the identity" do
      x = Cumo::DFloat.new(4, 6).seq
      w = Cumo::DFloat.new(6).seq(1)
      dot = ReductionKernel.new("T x, T w", "T y", "x * w", "a + b", "y = a", "0", "weighted")
      assert { close(dot.call(x, w, axis: 1), (x * w).sum(axis: 1)) }
      assert { close(dot.call(x[true, (0...6).step(2)], w[(0...6).step(2)], axis: 1), (x[true, (0...6).step(2)] * w[(0...6).step(2)]).sum(axis: 1)) }
      assert { close(SUM.call(x.transpose, axis: 0), x.sum(axis: 1)) }
      assert { close(SUM.call(x.freeze, axis: 1), x.sum(axis: 1)) }
      assert_equal([0.0, 0.0], SUM.call(Cumo::DFloat.new(2, 0), axis: 1).to_a)
      assert_equal([0], SUM.call(Cumo::DFloat.new(0, 3), axis: 1).shape)
      assert_equal([3.0], SUM.call(Cumo::DFloat.new.store(3.0)).to_a)
      assert_equal([], SUM.call(Cumo::DFloat.new.store(3.0)).shape)
    end

    test "a transposed or reversed input is read through its strides and not copied" do
      x = Cumo::DFloat.new(64, 48).seq
      [x.transpose, x.reverse(0), x[(63..0).step(-3), (0...48).step(2)], x.transpose.reverse(1)].each do |v|
        [0, 1, nil].each do |axis|
          assert { close(SUM.call(v, axis: axis), axis ? v.sum(axis: axis) : [v.sum.to_f]) }
        end
      end
      omit("needs the memory pool to count with") unless MemoryPool.enabled?
      omit_unless_total_bytes_counts_arrays
      big = Cumo::SFloat.new(512, 512).seq
      out = Cumo::SFloat.new(512)
      SUM.call(big.transpose, out, axis: 0)
      GC.start
      MemoryPool.free_all_blocks
      before = MemoryPool.total_bytes
      SUM.call(big.transpose, out, axis: 0)
      Runtime.cudaDeviceSynchronize
      assert_equal(0, MemoryPool.total_bytes - before)
      assert { close(out, big.sum(axis: 1)) }
    end

    test "an output that is part of the input does not change what the others read" do
      x = Cumo::DFloat.new(2048, 2048).fill(1)
      out = x[2047, true]
      SUM.call(x.transpose.reverse(0), out, axis: 0)
      assert_equal([2048.0] * 2048, out.to_a)
      y = Cumo::DFloat.new(512, 512).fill(1)
      row = y[0, true]
      SUM.call(y, row, axis: 0)
      assert_equal([512.0] * 512, row.to_a)
    end

    test "every subset of axes agrees with sum, whichever dimensions merge" do
      base = Cumo::DFloat.new(3, 1, 4, 5).seq
      [base, base.transpose(3, 1, 0, 2), base.reverse(2), base[true, true, (3..0).step(-2), true]].each do |x|
        (0..4).each do |r|
          (0...4).to_a.combination(r).each do |axes|
            axis = axes.empty? ? nil : axes
            want = axis ? x.sum(axis: axis) : x.sum
            got = SUM.call(x, axis: axis)
            assert { close(got, want) }
            assert_equal(axis ? want.shape : [], got.shape, "#{x.shape.inspect} axis #{axis.inspect}")
          end
        end
      end
    end

    test "outputs that lie end to end share a block, whatever the widths and lengths" do
      [1, 2, 3, 8, 31, 32, 33, 100].each do |cols|
        [1, 7, 1000, 70_000].each do |rows|
          x = Cumo::DFloat.new(rows, cols).seq(1, 0.5)
          assert_equal(x.sum(axis: 0).to_a, SUM.call(x, axis: 0).to_a, "#{rows} x #{cols}")
        end
      end
      spec = ->(red, contiguous) { SUM.send(:block_stride_for, red, contiguous) }
      assert_equal(32, spec.call(4000, 4000))
      assert_equal(8, spec.call(1 << 20, 8))
      assert_equal(1, spec.call(4000, 1))
      assert_equal(64, spec.call(8, 1))
      assert_equal(64, spec.call(8, 4000))
      assert_equal(16, spec.call(4000, 31))
    end

    test "several outputs come back as an Array" do
      k = ReductionKernel.new("T x", "T s, T r", "x", "a + b", "s = a; r = a * 2", "0", "sum_and_double")
      s, r = k.call(Cumo::Int32.new(2, 3).seq, axis: 1)
      assert_equal([3, 12], s.to_a)
      assert_equal([6, 24], r.to_a)
    end

    test "what cannot be reduced is refused before the launch" do
      x = Cumo::DFloat.new(3, 4).seq
      assert_raise(ArgumentError) { SUM.call(x, axis: 2) }
      assert_raise(ArgumentError) { SUM.call(x, axis: -3) }
      assert_raise(ArgumentError) { SUM.call(x, axis: [0, 0]) }
      assert_raise(TypeError) { SUM.call(x, axis: 1.0) }
      assert_raise(ArgumentError) { SUM.call(x, Cumo::DFloat.new(4), axis: 1) }
      assert_raise(ArgumentError) { SUM.call(x, Cumo::DFloat.new(3, 1), axis: 1) }
      assert_raise(ArgumentError) { SUM.call(x, Cumo::DFloat.new(2, 3).transpose, axis: 1) }
      assert_raise(ArgumentError) { SUM.call(2.0) }
      assert_raise(TypeError) { SUM.call(Cumo::Bit.new(3)) }
      assert_raise(ArgumentError) { ReductionKernel.new("raw T x", "T y", "x[i]", "a + b", "y = a", "0", "k") }
      assert_raise(ArgumentError) { ReductionKernel.new("T x", "T a", "x", "a + b", "a = a", "0", "k") }
      assert_raise(ArgumentError) { ReductionKernel.new("T b", "T y", "b", "a + b", "y = a", "0", "k") }
      assert_raise(ArgumentError) { ReductionKernel.new("T x", "T y", "x", "a + b", "y = a", "0", "k", reduce_type: "float32x") }
      assert_raise(ArgumentError) { ReductionKernel.new("T x", "T y", "x", "a + b", "y = a", "0", "k", reduce_type: "R") }
      assert_raise(FrozenError) { SUM.call(x, Cumo::DFloat.zeros(3).freeze, axis: 1) }
      assert_raise(ArgumentError) { ReductionKernel.new("T x", "", "x", "a + b", "y = a", "0", "k") }
      assert_raise(ArgumentError) { ReductionKernel.new("T x", "T y", "x", "a + b", "y = a", "0", "bad name") }
      assert_raise(CompileError) { ReductionKernel.new("T x", "T y", "x +", "a + b", "y = a", "0", "k").call(x) }
    end

    # A few outputs over a long axis go through a second pass that folds the
    # chunks the blocks reduced, so every expression has to survive it.
    test "a long axis reduced to a few values is folded in two passes" do
      x = Cumo::DFloat.new(1_000_000).rand(-1, 1)
      assert { close(SUM.call(x), [x.sum.to_f], 1e-9) }
      y = Cumo::DFloat.new(100_000, 3).rand(-1, 1)
      assert { close(SUM.call(y, axis: 0), y.sum(axis: 0), 1e-9) }
      assert_equal(1, SUM.instance_variable_get(:@finals).size)

      largest = ReductionKernel.new("T x", "T y", "x", "a > b ? a : b", "y = a", -Float::INFINITY, "largest")
      smallest = ReductionKernel.new("T x", "T y", "x", "a < b ? a : b", "y = a", Float::INFINITY, "smallest")
      assert_equal([x.min.to_f], smallest.call(x).to_a)
      assert_equal(y.max(axis: 0).to_a, largest.call(y, axis: 0).to_a)
      assert_equal([x.max.to_f], largest.call(x).to_a)

      count = ReductionKernel.new("T x", "int32 n_pos", "x > 0 ? 1 : 0", "a + b", "n_pos = a", "0", "positives", reduce_type: "long long")
      assert_equal([(x.gt(0)).count_true.to_i], count.call(x).to_a)

      mean_sq = ReductionKernel.new("T x", "T m, T s", "x * x", "a + b", "s = a; m = a / 1000000", "0", "mean_sq")
      m, sq = mean_sq.call(Cumo::SFloat.cast(x))
      assert { close(sq, [(x * x).sum.to_f], 1.0) }
      assert { close(m, [(x * x).sum.to_f / 1_000_000], 1e-4) }

      z = Cumo::SFloat.new(1_000_000).rand
      in_double = ReductionKernel.new("T x", "T y", "x", "a + b", "y = a", "0", "sum_in_double", reduce_type: "double")
      assert { close(in_double.call(z), [Cumo::DFloat.cast(z).sum.to_f], 0.1) }
    end

    test "a number is seen by the post expression, the reduce expression and the identity whatever the length" do
      scaled = ReductionKernel.new("T p, T x, int32 m", "T y, T z", "x", "a + b", "y = a * m + p; z = a - p", "0", "scaled_sum")
      # No chunk of the first pass reaches the cap, so the second pass has to know it.
      capped = ReductionKernel.new("T x, T cap", "T y", "x", "a + b < cap ? a + b : cap", "y = a", "0", "capped_sum")
      floored = ReductionKernel.new("T x, T least", "T y", "x", "a > b ? a : b", "y = a", "least", "floored_max")
      half = ReductionKernel.new("T x, T s", "float32 y", "x", "a + b", "y = a * (float)s", "0", "half_scaled_sum")
      [8, 1 << 20].each do |size|
        [Cumo::DFloat, Cumo::Int64].each do |type|
          x = type.ones(size, 2)
          y, z = scaled.call(5, x, 3, axis: 0)
          assert_equal([[(size * 3) + 5] * 2, [size - 5] * 2], [y.to_a, z.to_a])
          assert_equal([[size, 1_000_000].min] * 2, capped.call(x, 1_000_000, axis: 0).to_a)
          assert_equal([4, 4], floored.call(x, 4, axis: 0).to_a)
          assert_equal([1, 1], floored.call(x, 0, axis: 0).to_a)
        end
        assert_equal([size * 0.5], half.call(Cumo::HFloat.ones(size), 0.5).to_a)
      end
      assert_equal([2, 2, 2, 1], [scaled, capped, floored, half].map { |k| k.instance_variable_get(:@finals).size })
    end

    test "a number named blockDim does not hide the size of the block" do
      k = ReductionKernel.new("T x, T blockDim", "T y", "x * blockDim", "a + b", "y = a", "0", "named_block_dim")
      [8, 1 << 20].each { |size| assert_equal([size * 3] * 2, k.call(Cumo::Int64.ones(size, 2), 3, axis: 0).to_a) }
      many = k.call(Cumo::Int64.ones(1 << 14, 5), 3, axis: 0)
      assert_equal([3 << 14] * 5, many.to_a)
    end

    test "an input given as a number and then as an NArray takes a second pass of its own" do
      k = ReductionKernel.new("T x, T w", "T y", "x * w", "a + b", "y = a", "0", "weighted_either_way")
      x = Cumo::DFloat.ones(1 << 20)
      assert_equal([2.0 * x.size], k.call(x, 2.0).to_a)
      assert_equal([3.0 * x.size], k.call(x, Cumo::DFloat.new(x.size).fill(3)).to_a)
      assert_equal([4.0 * x.size], k.call(x, 4.0).to_a)
      assert_equal(2, k.instance_variable_get(:@finals).size)
    end

    test "a device does not launch either pass that was compiled for another" do
      k = ReductionKernel.new("T x", "T y", "x", "a + b", "y = a", "0", "sum_on_each")
      x = Cumo::DFloat.ones(1 << 20)
      k.call(x)
      here = %i[@functions @finals].to_h { |name| k.instance_variable_get(name).values.first.then { |f| [f.name, f] } }
      compiled = []
      k.define_singleton_method(:compile) do |_, name = @name|
        compiled << name
        here[name]
      end
      k.call(x)
      assert_equal([], compiled)
      k.define_singleton_method(:current_device) { super() + 1 }
      2.times { assert_equal([x.size], k.call(x).to_a) }
      k.singleton_class.remove_method(:current_device)
      k.call(x)
      assert_equal(%w[sum_on_each sum_on_each_final], compiled)
    end

    test "both passes run on each device" do
      k = ReductionKernel.new("T x", "T y", "x", "a + b", "y = a", "0", "sum_on_every")
      assert_equal([[1 << 20]] * 4, on_each_device { k.call(Cumo::DFloat.ones(1 << 20)).to_a })
    end

    test "the kernel is compiled once per set of types and dimensions left after merging" do
      k = ReductionKernel.new("T x", "T y", "x", "a + b", "y = a", "0", "once")
      x = Cumo::SFloat.new(3, 4).seq
      dims = -> { k.instance_variable_get(:@functions).keys.map(&:last) }
      k.call(x, axis: 0)
      k.call(x)
      k.call(Cumo::SFloat.new(3, 4, 5).seq, axis: [0, 1])
      assert_equal([1], dims.call)
      k.call(x, axis: 1)
      assert_equal([1, 2], dims.call)
      k.call(Cumo::SFloat.new(3, 4, 5).seq, axis: 1)
      assert_equal([1, 2, 3], dims.call)
      k.call(Cumo::DFloat.new(3, 4).seq, axis: 1)
      assert_equal(4, k.instance_variable_get(:@functions).size)
    end
  end
end
