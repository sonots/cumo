# frozen_string_literal: true

require_relative "../test_helper"

module Cumo::CUDA
  class ElementwiseKernelTest < Test::Unit::TestCase
    include CumoDevices

    SQUARED_DIFF = ElementwiseKernel.new("float32 x, float32 y", "float32 z", "z = (x - y) * (x - y)", "squared_diff")
    GENERIC = ElementwiseKernel.new("T x, T y", "T z", "z = (x - y) * (x - y)", "squared_diff_generic")

    test "the operation runs on every element with broadcasting" do
      x = Cumo::SFloat.new(2, 5).seq
      y = Cumo::SFloat.new(5).seq
      assert_equal([[0] * 5, [25] * 5], SQUARED_DIFF.call(x, y).to_a)
      assert_equal([[25, 16, 9, 4, 1], [0, 1, 4, 9, 16]], SQUARED_DIFF.call(x, 5).to_a)
      assert_equal(Cumo::SFloat, SQUARED_DIFF.call(x, 5).class)
    end

    test "a one letter type takes the dtype of the argument" do
      [Cumo::DFloat, Cumo::Int32, Cumo::UInt8, Cumo::Int64].each do |dtype|
        x = dtype.new(6).seq
        y = dtype.new(6).seq(0, 2)
        z = GENERIC.call(x, y)
        assert_equal(dtype, z.class, dtype.to_s)
        assert_equal(((x - y) * (x - y)).to_a, z.to_a, dtype.to_s)
      end
    end

    test "the same letter cannot be two dtypes, and a named type is held to" do
      assert_raise(TypeError) { GENERIC.call(Cumo::SFloat.new(3).seq, Cumo::DFloat.new(3).seq) }
      assert_raise(TypeError) { SQUARED_DIFF.call(Cumo::DFloat.new(3).seq, Cumo::DFloat.new(3).seq) }
      assert_raise(TypeError) { GENERIC.call(Cumo::SFloat.new(3).seq, Cumo::SFloat.new(3).seq, Cumo::DFloat.new(3)) }
    end

    test "an output given after the inputs is written and answered" do
      x = Cumo::SFloat.new(2, 5).seq
      y = Cumo::SFloat.new(5).seq
      z = Cumo::SFloat.new(2, 5)
      assert_same(z, SQUARED_DIFF.call(x, y, z))
      assert_equal([[0] * 5, [25] * 5], z.to_a)
      assert_raise(ArgumentError) { SQUARED_DIFF.call(x, y, Cumo::SFloat.new(5)) }
      assert_raise(ArgumentError) { SQUARED_DIFF.call(x, y, Cumo::SFloat.new(5, 2).transpose) }
      assert_raise(TypeError) { SQUARED_DIFF.call(x, y, 3) }
      assert_raise(ArgumentError) { SQUARED_DIFF.call(x) }
      assert_raise(ArgumentError) { SQUARED_DIFF.call(x, y, z, z) }
    end

    test "each reads what the kernel wrote from its block" do
      y = Cumo::SFloat.new(8).seq
      z = Cumo::SFloat.new(8).fill(-1)
      seen = []
      z.each_with_index do |v, i|
        SQUARED_DIFF.call(y, 1, z) if i.zero?
        seen << v
      end
      assert_equal([-1.0, 0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0], seen)
    end

    test "the output decides a type before the inputs do" do
      k = ElementwiseKernel.new("T x", "S y", "y = x * 2", "double_it")
      y = Cumo::DFloat.new(3)
      assert_same(y, k.call(Cumo::Int32.new(3).seq, y))
      assert_equal([0.0, 2.0, 4.0], y.to_a)
    end

    test "a raw argument is indexed by the operation itself" do
      k = ElementwiseKernel.new("T x, raw T y", "T z", "z = x + y[_ind.size() - i - 1]", "add_reverse")
      x = Cumo::Int32.new(5).seq
      y = Cumo::Int32.new(5).seq(10, 10)
      assert_equal([50, 41, 32, 23, 14], k.call(x, y).to_a)
      all_raw = ElementwiseKernel.new("raw T x", "T z", "z = x[i] * 2", "twice")
      assert_raise(ArgumentError) { all_raw.call(x) }
      assert_equal([0, 2, 4], all_raw.call(x, size: 3).to_a)
      assert_raise(ArgumentError) { k.call(x, y, size: 5) }
    end

    test "a raw output takes any shape, so rows can be added into a larger array" do
      k = ElementwiseKernel.new("T g, raw int64 rows, int64 cols", "raw T out",
                                "atomicAdd(&out[rows[i / cols] * cols + i % cols], g)", "add_rows")
      out = Cumo::SFloat.zeros(6, 3)
      k.call(Cumo::SFloat.ones(4, 3), Cumo::Int64[0, 2, 2, 5], 3, out)
      assert_equal([[1, 1, 1], [0, 0, 0], [2, 2, 2], [0, 0, 0], [0, 0, 0], [1, 1, 1]], out.to_a)
    end

    test "a raw output does not decide the element count" do
      k = ElementwiseKernel.new("raw T x", "raw T y", "y[i] = x[i] * 2", "twice_into_raw")
      x = Cumo::SFloat.new(3).seq
      y = Cumo::SFloat.zeros(3)
      assert_raise_message(/size: has to say/) { k.call(x, y) }
      k.call(x, y, size: 3)
      assert_equal([0.0, 2.0, 4.0], y.to_a)
      assert_equal([0.0, 2.0, 4.0], k.call(x, size: 3).to_a)
    end

    test "a raw output left out is allocated only when size: says how long it is" do
      put_one = ElementwiseKernel.new("T x, raw int64 at", "raw T y", "if (i == 0) y[at[0]] = x", "put_one")
      assert_raise_message("output y is raw, so it has to be given") { put_one.call(Cumo::SFloat[1, 2, 3, 4], Cumo::Int64[2]) }
      fill = ElementwiseKernel.new("T v", "raw T y", "y[i] = v", "fill_raw")
      assert_raise_message(/size: has to say/) { fill.call(1.5) }
      assert_equal([1.5, 1.5], fill.call(1.5, size: 2).to_a)
      both = ElementwiseKernel.new("raw T x", "T y, raw T z", "y = x[i]; z[i] = x[i] * 2", "plain_and_raw")
      y, z = both.call(Cumo::SFloat[1, 2, 3], size: 3)
      assert_equal([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]], [y.to_a, z.to_a])
    end

    test "an input that shares memory with a raw output is read from a copy" do
      k = ElementwiseKernel.new("T x", "raw T y", "y[_ind.size() - 1 - i] = x", "reverse_into_raw")
      n = 1 << 22
      a = Cumo::Int32.new(n).seq
      k.call(a, a)
      assert_equal(0, a.ne(Cumo::Int32.new(n).seq.reverse).count_true.to_i)
      both = ElementwiseKernel.new("T x", "T y, raw T z", "z[_ind.size() - 1 - i] = x", "reverse_into_both")
      b = Cumo::Int32.new(n).seq
      both.call(b, b, b)
      assert_equal(0, b.ne(Cumo::Int32.new(n).seq.reverse).count_true.to_i)
    end

    test "a raw input that shares memory with an output is read from a copy" do
      n = 1 << 22
      into_plain = ElementwiseKernel.new("raw T x", "T y", "y = x[_ind.size() - 1 - i]", "reverse_raw_into_plain")
      a = Cumo::Int32.new(n).seq
      into_plain.call(a, a)
      assert_equal(0, a.ne(Cumo::Int32.new(n).seq.reverse).count_true.to_i)
      into_raw = ElementwiseKernel.new("raw T x", "raw T y", "y[_ind.size() - 1 - i] = x[i]", "reverse_raw_into_raw")
      b = Cumo::Int32.new(n).seq
      into_raw.call(b, b, size: n)
      assert_equal(0, b.ne(Cumo::Int32.new(n).seq.reverse).count_true.to_i)
    end

    test "an input cannot be written and a number is held to its type" do
      assert_raise(CompileError) { ElementwiseKernel.new("T x", "T y", "y = x; x = 99", "writes_input").call(Cumo::SFloat.new(3).seq) }
      assert_raise(CompileError) { ElementwiseKernel.new("raw T x", "T y", "y = x[i]; x[i] = 99", "writes_raw").call(Cumo::SFloat.new(3).seq, size: 3) }
      plus = ElementwiseKernel.new("T x, T c", "T y", "y = x + c", "plus_scalar")
      assert_raise(TypeError) { plus.call(Cumo::Int32[1, 2], 0.9) }
      assert_raise(RangeError) { plus.call(Cumo::UInt8[1, 2], 300) }
      assert_raise(RangeError) { plus.call(Cumo::UInt8[1, 2], -1) }
      assert_raise(RangeError) { plus.call(Cumo::Int32[1, 2], 2**40) }
      assert_raise(RangeError) { plus.call(Cumo::Int64[1, 2], 2**64) }
      assert_nothing_raised { plus.call(Cumo::Int64[1, 2], 2**63 - 1) }
      assert_nothing_raised { plus.call(Cumo::UInt64[1, 2], 2**64 - 1) }
      assert_equal([0, 1], plus.call(Cumo::UInt8[1, 2], 255).to_a)
      assert_equal([3.5, 4.5], plus.call(Cumo::SFloat[1, 2], 2.5).to_a)
      assert_equal([3.0, 4.0], plus.call(Cumo::SFloat[1, 2], 2).to_a)
    end

    test "the 16-bit floats take named types and letters" do
      omit("half arithmetic starts at compute capability 5.3") if Device.new.compute_capability.to_i < 53
      [[Cumo::HFloat, "float16"], [Cumo::BFloat, "bfloat16"]].each do |dtype, name|
        x = dtype.cast([1.5, -2.0, 3.25, 0.5])
        y = dtype.cast([2.0, 4.0, -1.0, 8.0])
        named = ElementwiseKernel.new("#{name} x, #{name} y", "#{name} z", "z = x * y + x", "fma_#{name}")
        z = named.call(x, y)
        assert_equal(dtype, z.class, name)
        assert_equal((x * y + x).to_a, z.to_a, name)
        assert_equal(((x - y) * (x - y)).to_a, GENERIC.call(x, y).to_a, name)
        assert_raise(TypeError) { named.call(Cumo::SFloat[1], Cumo::SFloat[1]) }
      end
    end

    # A scalar is packed on the host, so it has to round the way Cumo does
    # when it casts a Ruby number: ties to even, into the subnormals, and past
    # the largest finite value to infinity.
    test "a number handed to a 16-bit float is rounded the way Cumo rounds it" do
      values = [0.1, 1.0 / 3, -0.0, 1 + 2.0**-11, 1 + 3 * 2.0**-11, 1 + 2.0**-8, 1 + 3 * 2.0**-8,
                2.0**-24, 2.0**-25, 3 * 2.0**-25, 2.0**-133, 3 * 2.0**-134, 65519.0, 65520.0, 3.4e38, 3.5e38,
                -Float::INFINITY, Float::NAN, -Float::NAN, 7, -300]
      [[Cumo::HFloat, "float16"], [Cumo::BFloat, "bfloat16"]].each do |dtype, name|
        echo = ElementwiseKernel.new("#{name} c", "#{name} y", "y = c", "echo_#{name}")
        got = values.map { |v| echo.call(v, size: 1).to_binary }
        assert_equal(dtype.cast(values).to_binary.unpack("S*"), got.join.unpack("S*"), name)
      end
    end

    test "a subclass of a dtype is read as that dtype" do
      sub = Class.new(Cumo::SFloat)
      assert_equal([0, 1, 4], SQUARED_DIFF.call(sub.new(3).seq, 0).to_a)
      assert_equal(Cumo::SFloat, GENERIC.call(sub.new(3).seq, 0).class)
    end

    test "a number goes as a scalar of the declared type, and can be alone with a raw array" do
      k = ElementwiseKernel.new("raw T x, int32 n_add, int64 seed, T scale", "T out",
                                "out = (x[i] + n_add) * scale + seed", "scaled")
      x = Cumo::DFloat.new(3).seq
      assert_equal([(0 + 2) * 0.5 + 2**33, (1 + 2) * 0.5 + 2**33, (2 + 2) * 0.5 + 2**33],
                   k.call(x, 2, 2**33, 0.5, size: 3).to_a)
      k2 = ElementwiseKernel.new("T x, T c", "T y", "y = x + c", "plus_c")
      assert_equal([1.5, 2.5], k2.call(Cumo::DFloat[1, 2], 0.5).to_a)
      assert_equal(Cumo::DFloat, k2.call(Cumo::DFloat[1, 2], 1).class)
      only_numbers = ElementwiseKernel.new("T a, S b", "T y", "y = a + b", "plus")
      assert_equal(Cumo::DFloat, only_numbers.call(1.5, 2, size: 2).class)
      assert_equal(Cumo::Int64, only_numbers.call(1, 2, size: 2).class)
      assert_equal([3, 3], only_numbers.call(1, 2, size: 2).to_a)
    end

    test "the preamble can define what the operation calls, in terms of the placeholder" do
      k = ElementwiseKernel.new("T x", "T y", "y = cube(x)", "cubed",
                                preamble: "__device__ inline T cube(T v) { return v * v * v; }")
      assert_equal([0.0, 1.0, 8.0], k.call(Cumo::DFloat.new(3).seq).to_a)
      assert_equal([0, 1, 8], k.call(Cumo::Int32.new(3).seq).to_a)
    end

    test "several outputs come back as an Array" do
      k = ElementwiseKernel.new("T a, T b", "T s, T d", "s = a + b; d = a - b", "sum_diff")
      s, d = k.call(Cumo::Int32[5, 7], Cumo::Int32[1, 2])
      assert_equal([6, 9], s.to_a)
      assert_equal([4, 5], d.to_a)
    end

    test "an input given as an output keeps its value until the operation is over" do
      sum_diff = ElementwiseKernel.new("T a, T b", "T s, T d", "s = a + b; d = a - b", "sum_diff_inplace")
      types = [Cumo::Int32, Cumo::SFloat, Cumo::DFloat]
      # half arithmetic starts at compute capability 5.3
      types += [Cumo::HFloat, Cumo::BFloat] if Device.new.compute_capability.to_i >= 53
      types.each do |t|
        a = t[5, 7]
        b = t[1, 2]
        sum_diff.call(a, b, a, b)
        assert_equal([[6, 9], [4, 5]], [a.to_a, b.to_a], "#{t} both inputs")
        b = t[1, 2]
        diff = sum_diff.call(t[5, 7], b, b, t.zeros(2))[1]
        assert_equal([[6, 9], [4, 5]], [b.to_a, diff.to_a], "#{t} the second input")
      end

      # a broadcast input takes the kernel that walks the arrays by strides
      a = Cumo::Int32[[5, 7], [8, 9]]
      d = sum_diff.call(a, Cumo::Int32[[1], [2]], a, Cumo::Int32.zeros(2, 2))[1]
      assert_equal([[[6, 8], [10, 11]], [[4, 6], [6, 7]]], [a.to_a, d.to_a])

      twice = ElementwiseKernel.new("T a, T b", "T s", "s = a + b; s = s * a", "twice_inplace")
      a = Cumo::Int32[5, 7]
      twice.call(a, Cumo::Int32[1, 2], a)
      assert_equal([30, 63], a.to_a)
    end

    test "a view is read where it is, whether contiguous or not" do
      base = Cumo::SFloat.new(4, 6).seq
      cols = base[true, (0...6).step(2)]
      assert_equal((cols * cols).to_a, SQUARED_DIFF.call(cols, 0).to_a)
      assert_equal((base.transpose * base.transpose).to_a, SQUARED_DIFF.call(base.transpose, 0).to_a)
      picked = base[[3, 0], true]
      assert_equal((picked * picked).to_a, GENERIC.call(picked, 0).to_a)
      table = Cumo::SFloat.new(3).seq.freeze
      assert_equal([0, 1, 4], SQUARED_DIFF.call(table, 0).to_a)
      assert_raise(FrozenError) { SQUARED_DIFF.call(table, 0, Cumo::SFloat.zeros(3).freeze) }
      zero_dim = Cumo::SFloat.new(2, 3).seq[1, 2]
      assert_equal([[25, 25, 25], [25, 25, 25]], SQUARED_DIFF.call(Cumo::SFloat.zeros(2, 3), zero_dim).to_a)
    end

    test "a reversed, permuted or broadcast view is read through its strides" do
      base = Cumo::DFloat.new(2, 3, 4).seq
      [
        base[true, (2..0).step(-1), (3..0).step(-2)],
        base.transpose(2, 0, 1),
        base[1, true, true].transpose,
        base.reverse(0),
      ].each do |v|
        assert_equal((v * v).to_a, GENERIC.call(v, 0).to_a, v.shape.inspect)
      end
      rows = Cumo::DFloat.new(4, 3).seq.transpose
      col = Cumo::DFloat.new(4).seq(10)
      assert_equal(((rows - col) * (rows - col)).to_a, GENERIC.call(rows, col).to_a)
    end

    test "arrays that walk several dimensions as one give the same answer" do
      x = Cumo::DFloat.new(4, 5, 6).seq
      y = Cumo::DFloat.new(5, 6).seq(1)
      assert_equal(((x - y) * (x - y)).to_a, GENERIC.call(x, y).to_a)
      assert_equal(((x - y[true, 0..0]) * (x - y[true, 0..0])).to_a, GENERIC.call(x, y[true, 0..0]).to_a)
      z = Cumo::DFloat.new(3, 1, 4).seq
      assert_equal(((z - 2) * (z - 2)).to_a, GENERIC.call(z, Cumo::DFloat.new(1, 1, 4).fill(2)).to_a)
      one = Cumo::DFloat.new(1, 1).seq(3)
      assert_equal([[9.0]], GENERIC.call(one, Cumo::DFloat.zeros(1, 1)).to_a)
      r = x.reverse(0)
      assert_equal(((r - y) * (r - y)).to_a, GENERIC.call(r, y).to_a)
      t = x.transpose(0, 2, 1)
      u = Cumo::DFloat.new(4, 6, 5).seq(7)
      assert_equal(((t - u) * (t - u)).to_a, GENERIC.call(t, u).to_a)
    end

    test "arrays laid out end to end run the simple kernel, and a broadcast keeps only the dimensions it needs" do
      k = ElementwiseKernel.new("T x, T y", "T z", "z = x + y", "collapse_probe")
      kinds = -> { k.instance_variable_get(:@functions).keys.map(&:last) }
      k.call(Cumo::SFloat.new(4, 5, 6).seq, Cumo::SFloat.new(4, 5, 6).seq)
      k.call(Cumo::SFloat.new(4, 1, 6).seq, Cumo::SFloat.new(4, 1, 6).seq)
      k.call(Cumo::SFloat.new(1, 1).seq, Cumo::SFloat.new(1, 1).seq)
      assert_equal([:simple], kinds.call)
      k.call(Cumo::SFloat.new(4, 5, 6).seq, Cumo::SFloat.new(5, 6).seq)
      assert_equal([:simple, 2], kinds.call)
      k.call(Cumo::SFloat.new(4, 5, 6).seq, Cumo::SFloat.new(4, 1, 6).seq)
      assert_equal([:simple, 2, 3], kinds.call)
    end

    def empty_pool
      GC.start
      MemoryPool.free_all_blocks
    end

    def pool_growth
      empty_pool
      before = MemoryPool.total_bytes
      yield
      Runtime.cudaDeviceSynchronize
      MemoryPool.total_bytes - before
    end

    test "a reversed or stepped view is read where it is, and a transposed or index view is copied first" do
      omit("needs the memory pool to count with") unless MemoryPool.enabled?
      omit_unless_total_bytes_counts_arrays
      empty_pool
      base = Cumo::SFloat.new(256, 256).seq
      out = Cumo::SFloat.new(256, 256)
      SQUARED_DIFF.call(base.reverse(1), 0, out)
      assert_equal(0, pool_growth { SQUARED_DIFF.call(base.reverse(1), 0, out) }, "reversed")
      wide = Cumo::SFloat.new(256, 512).seq
      assert_equal(0, pool_growth { SQUARED_DIFF.call(wide[true, (0...512).step(2)], 0, out) }, "stepped")
      assert_operator(pool_growth { SQUARED_DIFF.call(base.transpose, 0, out) }, :>=, 256 * 256 * 4, "transposed")
      assert_equal((base.transpose * base.transpose).to_a, out.to_a)
      stacked = Cumo::SFloat.new(3, 256, 256).seq
      assert_operator(pool_growth { SQUARED_DIFF.call(stacked[1, true, true].transpose, 0, out) }, :>=, 256 * 256 * 4, "a layer transposed")
      assert_equal((stacked[1, true, true].transpose * stacked[1, true, true].transpose).to_a, out.to_a)
      frozen = base.dup.freeze
      assert_equal(0, pool_growth { SQUARED_DIFF.call(frozen, 0, out) }, "frozen")
      assert_equal(0, pool_growth { SQUARED_DIFF.call(out, 0, out) }, "the output itself, element for element")
      picked = base[Cumo::Int32.new(256).seq(255, -1), true]
      assert_operator(pool_growth { SQUARED_DIFF.call(picked, 0, out) }, :>=, 256 * 256 * 4, "index")
      assert_equal((picked * picked).to_a, out.to_a)
    end

    test "a raw input is copied only when it shares memory with an output" do
      omit("needs the memory pool to count with") unless MemoryPool.enabled?
      omit_unless_total_bytes_counts_arrays
      empty_pool
      twice = ElementwiseKernel.new("raw T x", "T y", "y = x[i] * 2", "twice_from_raw")
      a = Cumo::SFloat.new(2, 1 << 16).seq
      twice.call(a[0, true], a[1, true])
      assert_equal(0, pool_growth { twice.call(a[0, true], a[1, true]) }, "apart")
      assert_operator(pool_growth { twice.call(a[1, true], a[1, true]) }, :>=, (1 << 16) * 4, "the same row")
    end

    test "an input that shares memory with the output is read before it is written" do
      copy = ElementwiseKernel.new("T x", "T y", "y = x", "copy_in_place")
      a = Cumo::SFloat.new(1 << 20).seq
      copy.call(a.reverse(0), a)
      assert_equal(Cumo::SFloat.new(1 << 20).seq.reverse(0).to_a, a.to_a)
      b = Cumo::SFloat.new(1024, 1024).seq
      copy.call(b.transpose, b)
      assert_equal(Cumo::SFloat.new(1024, 1024).seq.transpose.to_a, b.to_a)
      c = Cumo::SFloat.new(1 << 20).seq
      copy.call(c[0...(1 << 19)], c[(1 << 19)..])
      assert_equal((0...(1 << 19)).map(&:to_f) * 2, c.to_a)
      d = Cumo::SFloat.new(1 << 16).seq
      copy.call(d[0..0], d)
      assert_equal([0.0] * (1 << 16), d.to_a)
      e = Cumo::SFloat.new(1 << 20).seq
      plus = ElementwiseKernel.new("T x", "T y", "y = x + 1", "plus_one_in_place")
      plus.call(e, e)
      assert_equal((1..(1 << 20)).map(&:to_f), e.to_a)
    end

    test "kmeans' var_kernel broadcasts the (N, 1) samples against the (1, K) centers" do
      k = ElementwiseKernel.new("T x0, T x1, T c0, T c1", "T out",
                                "out = (x0 - c0) * (x0 - c0) + (x1 - c1) * (x1 - c1)", "var_kernel")
      x = Cumo::SFloat.new(50, 2).rand
      c = Cumo::SFloat.new(3, 2).rand
      got = k.call(x[true, :new, 0], x[true, :new, 1], c[:new, true, 0], c[:new, true, 1])
      want = (x[true, :new, 0] - c[:new, true, 0])**2 + (x[true, :new, 1] - c[:new, true, 1])**2
      assert_equal([50, 3], got.shape)
      assert { (got - want).abs.max < 1e-6 }
    end

    test "an empty array answers an empty output without a launch" do
      z = SQUARED_DIFF.call(Cumo::SFloat.new(0, 3), Cumo::SFloat.new(3))
      assert_equal([0, 3], z.shape)
    end

    test "the kernel is compiled once per set of types and shapes" do
      k = ElementwiseKernel.new("T x, T y", "T z", "z = x + y", "add_once")
      k.call(Cumo::SFloat.new(4).seq, Cumo::SFloat.new(4).seq)
      k.call(Cumo::SFloat.new(4).seq, Cumo::SFloat.new(4).seq)
      assert_equal(1, k.instance_variable_get(:@functions).size)
      k.call(Cumo::SFloat.new(4).seq, 1)
      assert_equal(2, k.instance_variable_get(:@functions).size)
      k.call(Cumo::SFloat.new(2, 4).seq, Cumo::SFloat.new(4).seq)
      assert_equal(3, k.instance_variable_get(:@functions).size)
      k.call(Cumo::DFloat.new(4).seq, Cumo::DFloat.new(4).seq)
      assert_equal(4, k.instance_variable_get(:@functions).size)
    end

    test "a device does not launch what was compiled for another" do
      k = ElementwiseKernel.new("T x", "T y", "y = x * 2", "double_on_each")
      x = Cumo::SFloat[1, 2]
      k.call(x)
      here = k.instance_variable_get(:@functions).values.first
      compiled = 0
      k.define_singleton_method(:compile) do |*|
        compiled += 1
        here
      end
      k.call(x)
      assert_equal(0, compiled)
      k.define_singleton_method(:current_device) { super() + 1 }
      2.times { assert_equal([2, 4], k.call(x).to_a) }
      k.singleton_class.remove_method(:current_device)
      k.call(x)
      assert_equal(1, compiled)
    end

    test "a kernel runs on each device" do
      k = ElementwiseKernel.new("T x", "T y", "y = x * 2", "double_on_every")
      assert_equal([[2, 4]] * 4, on_each_device { k.call(Cumo::SFloat[1, 2]).to_a })
    end

    test "what cannot be a kernel argument is refused" do
      x = Cumo::SFloat.new(3).seq
      assert_raise(TypeError) { GENERIC.call(Cumo::Bit.new(3), Cumo::Bit.new(3)) }
      assert_raise(TypeError) { GENERIC.call(Cumo::SComplex.new(3), Cumo::SComplex.new(3)) }
      assert_raise(TypeError) { GENERIC.call(Cumo::RObject.new(3), Cumo::RObject.new(3)) }
      assert_raise(TypeError) { GENERIC.call(x, "3") }
      assert_raise(TypeError) { GENERIC.call(x, nil) }
      assert_raise(ArgumentError) { SQUARED_DIFF.call(Cumo::SFloat.new(2, 3), Cumo::SFloat.new(2)) }
    end

    test "a definition that cannot be compiled is refused when it is written" do
      assert_raise(ArgumentError) { ElementwiseKernel.new("T x", "T y", "y = x", "bad name") }
      assert_raise(ArgumentError) { ElementwiseKernel.new("float x", "T y", "y = x", "k") }
      assert_raise(ArgumentError) { ElementwiseKernel.new("T i", "T y", "y = i", "k") }
      assert_raise(ArgumentError) { ElementwiseKernel.new("T n", "T y", "y = n", "k") }
      assert_nothing_raised { ElementwiseKernel.new("T n_items, T index", "T y", "y = n_items + index", "k") }
      assert_raise(ArgumentError) { ElementwiseKernel.new("T _x", "T y", "y = _x", "k") }
      assert_raise(ArgumentError) { ElementwiseKernel.new("const T x", "T y", "y = x", "k") }
      assert_raise(ArgumentError) { ElementwiseKernel.new("T", "T y", "y = 1", "k") }
      assert_raise(ArgumentError) { ElementwiseKernel.new("1 x", "T y", "y = x", "k") }
      assert_raise(ArgumentError) { ElementwiseKernel.new("i x", "i y", "y = x", "k") }
      assert_raise(CompileError) { ElementwiseKernel.new("T x", "T y", "y = x +", "k").call(Cumo::SFloat.new(2)) }
    end
  end
end
