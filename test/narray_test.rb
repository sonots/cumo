# frozen_string_literal: true

require "json"
require "objspace"
require_relative "test_helper"

class NArrayTest < Test::Unit::TestCase
  include CumoChildProcess

  types = [
    Cumo::DFloat,
    Cumo::SFloat,
    Cumo::HFloat,
    Cumo::BFloat,
    Cumo::DComplex,
    Cumo::SComplex,
    Cumo::Int64,
    Cumo::Int32,
    Cumo::Int16,
    Cumo::Int8,
    Cumo::UInt64,
    Cumo::UInt32,
    Cumo::UInt16,
    Cumo::UInt8,
  ]
  float_types = [
    Cumo::DFloat,
    Cumo::DComplex,
  ]
  store_types = types + [Cumo::RObject]
  operand_types = types.dup

  if ENV['DTYPE']
    types.select! { |type| type.to_s.downcase.include?(ENV['DTYPE'].downcase) }
    float_types.select! { |type| type.to_s.downcase.include?(ENV['DTYPE'].downcase) }
    store_types.select! { |type| type.to_s.downcase.include?(ENV['DTYPE'].downcase) }
  end

  def setup
    Cumo::NArray.srand(0)
  end

  types.each do |dtype|
    test dtype do
      assert { dtype < Cumo::NArray }
    end

    # A permutation that leaves no pair of axes ndloop can merge, so the kernel
    # sees the full ndim and picks the accessor for it.
    test "#{dtype}, a view permuted past the optimized indexer ndim" do
      (5..8).each do |nd|
        shape = Array.new(nd) { |i| i.even? ? 2 : 3 }
        perm = (1...nd).step(2).to_a + (0...nd).step(2).to_a
        v = dtype.new(*shape).seq.transpose(*perm)
        assert { !v.contiguous? }
        assert { v.dup.to_a == v.to_a }
        assert { (v + v).to_a == (v.dup + v.dup).to_a }
        assert { (-v).to_a == (-v.dup).to_a }
      end
    end

    test "#{dtype}[]" do
      a = dtype[]

      assert { a[true].shape == [0] }
      assert_raise(RangeError) { a[1..-1] }

      assert { a.size == 0 }
      assert { a.ndim == 1 }
      assert { a.shape == [0] }
      assert { !a.inplace? }
      assert { a.row_major? }
      assert { !a.column_major? }
      assert { a.host_order? }
      assert { !a.byte_swapped? }
      assert { a == [] }
      assert { a.to_a == [] }
      assert { a.to_a.is_a?(Array) }
      assert { a.dup == a }
      assert { a.clone == a }
      assert { a.dup.object_id != a.object_id }
      assert { a.clone.object_id != a.object_id }
    end

    types.each do |other_dtype|
      next if dtype == other_dtype

      test "#{dtype}[] == #{other_dtype}[]" do
        assert { dtype[] == other_dtype[] }
      end
    end

    test "#{dtype},free" do
      a = dtype[1, 2, 3, 5, 7, 11]
      assert { a.free }
      assert { !a.free } # return false if already freed
    end

    procs = [
      [proc { |tp, a| tp[*a] }, ""],
      [proc { |tp, a| tp[*a][true] }, "[true]"],
      [proc { |tp, a| tp[*a][0..-1] }, "[0..-1]"]
    ]
    procs.each do |init, ref|

      test "#{dtype},[1,2,3,5,7,11]#{ref}" do
        src = [1, 2, 3, 5, 7, 11]
        a = init.call(dtype, src)

        assert { a.is_a?(dtype) }
        assert { a.size == 6 }
        assert { a.ndim == 1 }
        assert { a.shape == [6] }
        assert { !a.inplace? }
        assert { a.row_major? }
        assert { !a.column_major? }
        assert { a.host_order? }
        assert { !a.byte_swapped? }
        assert { a == [1, 2, 3, 5, 7, 11] }
        assert { a.to_a == [1, 2, 3, 5, 7, 11] }
        assert { a.to_a.is_a?(Array) }
        assert { a.dup == a }
        assert { a.clone == a }
        assert { a.dup.object_id != a.object_id }
        assert { a.clone.object_id != a.object_id }

        assert { a.eq([1, 1, 3, 3, 7, 7]) == [1, 0, 1, 0, 1, 0] }
        assert { a[3..4] == [5, 7] }
        assert { a[5] == 11 }
        assert { a[5].size == 1 }
        assert { a[-1] == 11 }

        assert { a.at([3, 4]) == [5, 7] }
        assert { a.view.at([3, 4]) == [5, 7] }
        assert { a[2..-1].at([1, 2]) == [5, 7] }
        assert { a.at(Cumo::Int32.cast([3, 4])) == [5, 7] }
        assert { a.view.at(Cumo::Int32.cast([3, 4])) == [5, 7] }
        assert { a.at(3..4) == [5, 7] }
        assert { a.view.at(3..4) == [5, 7] }
        assert { a.at([5]) == [11] }
        assert { a.view.at([5]) == [11] }
        assert { a.at([-1]) == [11] }
        assert { a.view.at([-1]) == [11] }

        # a reversed view takes the negative-stride path, where the accumulator
        # was read in place of the subscript for every dimension but the last
        b = dtype.new(4, 5).seq
        [b, b.reverse(0), b.reverse(1), b.reverse, b.transpose.reverse(0)].each_with_index do |v, i|
          rows = v.to_a
          assert(v.at([1, 2], [0, 1]).to_a == [rows[1][0], rows[2][1]], "at on view #{i}")
        end
        c = b.reverse(0)
        c.at([1, 2], [0, 1]).store(99)
        assert { c.to_a[1][0] == 99 }
        assert { c.to_a[2][1] == 99 }
        assert { b.to_a.flatten.count(99) == 2 }

        assert { a[(0..-1).each] == [1, 2, 3, 5, 7, 11] }
        assert { a[(0...-1).each] == [1, 2, 3, 5, 7] }

        assert { a[0.step(-1)] == [1, 2, 3, 5, 7, 11] }
        assert { a[0.step(4)] == [1, 2, 3, 5, 7] }
        assert { a[-5.step(-1)] == [2, 3, 5, 7, 11] }
        assert { a[0.step(-1, 2)] == [1, 3, 7] }
        assert { a[0.step(4, 2)] == [1, 3, 7] }
        assert { a[-5.step(-1, 2)] == [2, 5, 11] }

        assert { a[0.step] == [1, 2, 3, 5, 7, 11] }
        assert { a[-5.step] == [2, 3, 5, 7, 11] }
        assert { a[(0..).step(2)] == [1, 3, 7] }
        assert { a[(0...).step(2)] == [1, 3, 7] }
        assert { a[(-5..).step(2)] == [2, 5, 11] }
        assert { a[(-5...).step(2)] == [2, 5, 11] }
        assert { a[(0..) % 2] == [1, 3, 7] }
        assert { a[(0...) % 2] == [1, 3, 7] }
        assert { a[(-5..) % 2] == [2, 5, 11] }
        assert { a[(-5...) % 2] == [2, 5, 11] }

        assert { a[(0..-1).step(2)] == [1, 3, 7] }
        assert { a[(0...-1).step(2)] == [1, 3, 7] }
        assert { a[(0..4).step(2)] == [1, 3, 7] }
        assert { a[(0...4).step(2)] == [1, 3] }
        assert { a[(-5..-1).step(2)] == [2, 5, 11] }
        assert { a[(-5...-1).step(2)] == [2, 5] }
        assert { a[(0..-1) % 2] == [1, 3, 7] }
        assert { a[(0...-1) % 2] == [1, 3, 7] }
        assert { a[(0..4) % 2] == [1, 3, 7] }
        assert { a[(0...4) % 2] == [1, 3] }
        assert { a[(-5..-1) % 2] == [2, 5, 11] }
        assert { a[(-5...-1) % 2] == [2, 5] }
        assert { a[[4, 3, 0, 1, 5, 2]] == [7, 5, 1, 2, 11, 3] }
        assert { a[[3]] == [5] }
        assert { a[[3]].shape == [1] }
        assert { a[[-3]] == [5] }
        assert { a[Cumo::Int32.cast([3])] == [5] }
        assert { a[2..-1][[1]] == [5] }
        assert { a.reverse == [11, 7, 5, 3, 2, 1] }
        assert { a.sum == 29 }
        # bfloat16 keeps seven mantissa bits to binary16's ten, so it is the
        # coarser of the two wherever a tolerance has to name them.
        tol = dtype == Cumo::BFloat ? 5e-2 : dtype == Cumo::HFloat ? 1e-2 : 1e-6
        assert { (a.mean.extract_cpu - 29.0 / 6).abs < tol }
        if float_types.include?(dtype)
          assert { a.mean == 29.0 / 6 }
          assert_in_delta(13.766666666666667, a.var.extract_cpu, 1e-13)
          assert_in_delta(3.710345895825168, a.stddev.extract_cpu, 1e-13)
          assert_in_delta(5.901977069875258, a.rms.extract_cpu, 1e-13)
        end
        assert { a.dup.fill(12) == [12] * 6 }
        assert { (a + 1) == [2, 3, 4, 6, 8, 12] }
        assert { (a - 1) == [0, 1, 2, 4, 6, 10] }
        assert { (a * 3) == [3, 6, 9, 15, 21, 33] }
        assert { (a / 0.5) == [2, 4, 6, 10, 14, 22] }
        assert { (-a) == [-1, -2, -3, -5, -7, -11] }
        assert { (a**2) == [1, 4, 9, 25, 49, 121] }
        assert { a.swap_byte.swap_byte == [1, 2, 3, 5, 7, 11] }

        assert { a.contiguous? }
        assert { a.transpose.contiguous? }

        if dtype == Cumo::DComplex || dtype == Cumo::SComplex
          assert { a.real == src }
          assert { a.imag == [0] * 6 }
          assert { a.conj == src }
          assert { a.angle == [0] * 6 }
        else
          assert { a.min == 1 }
          assert { a.max == 11 }
          assert { a.min_index == 0 }
          assert { a.max_index == 5 }
          assert { (a >= 3) == [0, 0, 1, 1, 1, 1] }
          assert { (a >  3) == [0, 0, 0, 1, 1, 1] }
          assert { (a <= 3) == [1, 1, 1, 0, 0, 0] }
          assert { (a <  3) == [1, 1, 0, 0, 0, 0] }
          assert { (a.eq 3) == [0, 0, 1, 0, 0, 0] }
          assert { a.sort == src }
          assert { a.sort_index == (0..5).to_a }
          assert { a.median == 4 }
          assert { dtype.maximum(a, 12 - a) == [11, 10, 9, 7, 7, 11] }
          assert { dtype.minimum(a, 12 - a) == [1, 2, 3, 5, 5, 1] }
          assert { dtype.maximum(a, 5) == [5, 5, 5, 5, 7, 11] }
          assert { dtype.minimum(a, 5) == [1, 2, 3, 5, 5, 5] }
        end
      end
    end

    test "#{dtype},[1..4]" do
      assert { dtype[1..4] == [1, 2, 3, 4] }
    end

    test "#{dtype},[-4..-1]" do
      assert { dtype[-4..-1] == [-4, -3, -2, -1] }
    end

    test "#{dtype},[1.step(4)]" do
      assert { dtype[1.step(4)] == [1, 2, 3, 4] }
    end

    test "#{dtype},[-4.step(-1)]" do
      assert { dtype[-4.step(-1)] == [-4, -3, -2, -1] }
    end

    test "#{dtype},[1.step(4, 2)]" do
      assert { dtype[1.step(4, 2)] == [1, 3] }
    end

    test "#{dtype},[-4.step(-1, 2)]" do
      assert { dtype[-4.step(-1, 2)] == [-4, -2] }
    end

    test "#{dtype},[(-4..-1).step(2)]" do
      assert { dtype[(-4..-1).step(2)] == [-4, -2] }
    end

    test "#{dtype},[(1..4) % 2]" do
      assert { dtype[(1..4) % 2] == [1, 3] }
    end

    test "#{dtype},[(-4..-1) % 2]" do
      assert { dtype[(-4..-1) % 2] == [-4, -2] }
    end

    #test "#{dtype}.seq(5)" do
    #  assert { dtype.seq(5) == [0,1,2,3,4] }
    #end

    procs2 = [
      [proc { |tp, src| tp[*src] }, ""],
      [proc { |tp, src| tp[*src][true, true] }, "[true,true]"],
      [proc { |tp, src| tp[*src][0..-1, 0..-1] }, "[0..-1,0..-1]"]
    ]

    procs2.each do |init, ref|

      test "#{dtype},[[1,2,3],[5,7,11]]#{ref}" do
        src = [[1, 2, 3], [5, 7, 11]]
        a = init.call(dtype, src)

        assert { a.is_a?(dtype) }
        assert { a.size == 6 }
        assert { a.ndim == 2 }
        assert { a.shape == [2, 3] }
        assert { !a.inplace? }
        assert { a.row_major? }
        assert { !a.column_major? }
        assert { a.host_order? }
        assert { !a.byte_swapped? }
        assert { a == src }
        assert { a.to_a == src }
        assert { a.to_a.is_a?(Array) }

        assert { a.eq([[1, 1, 3], [3, 7, 7]]) == [[1, 0, 1], [0, 1, 0]] }
        assert { a[5] == 11 }
        assert { a[-1] == 11 }
        assert { a[1, 0] == src[1][0] }
        assert { a[1, 1] == src[1][1] }
        assert { a[1, 2] == src[1][2] }
        assert { a[3..4] == [5, 7] }
        assert { a[0, 1..2] == [2, 3] }

        assert { a.at([0, 1], [1, 2]) == [2, 11] }
        assert { a.view.at([0, 1], [1, 2]) == [2, 11] }
        assert { a.at([0, 1], (0..2) % 2) == [1, 11] }
        assert { a.view.at([0, 1], (0..2) % 2) == [1, 11] }
        assert { a.at((0..1) % 1, [0, 2]) == [1, 11] }
        assert { a.view.at((0..1) % 1, [0, 2]) == [1, 11] }
        assert { a.at(Cumo::Int32.cast([0, 1]), Cumo::Int32.cast([1, 2])) == [2, 11] }
        assert { a.view.at(Cumo::Int32.cast([0, 1]), Cumo::Int32.cast([1, 2])) == [2, 11] }
        assert { a[[0, 1], [0, 2]].at([0, 1], [0, 1]) == [1, 11] }
        assert { a[[0, 1], (0..2) % 2].at([0, 1], [0, 1]) == [1, 11] }
        assert { a[(0..1) % 1, [0, 2]].at([0, 1], [0, 1]) == [1, 11] }
        assert { a[(0..1) % 1, (0..2) % 2].at([0, 1], [0, 1]) == [1, 11] }

        assert { a[0, :*] == src[0] }
        assert { a[1, :*] == src[1] }
        assert { a[:*, 1] == [src[0][1], src[1][1]] }
        assert { a[true, [2, 0, 1]] == [[3, 1, 2], [11, 5, 7]] }
        assert { a.reshape(3, 2) == [[1, 2], [3, 5], [7, 11]] }
        assert { a.reshape(3, nil) == [[1, 2], [3, 5], [7, 11]] }
        assert { a.reshape(nil, 2) == [[1, 2], [3, 5], [7, 11]] }
        assert { a.transpose == [[1, 5], [2, 7], [3, 11]] }
        assert { a.transpose(1, 0) == [[1, 5], [2, 7], [3, 11]] }
        assert { a.triu == [[1, 2, 3], [0, 7, 11]] }
        assert { a.tril == [[1, 0, 0], [5, 7, 0]] }
        assert { a.reverse == [[11, 7, 5], [3, 2, 1]] }
        assert { a.reverse(0, 1) == [[11, 7, 5], [3, 2, 1]] }
        assert { a.reverse(1, 0) == [[11, 7, 5], [3, 2, 1]] }
        assert { a.reverse(0) == [[5, 7, 11], [1, 2, 3]] }
        assert { a.reverse(1) == [[3, 2, 1], [11, 7, 5]] }

        assert { a.sum == 29 }
        assert { a.sum(0) == [6, 9, 14] } # rubocop:disable Style/RedundantArgument -- 0 is an axis
        assert { a.sum(1) == [6, 23] }
        assert { a.prod == 2310 }
        assert { a.prod(0) == [5, 14, 33] }
        assert { a.prod(1) == [6, 385] }
        if float_types.include?(dtype)
          assert { a.mean == 29.0 / 6 }
          assert { a.mean(0) == [3, 4.5, 7] }
          assert { a.mean(1) == [2, 23.0 / 3] }
        end

        assert { a.contiguous? }
        assert { a.reshape(3, 2).contiguous? }
        assert { a[true, 1..2].contiguous? == false }
        assert { a.transpose.contiguous? == false }
        assert { a.fortran_contiguous? == false }
        assert { a.transpose.fortran_contiguous? }
        assert { a.transpose.transpose.fortran_contiguous? == false }
        assert { a.reshape(3, 2).fortran_contiguous? == false }
        assert { a.reshape(3, 2).transpose.fortran_contiguous? }
        assert { a[true, 1..2].fortran_contiguous? == false }
        assert { a[true, 1..2].transpose.fortran_contiguous? == false }

        if dtype == Cumo::DComplex || dtype == Cumo::SComplex
          assert { a.real == src }
          assert { a.imag == [[0] * 3] * 2 }
          assert { a.conj == src }
          assert { a.angle == [[0] * 3] * 2 }
        else
          assert { a.min == 1 }
          assert { a.max == 11 }
          assert { a.min_index == 0 }
          assert { a.min_index(axis: 1) == [0, 3] }
          assert { a.min_index(axis: 0) == [0, 1, 2] }
          assert { a.max_index(axis: 1) == [2, 5] }
          assert { a.max_index(axis: 0) == [3, 4, 5] }
          assert { a.argmin == 0 }
          assert { a.argmax == 5 }
          assert { a.argmin(axis: 1) == [0, 0] }
          assert { a.argmin(axis: 0) == [0, 0, 0] }
          assert { a.argmax(axis: 1) == [2, 2] }
          assert { a.argmax(axis: 0) == [1, 1, 1] }
          assert { (a >= 3) == [[0, 0, 1], [1, 1, 1]] }
          assert { (a >  3) == [[0, 0, 0], [1, 1, 1]] }
          assert { (a <= 3) == [[1, 1, 1], [0, 0, 0]] }
          assert { (a <  3) == [[1, 1, 0], [0, 0, 0]] }
          assert { (a.eq 3) == [[0, 0, 1], [0, 0, 0]] }
          assert { a[a.ne 3] == [1, 2, 5, 7, 11] }
          assert { a[a[true, 2] < 5, true] == [[1, 2, 3]] }
          assert { a[true, a[1, true] > 5] == [[2, 3], [7, 11]] }
          assert { a[:*, (a[0, :*] % 2).eq(1)] == [[1, 3], [5, 11]] }
          assert { a.sort == src }
          assert { a.sort_index == [[0, 1, 2], [3, 4, 5]] }
          assert { a.percentile(0) == 1.0 }
          assert { a.percentile(50) == 4.0 }
          assert { a.percentile(90) == 9.0 }
          assert { a.percentile(100) == 11.0 }
          assert { a.percentile(0, axis: 0) == [1, 2, 3] }
          assert { a.percentile(50, axis: 0) == [3, 4.5, 7] }
          assert { a.percentile(90, axis: 0) == [4.6, 6.5, 10.2] }
          assert { a.percentile(100, axis: 0) == [5, 7, 11] }
          assert { a.percentile(0, axis: 1) == [1, 5] }
          assert { a.percentile(50, axis: 1) == [2, 7] }
          assert { a.percentile(90, axis: 1) == [2.8, 10.2] }
          assert { a.percentile(100, axis: 1) == [3, 11] }
        end
        assert { a.dup.fill(12) == [[12] * 3] * 2 }
        assert { (a + 1) == [[2, 3, 4], [6, 8, 12]] }
        assert { (a + [1, 2, 3]) == [[2, 4, 6], [6, 9, 14]] }
        assert { (a - 1) == [[0, 1, 2], [4, 6, 10]] }
        assert { (a - [1, 2, 3]) == [[0, 0, 0], [4, 5, 8]] }
        assert { (a * 3) == [[3, 6, 9], [15, 21, 33]] }
        assert { (a * [1, 2, 3]) == [[1, 4, 9], [5, 14, 33]] }
        assert { (a / 0.5) == [[2, 4, 6], [10, 14, 22]] }
        assert { (-a) == [[-1, -2, -3], [-5, -7, -11]] }
        assert { (a**2) == [[1, 4, 9], [25, 49, 121]] }
        assert { (dtype[[1, 0], [0, 1]].dot dtype[[4, 1], [2, 2]]) == [[4, 1], [2, 2]] }
        assert { a.swap_byte.swap_byte == src }
      end

      test "#{dtype},[[1,2,3],[5,7,11]]#{ref},aset[]=" do
        src = [[1, 2, 3], [5, 7, 11]]

        a = init.call(dtype, src)
        a[5] = 13
        assert { a[5] == 13 }

        a = init.call(dtype, src)
        a[-1] = 13
        assert { a[-1] == 13 }

        a = init.call(dtype, src)
        a[1, 0] = 13
        assert { a[1, 0] == 13 }

        a = init.call(dtype, src)
        a[1, 1] = 13
        assert { a[1, 1] == 13 }

        a = init.call(dtype, src)
        a[1, 2] = 13
        assert { a[1, 2] == 13 }

        a = init.call(dtype, src)
        a[3..4] = [13, 13]
        assert { a[3..4] == [13, 13] }

        a = init.call(dtype, src)
        a[0, 1..2] = [13, 13]
        assert { a[0, 1..2] == [13, 13] }

        a = init.call(dtype, src)
        a[0, :*] = [13, 13, 13]
        assert { a[0, :*] == [13, 13, 13] }

        a = init.call(dtype, src)
        a[1, :*] = [13, 13, 13]
        assert { a[1, :*] == [13, 13, 13] }

        a = init.call(dtype, src)
        a[:*, 1] = [13, 13]
        assert { a[:*, 1] == [13, 13] }

        a = init.call(dtype, src)
        a[5] = dtype.cast(13)
        assert { a[5] == 13 }
        assert { a[5] == dtype.cast(13) }

        a = init.call(dtype, src)
        a[1, 1] = dtype.cast(13)
        assert { a[1, 1] == 13 }
        assert { a[1, 1] == dtype.cast(13) }

        a = init.call(dtype, src)
        a[3..4] = dtype.cast([13, 13])
        assert { a[3..4] == [13, 13] }
        assert { a[3..4] == dtype.cast([13, 13]) }

        a = init.call(dtype, src)
        a[:*, 1] = dtype.cast([13, 13])
        assert { a[:*, 1] == [13, 13] }
        assert { a[:*, 1] == dtype.cast([13, 13]) }

        a = init.call(dtype, src)
        v = a[0, false]
        v[0] = 13
        assert { v == [13, 2, 3] }
        assert { a == [[13, 2, 3], [5, 7, 11]] }

        a = init.call(dtype, src)
        v = a[1, false]
        v[0] = 13
        assert { v == [13, 7, 11] }
        assert { a == [[1, 2, 3], [13, 7, 11]] }

        a = init.call(dtype, src)
        a[[1, 2, 3]] = 13
        assert { a[[1, 2, 3]] == [13, 13, 13] }
        assert { a == [[1, 13, 13], [13, 7, 11]] }

        a = init.call(dtype, src)
        a[1, [0, 2]] = [13, 13]
        assert { a[1, [0, 2]] == [13, 13] }
        assert { a == [[1, 2, 3], [13, 7, 13]] }

        a = init.call(dtype, src)
        a[1, true] = 13
        assert { a[1, true] == [13, 13, 13] }
        assert { a == [[1, 2, 3], [13, 13, 13]] }
      end

    end

    test "#{dtype},[[[1,2],[3,4]],[[5,6],[7,8]]]" do
      arr = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
      a = dtype[*arr]

      assert { a[0, 1, 1] == 4 }
      assert { a[:rest] == a }
      assert { a[0, :rest] == [[1, 2], [3, 4]] }
      assert { a[0, false] == [[1, 2], [3, 4]] }
      assert { a[0, 1, :rest] == [3, 4] }
      assert { a[0, 1, false] == [3, 4] }
      assert { a[:rest, 0] == [[1, 3], [5, 7]] }
      assert { a[:rest, 0, 1] == [2, 6] }
      assert { a[1, :rest, 0] == [5, 7] }
      assert { a[1, 1, :rest, 0] == 7 }
      assert_raise(IndexError) { a[1, 1, 1, 1, :rest] }
      assert_raise(IndexError) { a[1, 1, 1, :rest, 1] }
      assert_raise(IndexError) { a[:rest, 1, :rest, 0] }

      assert { a.transpose == [[[1, 5], [3, 7]], [[2, 6], [4, 8]]] }
      assert { a.transpose(2, 1, 0) == [[[1, 5], [3, 7]], [[2, 6], [4, 8]]] }
      assert { a.transpose(0, 2, 1) == [[[1, 3], [2, 4]], [[5, 7], [6, 8]]] }

      assert { a.contiguous? }
      assert { a.transpose.contiguous? == false }
      assert { a.fortran_contiguous? == false }
      assert { a.transpose.fortran_contiguous? }
      assert { a.transpose.transpose.fortran_contiguous? == false }
      assert { a.transpose(0, 2, 1).fortran_contiguous? == false }
      assert { a.reshape(2, 4).fortran_contiguous? == false }
      assert { a.reshape(2, 4).transpose.fortran_contiguous? }

      assert { a.at([0, 1], [1, 0], [0, 1]) == [3, 6] }
      assert { a.view.at([0, 1], [1, 0], [0, 1]) == [3, 6] }

      assert { a.transpose == [[[1, 5], [3, 7]], [[2, 6], [4, 8]]] }
      assert { a.transpose(2, 1, 0) == [[[1, 5], [3, 7]], [[2, 6], [4, 8]]] }
      assert { a.transpose(0, 2, 1) == [[[1, 3], [2, 4]], [[5, 7], [6, 8]]] }

      assert { a.reverse == [[[8, 7], [6, 5]], [[4, 3], [2, 1]]] }
      assert { a.reverse(0, 1, 2)    == [[[8, 7], [6, 5]], [[4, 3], [2, 1]]] }
      assert { a.reverse(-3, -2, -1) == [[[8, 7], [6, 5]], [[4, 3], [2, 1]]] }
      assert { a.reverse(0..2)     == [[[8, 7], [6, 5]], [[4, 3], [2, 1]]] }
      assert { a.reverse(-3..-1)   == [[[8, 7], [6, 5]], [[4, 3], [2, 1]]] }
      assert { a.reverse(0...3)    == [[[8, 7], [6, 5]], [[4, 3], [2, 1]]] }
      assert { a.reverse(0)        == [[[5, 6], [7, 8]], [[1, 2], [3, 4]]] }
      assert { a.reverse(1)        == [[[3, 4], [1, 2]], [[7, 8], [5, 6]]] }
      assert { a.reverse(2)        == [[[2, 1], [4, 3]], [[6, 5], [8, 7]]] }
      assert { a.reverse(0, 1) == [[[7, 8], [5, 6]], [[3, 4], [1, 2]]] }
      assert { a.reverse(0..1)     == [[[7, 8], [5, 6]], [[3, 4], [1, 2]]] }
      assert { a.reverse(0...2)    == [[[7, 8], [5, 6]], [[3, 4], [1, 2]]] }
      assert { a.reverse(0, 2) == [[[6, 5], [8, 7]], [[2, 1], [4, 3]]] }
      assert { a.reverse((0..2) % 2) == [[[6, 5], [8, 7]], [[2, 1], [4, 3]]] }
      assert { a.reverse((0..2).step(2)) == [[[6, 5], [8, 7]], [[2, 1], [4, 3]]] }

      enum = arr.flatten.to_enum
      a.each do |e|
        assert { e == enum.next }
      end
      a.each_with_index do |e, *i|
        assert { e == a[*i] }
      end
    end

    unless [Cumo::DComplex, Cumo::SComplex].include?(dtype)
      sub_test_case "#{dtype}, #ptp" do
        test "ptp" do
          assert { dtype[3, 10, 1, 7].ptp == 9 }
          assert { dtype[5].ptp == 0 }
          a = dtype[1..6].reshape(2, 3)
          assert { a.ptp == 5 }
          assert { a.ptp(axis: 0) == [3, 3, 3] }
          assert { a.ptp(axis: 1) == [2, 2] }
          assert { a.ptp(axis: 0, keepdims: true) == [[3, 3, 3]] }
        end

        test "ptp over every axis" do
          [[5], [3, 1], [1, 3], [3, 2], [2, 3], [2, 3, 1], [2, 1, 3], [2, 3, 4]].each do |shape|
            a = dtype.cast(Array.new(shape.reduce(:*)) { |i| (i * 7 + 3) % 11 }).reshape(*shape)
            (-shape.size...shape.size).each do |axis|
              assert { a.ptp(axis: axis) == a.max(axis: axis) - a.min(axis: axis) }
            end
            assert { a.ptp == a.max - a.min }
          end
        end

        # More than one block, so the shared-memory tree reduction runs.
        test "ptp over a large reduction" do
          a = dtype.cast(Array.new(5000) { |i| (i * 37) % 97 })
          assert { a.ptp == a.max - a.min }
          b = a.reshape(50, 100)
          assert { b.ptp(axis: 0) == b.max(axis: 0) - b.min(axis: 0) }
          assert { b.ptp(axis: 1) == b.max(axis: 1) - b.min(axis: 1) }
        end

        test "ptp over views" do
          v = dtype.cast(Array.new(12) { |i| (i * 5 + 1) % 13 }).reshape(4, 3)
          [v[1..2, 0..1], v.transpose, v.reverse(0), v[(0..3).step(2), true]].each do |w|
            assert { w.ptp == w.max - w.min }
            assert { w.ptp(axis: 0) == w.max(axis: 0) - w.min(axis: 0) }
          end
        end

        if [Cumo::DFloat, Cumo::SFloat].include?(dtype)
          test "ptp ignores nan, and ptp(nan: true) propagates it" do
            nan = Float::NAN
            assert { dtype[3, nan, 1, 7].ptp == 6 }
            assert { dtype[nan, 3, 1, 7].ptp == 6 }
            assert { dtype[3, 1, 7, nan].ptp == 6 }
            assert { dtype[nan, nan].ptp.to_f.nan? }
            assert { dtype[3, nan, 1, 7].ptp(nan: true).to_f.nan? }
            assert { dtype[3, 10, 1, 7].ptp(nan: true) == 9 }
            # an array of one infinity spans nothing, and inf - inf is NaN. The
            # two halves of the identity are independent, so both directions.
            inf = Float::INFINITY
            assert { dtype[inf, inf].ptp.to_f.nan? }
            assert { dtype[-inf, -inf].ptp.to_f.nan? }
            assert { dtype[inf, nan].ptp.to_f.nan? }
            assert { dtype[inf, inf].ptp(nan: true).to_f.nan? }
            assert { dtype[-inf, -inf].ptp(nan: true).to_f.nan? }
            assert { dtype[1, inf].ptp == inf }
          end

          test "ptp and minmax keep an infinity over a large reduction" do
            nan = Float::NAN
            inf = Float::INFINITY
            assert { dtype.new(5000).fill(inf).ptp.to_f.nan? }
            assert { dtype.new(5000).fill(-inf).ptp.to_f.nan? }
            assert { dtype.new(5000).fill(nan).ptp.to_f.nan? }
            assert { dtype.new(5000).fill(inf).minmax.map(&:to_f) == [inf, inf] }
            assert { dtype.new(5000).fill(-inf).minmax.map(&:to_f) == [-inf, -inf] }
            assert { dtype.new(5000).fill(nan).minmax.map { |x| x.to_f.nan? } == [true, true] }

            a = dtype.new(5000).fill(nan)
            a[2500] = 7
            assert { a.minmax.map(&:to_f) == [7, 7] }
            assert { a.ptp == 0 }

            b = dtype.new(5000).fill(-inf)
            b[2500] = inf
            assert { b.ptp.to_f == inf }
            assert { b.minmax.map(&:to_f) == [-inf, inf] }

            c = dtype.new(64, 500).fill(inf)
            assert { c.ptp(axis: 0).to_a.all? { |x| x.nan? } }
            assert { c.ptp(axis: 1).to_a.all? { |x| x.nan? } }
            assert { c.minmax(axis: 0).map { |x| x.to_a.uniq } == [[inf], [inf]] }
            d = dtype.new(64, 500).fill(nan)
            assert { d.ptp(axis: 0).to_a.all? { |x| x.nan? } }
            assert { d.ptp(axis: 1).to_a.all? { |x| x.nan? } }
          end
        end
      end
    end

    if [Cumo::DFloat, Cumo::SFloat].include?(dtype)
      sub_test_case "#{dtype}, #max/#min corner cases" do
        nan = Float::NAN

        test "max and min ignore nan wherever it sits" do
          assert { dtype[nan, 3, 1, 7].max == 7 }
          assert { dtype[3, nan, 1, 7].max == 7 }
          assert { dtype[3, 1, 7, nan].max == 7 }
          assert { dtype[nan, 3, 1, 7].min == 1 }
          assert { dtype[3, nan, 1, 7].min == 1 }
          assert { dtype[3, 1, 7, nan].min == 1 }
          assert { dtype[-Float::INFINITY, nan].max == -Float::INFINITY }
          assert { dtype[Float::INFINITY, nan].min == Float::INFINITY }
        end

        test "max and min answer nan only when every element is nan" do
          assert { dtype[nan].max.to_f.nan? }
          assert { dtype[nan].min.to_f.nan? }
          assert { dtype[nan, nan].max.to_f.nan? }
          assert { dtype[nan, nan].min.to_f.nan? }

          a = dtype[[1, nan], [nan, nan]]
          assert { a.max(axis: 1).to_a[0] == 1 }
          assert { a.max(axis: 1).to_a[1].nan? }
          assert { a.min(axis: 1).to_a[0] == 1 }
          assert { a.min(axis: 1).to_a[1].nan? }
        end

        # More than one block, so the shared-memory tree reduction runs.
        test "max and min over a large reduction" do
          a = dtype.cast(Array.new(5000) { |i| (i * 37) % 97 })
          a[2500] = nan
          assert { a.max == 96 }
          assert { a.min == 0 }
          assert { dtype.new(5000).fill(nan).max.to_f.nan? }
          assert { dtype.new(5000).fill(nan).min.to_f.nan? }
        end

        test "max and min over views" do
          a = dtype[9, 3, 1, 7, nan]
          assert { a[1..4].max == 7 }
          assert { a[1..4].min == 1 }
          assert { dtype[9, nan, nan][1..2].max.to_f.nan? }
          assert { dtype[9, nan, nan][1..2].min.to_f.nan? }
        end

        test "max(nan: true) and min(nan: true) propagate nan" do
          assert { dtype[3, nan, 1, 7].max(nan: true).to_f.nan? }
          assert { dtype[3, nan, 1, 7].min(nan: true).to_f.nan? }
          assert { dtype[3, 10, 1, 7].max(nan: true) == 10 }
          assert { dtype[3, 10, 1, 7].min(nan: true) == 1 }
        end

        # The identity has to lose to an infinity too, not just to a finite
        # value, or an array holding nothing else answers with the largest
        # finite number instead.
        test "max(nan: true) and min(nan: true) keep an infinity" do
          inf = Float::INFINITY
          assert { dtype[inf, inf].min(nan: true) == inf }
          assert { dtype[-inf, -inf].max(nan: true) == -inf }
          assert { dtype[inf, inf].max(nan: true) == inf }
          assert { dtype[-inf, -inf].min(nan: true) == -inf }
          assert { dtype[inf, inf].minmax(nan: true).map(&:to_f) == [inf, inf] }
          assert { dtype[-inf, -inf].minmax(nan: true).map(&:to_f) == [-inf, -inf] }
          assert { dtype[inf, nan].min(nan: true).to_f.nan? }
          assert { dtype[1, inf].min(nan: true) == 1 }
        end

        # More than one block, so the identity reaches the tree reduction. The
        # min half is only exercised by an array of +inf and the max half by
        # one of -inf, the other direction winning against either seed.
        test "max(nan: true) and min(nan: true) keep an infinity over a large reduction" do
          inf = Float::INFINITY
          assert { dtype.new(5000).fill(inf).min(nan: true) == inf }
          assert { dtype.new(5000).fill(-inf).max(nan: true) == -inf }
          assert { dtype.new(5000).fill(inf).minmax(nan: true).map(&:to_f) == [inf, inf] }
          assert { dtype.new(5000).fill(-inf).minmax(nan: true).map(&:to_f) == [-inf, -inf] }
          assert { dtype.new(5000).fill(inf).ptp(nan: true).to_f.nan? }
          b = dtype[[inf, inf], [1, 2]]
          assert { b.min(axis: 1, nan: true).to_a == [inf, 1] }
        end

        test "max and min keep the earlier of two equal elements" do
          assert { 1.0 / dtype[0.0, -0.0].min.to_f == Float::INFINITY }
          assert { 1.0 / dtype[0.0, -0.0].max.to_f == Float::INFINITY }
          assert { 1.0 / dtype[-0.0, 0.0].min.to_f == -Float::INFINITY }
          assert { 1.0 / dtype[-0.0, 0.0].max.to_f == -Float::INFINITY }
        end
      end
    end

    unless [Cumo::DComplex, Cumo::SComplex].include?(dtype)
      sub_test_case "#{dtype}, #clip" do
        test "clip" do
          a = dtype[0..9]
          assert { a.clip(1, 8) == [1, 1, 2, 3, 4, 5, 6, 7, 8, 8] }
          assert { a.clip(nil, 8) == [0, 1, 2, 3, 4, 5, 6, 7, 8, 8] }
          assert { a.clip(3, nil) == [3, 3, 3, 3, 4, 5, 6, 7, 8, 9] }
        end

        test "clip with array bounds" do
          a = dtype[0..9]
          assert { a.clip(dtype[3, 4, 1, 1, 1, 4, 4, 4, 4, 4], 8) == [3, 4, 2, 3, 4, 5, 6, 7, 8, 8] }
          assert { a.clip(1, dtype[9, 9, 9, 5, 5, 5, 5, 5, 5, 5]) == [1, 1, 2, 3, 4, 5, 5, 5, 5, 5] }
          assert { a.clip(dtype.new(10).fill(2), dtype.new(10).fill(7)) == [2, 2, 2, 3, 4, 5, 6, 7, 7, 7] }
        end

        test "clip in place" do
          a = dtype[0..9]
          a.inplace.clip(3, 6)
          assert { a == [3, 3, 3, 3, 4, 5, 6, 6, 6, 6] }
        end

        test "clip over views" do
          a = dtype[0..11].reshape(3, 4)
          assert { a[1..2, 1..2].clip(6, 9) == [[6, 6], [9, 9]] }
          assert { a.transpose.clip(2, 8) == [[2, 4, 8], [2, 5, 8], [2, 6, 8], [3, 7, 8]] }
          assert { a.reverse(1).clip(2, 8) == [[3, 2, 2, 2], [7, 6, 5, 4], [8, 8, 8, 8]] }
        end

        # More than one block, so the whole launch is exercised.
        test "clip over a large array" do
          a = dtype.cast(Array.new(100_000) { |i| i % 100 })
          c = a.clip(20, 80)
          assert { c.min == 20 }
          assert { c.max == 80 }
          assert { c[0..24].to_a == ([20] * 21) + [21, 22, 23, 24] }
        end

        test "clip raises without a usable range" do
          a = dtype[0..9]
          assert_raise(Cumo::NArray::OperationError) { a.clip(6, 3) }
          assert_raise(ArgumentError) { a.clip(nil, nil) }
        end

        test "clip leaves the array untouched when it raises" do
          a = dtype[0..9]
          assert_raise(Cumo::NArray::OperationError) { a.inplace.clip(6, 3) }
          assert { a == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] }
        end

        # A numeric bound is now converted by the caller and handed to the
        # kernel, where it used to be cast to a 0-dimensional array.
        test "a numeric bound answers what the same bound as an array answers" do
          a = dtype[0..9]
          assert { a.clip(1.5, 7.5) == a.clip(dtype.new(10).fill(1.5), dtype.new(10).fill(7.5)) }
          assert { a.clip(1.5, nil) == a.clip(dtype.new(10).fill(1.5), nil) }
          assert { a.clip(nil, 7.5) == a.clip(nil, dtype.new(10).fill(7.5)) }
        end

        test "a numeric bound reaches a shape past the optimized indexer ndim" do
          a = dtype.new(*([2] * 9)).seq
          assert { a.clip(1, 2) == a.clip(dtype.new(*([2] * 9)).fill(1), dtype.new(*([2] * 9)).fill(2)) }
          assert { a.clip(1, nil) == a.clip(dtype.new(*([2] * 9)).fill(1), nil) }
        end

        if [Cumo::SFloat, Cumo::DFloat].include?(dtype)
          test "a NaN bound answers what the same bound as an array answers" do
            a = dtype[0..5]
            nan = dtype.new(6).fill(Float::NAN)
            assert { a.clip(Float::NAN, 4) == a.clip(nan, 4) }
            assert { a.clip(1, Float::NAN) == a.clip(1, nan) }
          end
        end
      end
    end

    sub_test_case "#{dtype}, #mulsum" do
      test "vector.mulsum(vector)" do
        a = dtype[1..3]
        b = dtype[2..4]
        assert { a.mulsum(b) == (1 * 2 + 2 * 3 + 3 * 4) }
      end

      if [Cumo::DComplex, Cumo::SComplex, Cumo::DFloat, Cumo::SFloat].include?(dtype)
        test "vector.mulsum(vector, nan: true)" do
          a = dtype[1..3]
          a[0] = 0.0 / 0 / 0
          b = dtype[2..4]
          assert { a.mulsum(b, nan: true) == (0 + 2 * 3 + 3 * 4) }
        end
      end

      # The elementwise reference squares before it sums, so keep the values
      # small enough that the 8-bit dtypes do not wrap.
      small = ->(shape) { dtype.cast(Array.new(shape.reduce(:*)) { |i| i % 4 + 1 }).reshape(*shape) }

      test "mulsum over every axis" do
        [[3], [3, 1], [1, 3], [3, 2], [2, 3], [3, 1, 1], [2, 3, 1], [2, 1, 3], [2, 3, 4]].each do |shape|
          a = small.call(shape)
          (-shape.size...shape.size).each do |axis|
            assert { a.mulsum(a, axis: axis) == (a * a).sum(axis: axis) }
          end
        end
        # mulsum accumulates in its own dtype while sum widens, so compare the
        # two only where the total still fits the narrowest dtype.
        a = small.call([3, 1])
        assert { a.mulsum(a) == (a * a).sum }
      end

      test "mulsum with a broadcast operand" do
        [[3, 1], [3, 2], [2, 3], [2, 3, 1], [2, 3, 4]].each do |shape|
          a = small.call(shape)
          b = dtype.cast([2]).reshape(*shape.map { 1 })
          (0...shape.size).each do |axis|
            assert { a.mulsum(b, axis: axis) == (a * b).sum(axis: axis) }
          end
        end
      end

      test "mulsum over a reversed view" do
        a = small.call([6])
        assert { a.reverse(0).mulsum(a.reverse(0), axis: 0) == (a * a).sum(axis: 0) }
        b = small.call([3, 2])
        assert { b.reverse(0).mulsum(b.reverse(0), axis: 0) == (b * b).sum(axis: 0) }
        c = a[(0..5).step(2)].reverse(0)
        assert { c.mulsum(c, axis: 0) == (c * c).sum(axis: 0) }
      end

      # The reduction addresses each operand with a step set of its own, so the
      # two do not have to be laid out alike. The reference is the same call
      # with both made contiguous, which holds for every dtype: comparing
      # against an elementwise product would widen where mulsum does not.
      test "mulsum where the two operands have different layouts" do
        a = small.call([4, 3])
        b = small.call([4, 3])
        [[a, b.reverse(0)],
         [a.reverse(1), b],
         [a[(0..3).step(2), true], b[(0..3).step(2), true]],
         [a[[3, 1, 0, 2], true], b],
         [a, b[[2, 0, 1, 3], true]],
         [a.transpose, b.transpose],
         [a.transpose, b.transpose.copy]].each do |x, y|
          [0, 1].each do |axis|
            assert { x.mulsum(y, axis: axis) == x.copy.mulsum(y.copy, axis: axis) }
          end
        end
      end

      # A thread walks the reduce axis by a stride of its own only once the axis
      # outruns the threads a block hands it, so a short one never gets there.
      test "mulsum walks a long reduce axis on both operands" do
        n = 1100
        a = small.call([n, 2])
        b = small.call([n, 2])
        [[a, b.reverse(0)],
         [a.reverse(0), b],
         [a.reverse(0), b.reverse(0)],
         [a[(0...n).step(3), true], b[(0...n).step(3), true]],
         [a[(0...n).step(3), true], b[(0...n).step(3), true].copy]].each do |x, y|
          assert { x.mulsum(y, axis: 0) == x.copy.mulsum(y.copy, axis: 0) }
        end
      end

      # With two or more axes left over, the offset of an output is put together
      # from every one of them for each operand, and the two operands do not
      # have to share a layout.
      test "mulsum over a middle axis of operands laid out differently" do
        [[4, 5, 6], [3, 1100, 2], [2, 3, 4, 5]].each do |shape|
          x = small.call(shape)
          y = small.call(shape)
          last = shape.size - 1
          pairs = [
            [x, y.reverse(0)],
            [x.reverse(last), y],
            [x.reverse(1), y.reverse(0)],
            [x, y.transpose.copy.transpose],
            [x.transpose.copy.transpose, y.reverse(1)]
          ]
          pairs.each do |a, b|
            (0...shape.size).each do |axis|
              assert { a.mulsum(b, axis: axis) == a.copy.mulsum(b.copy, axis: axis) }
            end
            assert { a.mulsum(b, axis: [0, last]) == a.copy.mulsum(b.copy, axis: [0, last]) }
          end
        end
      end

      test "mulsum keeps the reduced axes when asked" do
        a = small.call([2, 3, 4])
        assert { a.mulsum(a, axis: 1, keepdims: true) == (a * a).sum(axis: 1, keepdims: true) }
        assert { a.mulsum(a, axis: [0, 1], keepdims: true) == (a * a).sum(axis: [0, 1], keepdims: true) }
      end

      # The types whose operands this one would otherwise have ndloop cast into
      # an array of its own before the reduction could read them.
      # operand_types, not types: DTYPE narrows which receiver runs, not which
      # operand types exist.
      absorbed = operand_types.select { |other| other != dtype && dtype.upcast(other) == dtype }
      nan_capable = [Cumo::DFloat, Cumo::SFloat, Cumo::HFloat, Cumo::BFloat,
                     Cumo::DComplex, Cumo::SComplex]
      # The operand is built in its own type: a complex dtype casts up to but
      # never down to the real one it absorbs.
      narrow = lambda do |other, shape|
        other.cast(Array.new(shape.reduce(:*)) { |i| i % 4 + 1 }).reshape(*shape)
      end
      # Values 1..4 are exact everywhere, so on their own they never reach a
      # conversion that loses anything. These do: Int16 absorbs UInt16, Int32
      # absorbs UInt32 and HFloat absorbs Int64, and each drops what does not
      # fit. Whatever these land on in the operand, both paths have to drop the
      # same thing.
      big = lambda do |other, shape|
        other.cast(Array.new(shape.reduce(:*)) { |i| (i + 1) * 4001 }).reshape(*shape)
      end

      unless absorbed.empty?
        # The kernel reads such an operand where it already is, so every answer
        # has to stay where the cast left it. The reference is the same call
        # with the operand cast by hand, which is the path this replaces.
        test "mulsum reads an operand of an absorbed type without casting it" do
          a = small.call([4, 3])
          absorbed.each do |other|
            b = narrow.call(other, [4, 3])
            want = dtype.cast(b)
            assert { a.mulsum(b) == a.mulsum(want) }
            [0, 1, -1, [0, 1]].each do |axis|
              assert { a.mulsum(b, axis: axis) == a.mulsum(want, axis: axis) }
            end
            assert { a.mulsum(b, axis: 1, keepdims: true) == a.mulsum(want, axis: 1, keepdims: true) }
          end
        end

        # mulsum gives the same answer whichever operand comes first, so the one
        # whose type wins takes the receiver's place rather than the other being
        # cast up to it.
        test "mulsum takes an operand of an absorbed type either way round" do
          a = small.call([4, 3])
          absorbed.each do |other|
            b = narrow.call(other, [4, 3])
            # The right side is the path this replaces: casting the operand and
            # reducing two arrays of one dtype. Comparing against a.mulsum(b)
            # would compare the swap with itself.
            want = dtype.cast(b)
            assert { b.mulsum(a) == want.mulsum(a) }
            assert { b.mulsum(a, axis: 0) == want.mulsum(a, axis: 0) }
            assert { b.mulsum(a, axis: 1, keepdims: true) == want.mulsum(a, axis: 1, keepdims: true) }
          end
        end

        # A conversion that loses something has to lose exactly what the cast
        # loses, both on the way in and on the way back out of the swap.
        test "mulsum converts an absorbed operand the way the cast would" do
          a = small.call([4, 3])
          absorbed.each do |other|
            b = big.call(other, [4, 3])
            want = dtype.cast(b)
            assert { a.mulsum(b) == a.mulsum(want) }
            assert { a.mulsum(b, axis: 0) == a.mulsum(want, axis: 0) }
            assert { a.mulsum(b, axis: 1) == a.mulsum(want, axis: 1) }
            assert { b.mulsum(a) == want.mulsum(a) }
          end
        end

        # Reading the operand in place means its own steps reach the kernel, so
        # a view and a broadcast have to arrive as they are.
        test "mulsum reads an absorbed operand through a view" do
          absorbed.each do |other|
            b = narrow.call(other, [4, 3])
            views = [b.reverse(0), b[(0..3).step(2), true], b[[3, 1, 0, 2], true], b.transpose]
            views.each do |v|
              x = small.call(v.shape)
              assert { x.mulsum(v, axis: 0) == x.mulsum(dtype.cast(v), axis: 0) }
              assert { v.mulsum(x, axis: 0) == x.mulsum(dtype.cast(v), axis: 0) }
            end
            a = small.call([4, 3])
            c = narrow.call(other, [1, 1])
            assert { a.mulsum(c) == a.mulsum(dtype.cast(c)) }
            assert { a.mulsum(c, axis: 0) == a.mulsum(dtype.cast(c), axis: 0) }
          end
        end

        if nan_capable.include?(dtype) && absorbed.any? { |o| nan_capable.include?(o) }
          # A NaN can only reach the kernel through an operand wide enough to
          # carry one. Both sides of this hold a real number, so the comparison
          # fails if either answer comes back NaN.
          test "mulsum skips a NaN in an absorbed operand when asked" do
            a = small.call([6])
            absorbed.select { |o| nan_capable.include?(o) }.each do |other|
              b = narrow.call(other, [6])
              b[0] = Float::NAN
              assert { a.mulsum(b, nan: true) == a.mulsum(dtype.cast(b), nan: true) }
              assert { b.mulsum(a, nan: true) == a.mulsum(dtype.cast(b), nan: true) }
            end
          end
        end
      end
    end

    # A reduction along the contiguous axis hands each output a group of
    # consecutive threads, sized by the axis length, and a block covers as many
    # outputs as those groups fit. The lengths below straddle every group size
    # from a single thread up to a whole block, and the row counts leave a
    # block with a partial tail and make a block go round more than once.
    sub_test_case "#{dtype}, reductions along a short contiguous axis" do
      lens = [1, 2, 3, 8, 9, 17, 33, 100, 127]
      lens += [257, 1100] unless [Cumo::Int8, Cumo::UInt8].include?(dtype)
      row_counts = [1, 3, 1030]

      # Every row a rotation of 0...len, so the values of a row are distinct
      # and the largest one sits in a different place from row to row.
      rotated = lambda do |rows, len|
        base = Cumo::Int32.new(rows, len).seq % len
        dtype.cast((base + Cumo::Int32.new(rows, 1).seq * 7) % len)
      end

      ordered = ![Cumo::DComplex, Cumo::SComplex].include?(dtype)

      test "sum, min, max, ptp and minmax agree with the same axis reduced from the other side" do
        lens.each do |len|
          row_counts.each do |rows|
            a = rotated.call(rows, len)
            t = a.transpose.copy
            assert { a.sum(axis: 1) == t.sum(axis: 0) }
            # The squares of 0...1100 add up past a single-precision mantissa.
            assert { a.mulsum(a, axis: 1) == t.mulsum(t, axis: 0) } if len <= 257
            next unless ordered

            assert { a.max(axis: 1) == t.max(axis: 0) }
            assert { a.min(axis: 1) == t.min(axis: 0) }
            assert { a.ptp(axis: 1) == t.ptp(axis: 0) }
            assert { a.minmax(axis: 1) == t.minmax(axis: 0) }
          end
        end
      end

      test "the index reductions find the largest and smallest of every row" do
        omit "complex numbers are not ordered" unless ordered

        lens.each do |len|
          row_counts.each do |rows|
            a = rotated.call(rows, len)
            t = a.transpose.copy
            assert { a.argmax(axis: 1) == t.argmax(axis: 0) }
            assert { a.argmin(axis: 1) == t.argmin(axis: 0) }
            to_flat = ->(idx) { idx.to_a.each_with_index.map { |ti, j| j * len + ti / rows } }
            assert { a.max_index(axis: 1).to_a == to_flat.call(t.max_index(axis: 0)) }
            assert { a.min_index(axis: 1).to_a == to_flat.call(t.min_index(axis: 0)) }
          end
        end
      end

      if float_types.include?(dtype)
        test "mean and var agree with the same axis reduced from the other side" do
          lens.each do |len|
            row_counts.each do |rows|
              a = rotated.call(rows, len)
              t = a.transpose.copy
              assert_in_delta(0.0, (a.mean(axis: 1) - t.mean(axis: 0)).abs.max.extract_cpu, 1e-4)
              assert_in_delta(0.0, (a.var(axis: 1) - t.var(axis: 0)).abs.max.extract_cpu, 1e-2) if len > 1
            end
          end
        end
      end

      test "a strided view along the reduced axis" do
        a = rotated.call(1030, 257)
        [a[true, (0...257).step(3)], a[true, 256.step(0, -2)], a[(0...1030).step(5), true], a[[3, 1, 4, 1, 5], true]].each do |v|
          assert { v.sum(axis: 1) == v.copy.transpose.copy.sum(axis: 0) }
          assert { v.max(axis: 1) == v.copy.transpose.copy.max(axis: 0) } if ordered
        end
      end

      test "a short column slice of a wider array" do
        wide = dtype.cast(Cumo::Int32.new(1030, 64).seq % 3)
        [2, 3, 5, 9, 12, 16].each do |len|
          v = wide[true, 0...len]
          rows = v.to_a
          assert { v.sum(axis: 1).to_a == rows.map(&:sum) }
          assert { v.mulsum(v, axis: 1).to_a == rows.map { |r| r.sum { |e| e * e } } }
          assert { v.max(axis: 1).to_a == rows.map(&:max) } if ordered
        end
      end

      if float_types.include?(dtype) && ordered
        test "mulsum answers the same whichever operand comes first" do
          [9, 12, 16].each do |len|
            a = dtype.new(10_000, len).rand
            b = dtype.new(10_000, 1).rand
            assert { a.mulsum(b, axis: 1) == b.mulsum(a, axis: 1) }
          end
        end
      end
    end

    # ndloop walks an elementwise function in the order the written operand
    # lays its elements out, so a view whose axes are out of order is visited
    # along its memory rather than its shape. The answer must not depend on
    # that, and seq, which reads the position, must not be reordered.
    sub_test_case "#{dtype}, elementwise on views whose axes are out of order" do
      small = ->(shape) { dtype.cast(Array.new(shape.reduce(:*)) { |i| i % 7 + 1 }).reshape(*shape) }
      perms = { [5, 6] => [[1, 0]], [3, 4, 5] => [[2, 1, 0], [1, 0, 2], [2, 0, 1]], [2, 3, 4, 5] => [[3, 2, 1, 0], [0, 2, 1, 3]] }

      test "binary, unary, store and fill agree with the contiguous copies" do
        perms.each do |shape, list|
          list.each do |perm|
            back = Array.new(shape.size)
            perm.each_with_index { |axis, i| back[axis] = shape[i] }
            x = small.call(back).transpose(*perm)
            y = small.call(back).transpose(*perm)
            c = small.call(shape)
            xc = x.copy
            yc = y.copy
            assert { x + y == xc + yc }
            assert { x * c == xc * c }
            assert { c - x == c - xc }
            assert { -x == -xc }
            assert { x.eq(y) == xc.eq(yc) }
            row = small.call([shape.last])
            assert { x + row == xc + row }
            v = small.call(back).transpose(*perm)
            v.inplace * y
            assert { v == xc * yc }
            d = dtype.zeros(*back).transpose(*perm)
            d.store(y)
            assert { d == yc }
            d.fill(3)
            assert { d == dtype.new(*shape).fill(3) }
            next if [Cumo::DComplex, Cumo::SComplex].include?(dtype)

            assert { x.gt(y) == xc.gt(yc) }
            assert { x.clip(2, 5) == xc.clip(2, 5) }
          end
        end
      end

      test "seq fills a transposed view in the order of its shape" do
        v = dtype.zeros(4, 5).transpose
        v.seq
        assert_equal((0...20).each_slice(4).to_a, v.to_a)
      end
    end

    # An operand laid out column by column, a transposed view or a contiguous
    # array scanned down axis 0, goes to and from the scan's buffer through a
    # tile.
    sub_test_case "#{dtype}, cumulative ops over a transposed view" do
      test "cumsum and cumprod along the rows of a transposed view match the copy" do
        [[45, 70], [32, 33], [70, 45]].each do |r, c|
          a = dtype.cast(Array.new(r * c) { |i| i % 3 + 1 }).reshape(c, r)
          t = a.transpose
          assert { t.cumsum(axis: 1) == t.dup.cumsum(axis: 1) }
          assert { t.cumprod(axis: 1) == t.dup.cumprod(axis: 1) } if r < 40
        end
      end

      test "cumsum and cumprod down axis 0 of a contiguous array match the transposed copy" do
        [[45, 70], [33, 32]].each do |r, c|
          a = dtype.cast(Array.new(r * c) { |i| i % 3 + 1 }).reshape(r, c)
          assert { a.cumsum(axis: 0) == a.transpose.dup.cumsum(axis: 1).transpose }
          assert { a.cumprod(axis: 0) == a.transpose.dup.cumprod(axis: 1).transpose } if r < 40
        end
      end

      if [Cumo::DFloat, Cumo::SFloat].include?(dtype)
        test "the nan-aware cumsum of a transposed view matches the copy" do
          a = dtype.new(40, 36).seq
          a[3, 5] = Float::NAN
          t = a.transpose
          assert { t.cumsum(axis: 1, nan: true) == t.dup.cumsum(axis: 1, nan: true) }
        end
      end
    end

    # An elementwise op cannot read an index view itself, so ndloop gathers it
    # into a buffer first and, for inplace, scatters the answer back. The copies
    # move one element of each size at a time.
    sub_test_case "#{dtype}, elementwise on an index view" do
      small = ->(shape, from = 1) { dtype.cast(Array.new(shape.reduce(:*)) { |i| i % 7 + from }).reshape(*shape) }

      test "an index view reads its rows as the gathered copy does" do
        a = small.call([9, 5])
        idx = Cumo::Int32[7, 2, 5, 0]
        assert { a[idx, true] + 1 == a[idx, true].dup + 1 }
        b = small.call([4, 9, 5], 2)
        assert { b[true, idx, true] * 2 == b[true, idx, true].dup * 2 }
      end

      test "inplace on an index view writes those rows and leaves the rest" do
        a = small.call([9, 5])
        before = a.to_a
        idx = [7, 2, 5]
        a[Cumo::Int32.cast(idx), true].inplace + 1
        expected = before.each_with_index.map { |row, r| idx.include?(r) ? row.map { |x| x + 1 } : row }
        assert { a == dtype.cast(expected) }
      end
    end

    # A contiguous operand, or a row repeated down the rows, is moved 16 bytes
    # at a time. A reversed view walks backwards, so it takes the loop that
    # moves one element and gives the answer to compare with.
    sub_test_case "#{dtype}, elementwise on rows moved 16 bytes at a time" do
      small = ->(shape, from = 1) { dtype.cast(Array.new(shape.reduce(:*)) { |i| i % 7 + from }).reshape(*shape) }
      flip = ->(a) { a.reverse }

      test "binary and unary over lengths that end short of 16 bytes" do
        [1, 3, 7, 15, 16, 17, 33, 1027].each do |n|
          x = small.call([n])
          y = small.call([n], 3)
          assert { x + y == flip.call(flip.call(x) + flip.call(y)) }
          assert { y - x == flip.call(flip.call(y) - flip.call(x)) }
          assert { -x == flip.call(-flip.call(x)) }
          assert { x * 3 == flip.call(flip.call(x) * 3) }
          assert { 9 - x == flip.call(9 - flip.call(x)) }
        end
      end

      test "binary with a row repeated on either side" do
        [[1, 32], [3, 32], [5, 16], [4, 48], [3, 12], [300, 48]].each do |shape|
          m = small.call(shape, 4)
          row = small.call([shape.last])
          assert { m + row == flip.call(flip.call(m) + flip.call(row)) }
          assert { -m == flip.call(-flip.call(m)) }
          assert { m - row == flip.call(flip.call(m) - flip.call(row)) }
          assert { row - m == flip.call(flip.call(row) - flip.call(m)) }
          assert { m - 2 == flip.call(flip.call(m) - 2) }
          assert { 2 - m == flip.call(2 - flip.call(m)) }
        end
      end

      test "binary writing over one of its operands" do
        x = small.call([3, 32])
        y = small.call([3, 32], 2)
        expected = flip.call(flip.call(x) * flip.call(y))
        x.inplace * y
        assert { x == expected }

        m = small.call([300, 48], 4)
        row = small.call([48])
        expected = flip.call(flip.call(m) - flip.call(row))
        m.inplace - row
        assert { m == expected }
      end

      test "binary on operands that do not start on 16 bytes" do
        flat = small.call([65])
        x = flat[1..-1]
        y = small.call([64])
        assert { x + y == flip.call(flip.call(x) + flip.call(y)) }
        assert { y - x == flip.call(flip.call(y) - flip.call(x)) }
      end

      if [Cumo::DFloat, Cumo::SFloat, Cumo::HFloat, Cumo::BFloat, Cumo::SComplex].include?(dtype)
        test "a math function over lengths that end short of 16 bytes" do
          func = dtype == Cumo::SComplex ? :exp : :gelu
          [1, 7, 17, 1027].each do |n|
            x = dtype.cast(Array.new(n) { |i| (i % 7 - 3) * 0.5 })
            assert { dtype::Math.send(func, x) == flip.call(dtype::Math.send(func, flip.call(x))) }
          end
        end
      end
    end

    sub_test_case "#{dtype}, #dot" do
      test "scalar.dot(scalar)" do
        a = dtype[1].sum
        b = dtype[3].sum
        assert { a.dot(b) == 1 * 3 }
      end
      test "vector.dot(vector) of 1-elem" do
        a = dtype[1]
        b = dtype[3]
        assert { a.dot(b) == 1 * 3 }
      end
      test "vector.dot(vector)" do
        a = dtype[1..3]
        b = dtype[2..4]
        assert { a.dot(b) == (1 * 2 + 2 * 3 + 3 * 4) }
      end
      test "matrix.dot(vector)" do
        a = dtype[1..6].reshape(3, 2)
        b = dtype[1..2]
        assert { a.dot(b) == [5, 11, 17] }
      end
      test "vector.dot(matrix)" do
        a = dtype[1..2]
        b = dtype[1..6].reshape(2, 3)
        assert { a.dot(b) == [9, 12, 15] }
      end
      test "vector.dot(matrix) of a single column" do
        a = dtype[1..3]
        b = dtype[4..6].reshape(3, 1)
        assert { a.dot(b) == [32] }
      end
      test "matrix.dot(matrix)" do
        a = dtype[1..6].reshape(3, 2)
        b = dtype[1..6].reshape(2, 3)
        assert { a.dot(b) == [[9, 12, 15], [19, 26, 33], [29, 40, 51]] }
        assert { b.dot(a) == [[22, 28], [49, 64]] }
      end
      test "matrix.dot(matrix.transpose)" do
        a = dtype[1..6].reshape(3, 2)
        b = dtype[1..6].reshape(3, 2).transpose
        assert { a.dot(b) == [[5, 11, 17], [11, 25, 39], [17, 39, 61]] }
        assert { b.dot(a) == [[35, 44], [44, 56]] }
      end
      test "matrix.dot(matrix) of contiguous view" do
        a = dtype.new(4, 3).seq(0)[1..2, 0..2] # 2x3
        b = dtype.new(3, 2).seq(0)
        assert { a.dot(b) == [[28, 40], [46, 67]] }
        assert { b.dot(a) == [[6, 7, 8], [24, 29, 34], [42, 51, 60]] }
      end
      test "matrix.dot(matrix) of non-contiguous view" do
        a = dtype.new(4, 4).seq(0)[1..2, 0..2] # 2x3
        b = dtype.new(3, 2).seq(0)
        assert { a.dot(b) == [[34, 49], [58, 85]] }
        assert { b.dot(a) == [[8, 9, 10], [32, 37, 42], [56, 65, 74]] }
      end
      test "matrix.dot(matrix) >= 3 dimensions" do
        a = dtype[1..6 * 2].reshape(2, 3, 2)
        b = dtype[1..6 * 2].reshape(2, 2, 3)
        assert { a.dot(b) ==
                 [[[9, 12, 15],
                   [19, 26, 33],
                   [29, 40, 51]],
                  [[129, 144, 159],
                   [163, 182, 201],
                   [197, 220, 243]]] }
        assert { b.dot(a) ==
                 [[[22, 28],
                   [49, 64]],
                  [[220, 244],
                   [301, 334]]] }
      end
      test "matrix.dot(matrix) >= 4 dimensions" do
        a = dtype[1..6 * 2].reshape(1, 2, 3, 2)
        b = dtype[1..6 * 2].reshape(1, 2, 2, 3)
        assert { a.dot(b) ==
                 [[[[9, 12, 15],
                    [19, 26, 33],
                    [29, 40, 51]],
                   [[129, 144, 159],
                    [163, 182, 201],
                    [197, 220, 243]]]] }
        assert { b.dot(a) ==
                 [[[[22, 28],
                    [49, 64]],
                   [[220, 244],
                    [301, 334]]]] }
      end
      test "matrix.dot(matrix.transpose) >= 3 dimensions" do
        a = dtype[1..6 * 2].reshape(2, 3, 2)
        b = dtype[1..6 * 2].reshape(3, 2, 2).transpose
        assert { a.dot(b) ==
                 [[[7, 19, 31],
                   [15, 43, 71],
                   [23, 67, 111]],
                  [[46, 106, 166],
                   [58, 134, 210],
                   [70, 162, 254]]] }
        assert { b.dot(a) ==
                  [[[61, 76],
                    [79, 100]],
                   [[178, 196],
                    [232, 256]]] }
      end
      test "matrix.dot(matrix) with incorrect shape" do
        a = dtype[1..6].reshape(3, 2)
        b = dtype[1..9].reshape(3, 3)
        assert_raise(Cumo::NArray::ShapeError) { a.dot(b) }
      end
      test "matrix.dot(matrix) broadcasts the batch dimensions as mulsum does" do
        [[[2, 3], [1, 3, 2]], [[1, 2, 3], [1, 1, 3, 2]], [[1, 1, 2, 3], [5, 3, 2]],
         [[5, 2, 3], [1, 1, 3, 2]], [[2, 1, 2, 3], [1, 3, 3, 2]], [[3, 1, 2, 3], [1, 3, 3, 2]],
         [[2, 4, 2, 3], [4, 3, 2]], [[4, 1, 2, 3], [4, 3, 2]]].each do |sa, sb|
          a = dtype.cast(Cumo::Int32.new(*sa).seq % 4)
          b = dtype.cast(Cumo::Int32.new(*sb).seq(1) % 3)
          expected = a[false, :new].mulsum(b[false, :new, true, true], axis: -2)
          assert_equal expected.shape, a.dot(b).shape, "#{sa} against #{sb}"
          assert { a.dot(b) == expected }
        end
      end
    end

    if [Cumo::DComplex, Cumo::SComplex, Cumo::DFloat, Cumo::SFloat].include?(dtype)
      sub_test_case "#{dtype}, #gemm" do
        test "matrix.gemm(matrix) with alpha" do
          a = dtype[1..6].reshape(2, 3)
          b = dtype[1..6].reshape(2, 3)
          alpha = [Cumo::DComplex, Cumo::SComplex].include?(dtype) ? Complex(3) : 3
          assert { a.gemm(b.transpose) * alpha == a.gemm(b.transpose, alpha: alpha) }
        end
        test "matrix.gemm(matrix) of another dtype" do
          a = dtype[1..6].reshape(2, 3)
          real = [Cumo::SFloat, Cumo::DFloat].include?(dtype)
          [Cumo::Int32, Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex].each do |btype|
            b = btype[1..6].reshape(3, 2)
            if real && [Cumo::SComplex, Cumo::DComplex].include?(btype)
              assert_raise(Cumo::NArray::CastError) { a.gemm(b) }
              next
            end
            c = a.gemm(b)
            assert { c.instance_of?(dtype) }
            assert { c == [[22, 28], [49, 64]] }
          end
        end
        test "matrix.gemm(array)" do
          a = dtype[1..6].reshape(2, 3)
          assert { a.gemm([[1, 2], [3, 4], [5, 6]]) == [[22, 28], [49, 64]] }
        end
        test "matrix.gemm(matrix) broadcasts an operand that holds one matrix" do
          b = dtype.new(3, 4).seq
          # fills the pool next to b, so a read past b shows up as 7
          neighbour = Array.new(2) { dtype.new(200).fill(7) }
          a = dtype.new(10, 2, 3).seq
          c = a.gemm(b)
          assert { c.shape == [10, 2, 4] }
          10.times { |i| assert { c[i, true, true] == a[i, true, true].gemm(b) } }
          assert { neighbour.all? { |n| n == dtype.new(200).fill(7) } }
        end
        test "matrix.gemm(matrix) takes the batch dimensions from either operand" do
          a = dtype.new(2, 3).seq
          b = dtype.new(4, 3, 4).seq
          c = a.gemm(b)
          assert { c.shape == [4, 2, 4] }
          4.times { |i| assert { c[i, true, true] == a.gemm(b[i, true, true]) } }
        end
        test "matrix.gemm(matrix) rejects batch counts that differ" do
          a = dtype.new(4, 2, 3).seq
          b = dtype.new(3, 3, 4).seq
          assert_raise(Cumo::NArray::ShapeError) { a.gemm(b) }
        end
        test "matrix.gemm(matrix) broadcasts the batch dimensions" do
          [[[], [1]], [[1], [1, 1]], [[1, 1], [5]], [[5], [1, 1]], [[4], [4]],
           [[4, 1], [4]], [[2, 4], [4]], [[3, 1], [1, 3]], [[2, 1], [1, 3]]].each do |sa, sb|
            a = dtype.new(*sa, 2, 3).seq(1)
            b = dtype.new(*sb, 3, 4).seq(2)
            nd = [sa.size, sb.size].max
            pa = [1] * (nd - sa.size) + sa
            pb = [1] * (nd - sb.size) + sb
            shape = pa.zip(pb).map(&:max)
            c = a.gemm(b)
            assert_equal shape + [2, 4], c.shape, "#{sa} against #{sb}"
            shape.inject([[]]) { |acc, d| acc.product((0...d).to_a).map(&:flatten) }.each do |idx|
              ia = idx.zip(pa).map { |i, d| d == 1 ? 0 : i }.last(sa.size)
              ib = idx.zip(pb).map { |i, d| d == 1 ? 0 : i }.last(sb.size)
              assert { c[*idx, true, true] == a[*ia, true, true].gemm(b[*ib, true, true]) }
            end
          end
        end
        test "matrix.gemm(matrix) copies out a view whose matrices repeat" do
          a = dtype.new(2, 1, 2, 3).seq(1)
          b = dtype.new(3, 4, 3).seq(2).transpose(0, 2, 1)
          c = a.gemm(b)
          assert { c.shape == [2, 3, 2, 4] }
          2.times { |i| 3.times { |j| assert { c[i, j, true, true] == a[i, 0, true, true].gemm(b[j, true, true]) } } }
          given = dtype.zeros(6, 2, 4)
          a.gemm(b, given.inplace, beta: 1)
          assert { given.reshape(2, 3, 2, 4) == c }
        end
        # cuBLAS reads a and b while it writes c. Which size goes wrong depends
        # on the dtype, so this takes a small one and a large one.
        test "matrix.gemm(matrix) writes into an array that holds one of its operands" do
          tolerance = [Cumo::DFloat, Cumo::DComplex].include?(dtype) ? 1e-12 : 1e-4
          [[2, 2], [600, 600], [3, 70, 70]].each do |shape|
            a = dtype.new(*shape).rand
            b = dtype.new(*shape).rand
            close = lambda do |want, got, label|
              error = ((got - want).abs.max(nan: true) / want.abs.max).to_f
              assert_operator(error, :<, tolerance, "#{shape} #{label}")
            end
            c = b.dup
            assert_same(c, a.gemm(c, c.inplace!))
            close.call(a.gemm(b), c, "b")
            c = a.dup
            close.call(a.gemm(b), c.gemm(b, c.inplace), "a")
            c = a.dup
            close.call(a.gemm(a), c.gemm(c, c.inplace), "a and b")
            c = b.dup
            close.call(a.gemm(b.swapaxes(-1, -2)), a.gemm(c.swapaxes(-1, -2), c.inplace), "b transposed")
            c = b.dup
            close.call(a.gemm(b) + b * 0.5, a.gemm(c, c.inplace, beta: 0.5), "b with beta")
          end

          a = dtype.new(600, 600).rand
          base = dtype.new(900, 600).rand
          want = a.gemm(base[0...600, true].dup)
          got = a.gemm(base[0...600, true], base[300...900, true].inplace)
          error = ((got - want).abs.max(nan: true) / want.abs.max).to_f
          assert_operator(error, :<, tolerance, "half of b")

          strided = dtype.new(1200, 600).rand[(0...1200).step(2), true]
          want = a.gemm(strided)
          c = strided.dup
          strided.define_singleton_method(:dup) { c }
          error = ((a.gemm(strided, c.inplace) - want).abs.max(nan: true) / want.abs.max).to_f
          assert_operator(error, :<, tolerance, "a dup that answers c")
        end
        # The sizes cuBLAS is given are read before the Ruby that converts c,
        # dups a strided operand or allocates c, and any of it can reshape an
        # operand that was checked already.
        sub_test_case "an operand reshaped after it was checked" do
          setup do
            @a = dtype.new(4, 4).seq
            @b = dtype.ones(4, 5)
            @strided = ->(x) { x[true, (0...x.shape[-1]).to_a] }
          end

          define_method(:assert_refused) do |name, &call|
            error = assert_raise(Cumo::NArray::ShapeError, &call)
            assert_equal("#{name} no longer has the shape the call needs", error.message)
          end

          test "by the conversion of c" do
            a = @a
            c = Object.new
            c.define_singleton_method(:to_a) { a.reshape!(2, 4, 2) && ([[0] * 5] * 4) }
            assert_refused("a") { @a.gemm(@b, c) }

            b = @b
            c.define_singleton_method(:to_a) { b.reshape!(2, 2, 5) && ([[0] * 5] * 4) }
            assert_refused("b") { dtype.new(4, 4).seq.gemm(@b, c) }
          end

          test "by the dup of the other one" do
            a = @a
            strided = @strided.call(@b)
            strided.define_singleton_method(:dup) { a.reshape!(2, 8) && super() }
            assert_refused("a") { @a.gemm(strided) }

            b = @b
            strided = @strided.call(dtype.new(4, 4).seq)
            strided.define_singleton_method(:dup) { b.reshape!(2, 10) && super() }
            assert_refused("b") { strided.gemm(@b) }

            c = dtype.zeros(4, 5).inplace!
            strided = @strided.call(dtype.new(4, 4).seq)
            strided.define_singleton_method(:dup) { c.reshape!(5, 4) && super() }
            assert_refused("c") { strided.gemm(dtype.ones(4, 5), c) }
          end

          test "by the allocate of the array it is broadcast into" do
            allocate = dtype.method(:allocate)
            { "a" => [1, 2, 2, 2], "b" => [2, 1, 2, 2] }.each do |name, shape|
              x = { "a" => dtype.new(2, 1, 2, 2).seq, "b" => dtype.new(1, 2, 2, 2).seq }
              pending = true
              dtype.define_singleton_method(:allocate) do
                x[name].reshape!(*shape) if pending
                pending = false
                allocate.call
              end
              assert_refused(name) { x["a"].gemm(x["b"]) }
            ensure
              dtype.singleton_class.send(:remove_method, :allocate)
            end
          end

          test "by the allocate of c" do
            a = @a
            c = dtype.new(4, 5).inplace!
            c.define_singleton_method(:allocate) { a.reshape!(2, 8) && super() }
            assert_refused("a") { @a.gemm(@b, c) }

            c = dtype.new(4, 5).inplace!
            c.define_singleton_method(:allocate) { super() && reshape!(5, 4) }
            assert_refused("c") { dtype.new(4, 4).seq.gemm(@b, c) }

            c = dtype.new(4, 5).inplace!
            c.define_singleton_method(:allocate) { super().tap { freeze } }
            error = assert_raise(RuntimeError) { dtype.new(4, 4).seq.gemm(@b, c) }
            assert_equal("cannot write to frozen NArray.", error.message)
          end
        end
        test "matrix.gemm(matrix) rejects batch dimensions that do not broadcast" do
          a = dtype.new(2, 3, 2, 3).seq
          b = dtype.new(6, 3, 4).seq
          assert_raise(Cumo::NArray::ShapeError) { a.gemm(b) }
          assert_raise(Cumo::NArray::ShapeError) { a.dot(b) }
        end
        test "matrix.gemm(matrix) rejects an empty operand" do
          assert_raise(Cumo::NArray::ShapeError) { dtype.new(2, 3).seq.gemm(dtype.new(3, 0)) }
          assert_raise(Cumo::NArray::ShapeError) { dtype.new(0, 3).gemm(dtype.new(3, 4).seq) }
          assert_raise(Cumo::NArray::ShapeError) { dtype.new(2, 0).gemm(dtype.new(0, 4)) }
        end
        test "matrix.gemm(matrix) copies an operand it cannot hand to cuBLAS as it is" do
          a = dtype.new(8, 4).seq[(0...8).step(2), true]
          b = dtype.new(4, 4).seq
          assert { a.gemm(b) == dtype.cast(a.to_a).gemm(b) }
        end
        # Only an operand that is copied asks for a dup, and the dimensions
        # cuBLAS is given come from the operand handed in, so a copy holding
        # something else was walked with the original's shape.
        test "matrix.gemm(matrix) rejects a dup that does not answer the same array" do
          b = dtype.new(4, 4).seq
          strided = -> { dtype.new(8, 4).seq[(0...8).step(2), true] }

          shorter = strided.call
          small = dtype.new(1, 1).seq
          shorter.define_singleton_method(:dup) { small }
          assert_raise(Cumo::NArray::ShapeError) { shorter.gemm(b) }

          other_type = strided.call
          ints = Cumo::Int32.new(4, 4).seq
          other_type.define_singleton_method(:dup) { ints }
          assert_raise(TypeError) { other_type.gemm(b) }

          still_a_view = strided.call
          view = strided.call
          still_a_view.define_singleton_method(:dup) { view }
          assert_raise(RuntimeError) { still_a_view.gemm(b) }

          # the operand given as the argument is copied the same way
          arg = strided.call
          arg.define_singleton_method(:dup) { small }
          assert_raise(Cumo::NArray::ShapeError) { dtype.new(4, 4).seq.gemm(arg) }
        end
        # cuBLAS reads c where beta is not zero, and a c that was not given is
        # allocated without being filled, so beta scaled whatever the memory
        # pool had left there.
        test "matrix.gemm(matrix) refuses a beta with no c to scale" do
          a = dtype.new(2, 2).seq
          assert_raise(ArgumentError) { a.gemm(a, beta: 1) }
          assert_raise(ArgumentError) { a.gemm(a, nil, beta: 1) }
          assert_raise(ArgumentError) { a.gemm(a, beta: -1) }
          if [Cumo::DComplex, Cumo::SComplex].include?(dtype)
            assert_raise(ArgumentError) { a.gemm(a, beta: Complex(0, 1)) }
          end
          # the shapes are answered first, since that is what the caller has
          # to put right either way
          assert_raise(Cumo::NArray::ShapeError) { a.gemm(dtype.new(3, 3).seq, beta: 1) }
          # a beta cuBLAS receives as zero reads no c, so the call is taken.
          # The second one is a Rational no float holds, which arrives as zero.
          assert { a.gemm(a, beta: 0) == a.gemm(a) }
          assert { a.gemm(a, beta: Rational(1, 10**400)) == a.gemm(a) }
          # a c of its own is taken as before
          assert { a.gemm(a, dtype.zeros(2, 2), beta: 1) == a.gemm(a) }
          assert { a.gemm(a, dtype.ones(2, 2), beta: 2) == a.gemm(a) + 2 }
        end
        test "matrix.gemm(matrix) rejects an inplace c that is not contiguous" do
          a = dtype.new(4, 4).seq
          b = dtype.new(4, 4).seq
          # cuBLAS writes c as ldc=n stridec=m*n from its offset whatever
          # strides it really has, so a non-contiguous one runs off the end of
          # the allocation and over whatever the pool put next to it
          assert_raise(Cumo::NArray::ShapeError) { a.gemm(b, dtype.new(4, 4).seq.reverse.inplace) }
          assert_raise(Cumo::NArray::ShapeError) { a.gemm(b, dtype.new(4, 4).seq.transpose.inplace) }
          base = dtype.new(4, 2).seq
          assert_raise(Cumo::NArray::ShapeError) do
            dtype.new(8, 3).seq.gemm(dtype.new(3, 2).seq, base[[0] * 8, true].inplace!)
          end
          # a contiguous c goes through, inplace or not, and a non-contiguous
          # one that is not inplace is copied before it is written
          c = dtype.zeros(4, 4).inplace
          assert { a.gemm(b, c).equal?(c) }
          assert { c == a.gemm(b) }
          assert { a.gemm(b, dtype.zeros(4, 4)) == a.gemm(b) }
          assert { a.gemm(b, dtype.new(4, 4).seq.reverse) == a.gemm(b) }
        end

        test "matrix.gemm(matrix) takes a transposed batch without a copy" do
          a = dtype.new(2, 3, 2, 4).seq
          b = dtype.new(2, 3, 5, 4).seq.transpose(0, 1, 3, 2)
          assert { a.gemm(b) == a.gemm(b.dup) }
          c = dtype.new(3, 2, 4).seq
          d = dtype.new(3, 5, 4).seq.transpose(0, 2, 1)
          assert { c.gemm(d) == c.gemm(d.dup) }
        end
        test "matrix.gemm(matrix) copies a batch that is not a matrix transpose" do
          a = dtype.new(3, 2, 4).seq
          # every axis reversed, so the batch axis is the innermost one
          b = dtype.new(5, 4, 3).seq.transpose
          assert { a.gemm(b) == a.gemm(b.dup) }
          # rows dropped from each matrix, so the batch no longer advances by
          # whole matrices
          c = dtype.new(2, 2, 3, 4).seq
          d = dtype.new(2, 2, 5, 4).seq[true, true, 0..3, true].transpose(0, 1, 3, 2)
          assert { c.gemm(d) == c.gemm(d.dup) }
        end
        test "matrix.gemm(matrix, c) rejects a c whose batch count differs" do
          a = dtype.new(4, 2, 3).seq
          b = dtype.new(3, 4).seq
          assert_raise(Cumo::NArray::ShapeError) { a.gemm(b, dtype.zeros(2, 4)) }
          assert { a.gemm(b, dtype.zeros(4, 2, 4)) == a.gemm(b) }
        end
      end
    end

    test "#{dtype},eye" do
      assert { dtype.new(3, 3).eye(1) == [[1, 0, 0], [0, 1, 0], [0, 0, 1]] }
      assert { dtype.new(3, 3).eye(2) == [[2, 0, 0], [0, 2, 0], [0, 0, 2]] }
      assert { dtype.new(3, 3).eye(1, 1) == [[0, 1, 0], [0, 0, 1], [0, 0, 0]] }
      assert { dtype.new(3, 3).eye(1, -1) == [[0, 0, 0], [1, 0, 0], [0, 1, 0]] }
      assert { dtype.new(2, 2, 2).eye(1) == [[[1, 0], [0, 1]], [[1, 0], [0, 1]]] }
      assert { dtype.new(3, 1).eye(1) == [[1], [0], [0]] }
      assert { dtype.new(1, 3).eye(1) == [[1, 0, 0]] }
      assert { dtype.eye(3) == [[1, 0, 0], [0, 1, 0], [0, 0, 1]] }
      assert { dtype.eye(3, 1) == [[1], [0], [0]] }
      assert { dtype.eye(1, 3) == [[1, 0, 0]] }
    end

    test "#{dtype},eye on a view writes the selected elements only" do
      [[[2], [3, 0]], [[2, 0], [3]], [[1, 2], [0, 3]]].each do |rows, cols|
        a = dtype.new(2, 2, 3, 4).fill(9)
        want = a.to_a
        rows.each_with_index { |r, i| cols.each_with_index { |c, j| want[1][0][r][c] = i == j ? 7 : 0 } }
        a[[1], [0], rows, cols].eye(7)
        assert_equal(want, a.to_a, "rows #{rows}, columns #{cols}")
      end
    end

    test "#{dtype},element-wise" do
      x = dtype[[1, 2, 3], [5, 7, 11]]
      assert { x + x == [[2, 4, 6], [10, 14, 22]] }
      assert { x + 1 == [[2, 3, 4], [6, 8, 12]] }
      assert { x + dtype[1] == [[2, 3, 4], [6, 8, 12]] }
      assert { x + dtype[[1], [2]] == [[2, 3, 4], [7, 9, 13]] }
      assert { x + dtype[1, 2, 3] == [[2, 4, 6], [6, 9, 14]] }
      assert { x + dtype[[1, 2], [3, 4], [5, 6]].transpose == [[2, 5, 8], [7, 11, 17]] }
      assert { x[0, 1..2] + x[1, 0..1] == [7, 10] }
      unless [Cumo::DComplex, Cumo::SComplex].include?(dtype)
        y = x[x > 6] # [7,11]
        assert { y + y == [14, 22] }
        assert { y + 1 == [8, 12] }
        assert { y + dtype[1] == [8, 12] }
        assert { y + dtype[[1, 1], [2, 2]] == [[8, 12], [9, 13]] }
        assert { y.reshape(2, 1) + dtype[[1, 1], [2, 2]] == [[8, 8], [13, 13]] }
      end
    end

    test "#{dtype},reduction" do
      assert { dtype.ones(2, 2, 3, 2).sum(axis: [0, 2, 3]) == [12, 12] }
      assert { dtype.ones(5, 3, 4, 2, 1).sum(axis: [0, 3, 4]) == [[10, 10, 10, 10], [10, 10, 10, 10], [10, 10, 10, 10]] }
      assert { dtype[[1, 2, 3], [4, 5, 6]].sum(axis: 1) == [6, 15] }
      assert { dtype[[1, 2, 3], [4, 5, 6]].sum(axis: 1, keepdims: true) == [[6], [15]] }

      unless [Cumo::DComplex, Cumo::SComplex].include?(dtype)
        assert_nothing_raised { dtype.ones(2, 3, 9, 4, 2).max_index(2) }

        a = dtype[[[6, 8, 5],
                   [2, 5, 6],
                   [4, 5, 5]],
                  [[7, 4, 3],
                   [9, 1, 0],
                   [4, 1, 6]]]
        # the last row of the first plane is [4, 5, 5], and a tie takes the
        # earlier of the two, as numo does
        assert { a.max_index(2) == [[1, 5, 7], [9, 12, 17]] }
        assert { a.max(2) == [[8, 6, 5], [7, 9, 6]] }
        assert { a.argmax(2) == [[1, 2, 1], [0, 0, 2]] }
        assert { a.argmin(2) == [[2, 0, 0], [2, 2, 1]] }

        unless [Cumo::UInt64, Cumo::UInt32, Cumo::UInt16, Cumo::UInt8].include?(dtype)
          a = dtype[[[-6, -8, -5],
                     [-2, 5, 6],
                     [4, -5, 5]],
                    [[-7, -4, -3],
                     [9, 1, 0],
                     [4, -1, -6]]]
          assert { a.max_index(2) == [[2, 5, 8], [11, 12, 15]] }
          assert { a.max(2) == [[-5, 6, 5], [-3, 9, 4]] }
        end

        if [Cumo::DFloat, Cumo::SFloat].include?(dtype)
          assert { dtype[[-Float::INFINITY, 0, 1, Float::INFINITY]].max_index(0) == [0, 1, 2, 3] }
        end
      end
    end

    test "#{dtype},advanced indexing" do
      a = dtype[[1, 2, 3], [4, 5, 6]]
      assert { a[[0, 1], [0, 1]].dup == [[1, 2], [4, 5]] }
      assert { a[[1], true] == [[4, 5, 6]] }
      assert { a[[1], true].shape == [1, 3] }
      assert { a[true, [2]] == [[3], [6]] }
      assert { a[[1], [2]] == [[6]] }
      assert { a[[0, 1], [0, 1]].sum == 12 }
      assert { a[[0, 1], [0, 1]].diagonal == [1, 5] }
      diag = a.dup[[0, 1], [0, 1]].diagonal
      diag.inplace - 1
      assert { diag == [0, 4] }

      assert { a.at([0, 1], [0, 1]).dup == [1, 5] }
      at = a.dup
      at.at([0, 1], [0, 1]).inplace - 1
      assert { at == [[0, 2, 3], [4, 4, 6]] }
    end

    sub_test_case "#{dtype}, frozen" do
      test "[]= on a frozen view raises whatever the subscript is" do
        # the store goes to a view derived from self, whose data object is the
        # root, so the check inside get_pointer_for_rw never reaches self
        a = dtype.new(5).seq
        v = a[1..3]
        v.freeze
        assert_raise(RuntimeError) { v[0] = 9 }
        assert_raise(RuntimeError) { v[0..1] = 9 }
        assert_raise(RuntimeError) { v[[0, 1]] = 9 }
        assert_raise(RuntimeError) { v[true] = 9 }
        assert_raise(RuntimeError) { v.store(9) }
        assert { a == dtype.new(5).seq }
      end

      test "[]= on a frozen array raises too" do
        a = dtype.new(5).seq
        a.freeze
        assert_raise(RuntimeError) { a[0] = 9 }
        assert_raise(RuntimeError) { a[0..1] = 9 }
        assert { a == dtype.new(5).seq }
      end

      test "[]= still writes when nothing is frozen" do
        a = dtype.new(5).seq
        v = a[1..3]
        v[0] = 9
        v[1..2] = 8
        assert { a == dtype[0, 9, 8, 8, 4] }
      end
    end

    sub_test_case "#{dtype}.from_binary" do
      test "frozen string" do
        shape = [2, 5]
        a = dtype.new(*shape)
        a.rand(0, 10)
        original_data = a.to_binary
        data = original_data.dup.freeze
        restored_a = dtype.from_binary(data, shape)
        assert { restored_a == a }
        restored_a[0, 0] += 1
        assert { restored_a != a }
        assert { data == original_data }
      end

      test "not frozen string" do
        shape = [2, 5]
        a = dtype.new(*shape)
        a.rand(0, 10)
        original_data = a.to_binary
        data = original_data.dup
        restored_a = dtype.from_binary(data, shape)
        assert { restored_a == a }
        restored_a[0, 0] += 1
        assert { restored_a != a }
        assert { data == original_data }
      end
    end

    sub_test_case "#{dtype}#store_binary" do
      test "frozen string" do
        shape = [2, 5]
        a = dtype.new(*shape)
        a.rand(0, 10)
        original_data = a.to_binary
        data = original_data.dup.freeze
        restored_a = dtype.new(*shape)
        restored_a.store_binary(data)
        assert { restored_a == a }
        restored_a[0, 0] += 1
        assert { restored_a != a }
        assert { data == original_data }
      end

      test "frozen string into an allocated array" do
        shape = [2, 5]
        a = dtype.new(*shape)
        a.rand(0, 10)
        data = a.to_binary.freeze
        restored_a = dtype.new(*shape).seq
        restored_a.store_binary(data)
        assert { restored_a == a }
        assert { restored_a.free }
      end

      test "not frozen string" do
        shape = [2, 5]
        a = dtype.new(*shape)
        a.rand(0, 10)
        original_data = a.to_binary
        data = original_data.dup
        restored_a = dtype.new(*shape)
        restored_a.store_binary(data)
        assert { restored_a == a }
        restored_a[0, 0] += 1
        assert { restored_a != a }
        assert { data == original_data }
      end

      test "string with offset" do
        a = dtype.new(2)
        a.rand(0, 10)
        b = dtype.new(1)
        b.store_binary(a.to_binary, dtype::ELEMENT_BYTE_SIZE)
        assert { b == a[1..1] }
      end

      test "non-string argument" do
        a = dtype.new(2)
        # RSTRING_PTR() on a non-String reads whatever the object's layout
        # happens to hold there, so these used to segfault or store garbage.
        [nil, 123, 1.5, :sym, {}, [0x7fffffff, 0x1234].freeze, /abc/].each do |bad|
          assert_raise(TypeError) { a.store_binary(bad) }
        end
      end

      test "a view is written at its own offset" do
        a = dtype.new(8).seq
        a[4..5].store_binary(dtype[9, 9].to_binary)
        assert_equal dtype[0, 1, 2, 3, 9, 9, 6, 7].to_a, a.to_a
      end

      test "a frozen string is copied into a view instead of replacing the base" do
        a = dtype.new(8).seq
        a[4..5].store_binary(dtype[7, 7].to_binary.freeze)
        assert_equal dtype[0, 1, 2, 3, 7, 7, 6, 7].to_a, a.to_a
        assert_equal 8 * dtype::ELEMENT_BYTE_SIZE, a.to_binary.bytesize
      end

      test "a strided view takes the bytes at its own elements" do
        a = dtype.new(8).seq
        assert_equal 4 * dtype::ELEMENT_BYTE_SIZE,
                     a[(0..7).step(2)].store_binary(dtype[9, 8, 7, 6].to_binary)
        assert_equal dtype[9, 1, 8, 3, 7, 5, 6, 7].to_a, a.to_a
      end

      test "a strided view reads back what store_binary wrote" do
        a = dtype.new(8).seq
        v = a[(0..7).step(2)]
        v.store_binary(dtype[5, 4, 3, 2].to_binary)
        assert_equal dtype[5, 4, 3, 2].to_a, v.to_a
        v.store_binary(v.to_binary)
        assert_equal dtype[5, 4, 3, 2].to_a, v.to_a
        assert_equal dtype[5, 1, 4, 3, 3, 5, 2, 7].to_a, a.to_a
      end

      # An index view can name an element more than once, and used to be refused
      # here because whole bytes from one address would have run past the base.
      # Going through store instead walks the list, so the base keeps its own
      # size and which of the writes lands is left open, the way it is for any
      # other assignment through such a view.
      test "an index view, which can name more elements than its base holds, is written through" do
        # The list names element zero 4096 times over a base of 4096, so bytes
        # laid from one address would fill the whole of it. Walking the list
        # writes that one element over and over and leaves the rest alone,
        # which is what the refusal here used to stand in for.
        a = dtype.new(4096).fill(7)
        v = a[[0] * 4096]
        assert_false v.contiguous?
        src = dtype.new(4096).seq(1)
        assert_equal 4096 * dtype::ELEMENT_BYTE_SIZE, v.store_binary(src.to_binary)
        assert_includes src.to_a, a.to_a[0]
        assert_equal dtype.new(4095).fill(7).to_a, a[1..-1].to_a
      end

      test "a zero-dimensional view is written at its own element" do
        a = dtype.new(4).seq
        a[2].store_binary(dtype[42].to_binary)
        assert_equal dtype[0, 1, 42, 3].to_a, a.to_a
      end

      test "freezing is reported before the shape of the view is" do
        a = dtype.new(8).seq
        v = a[(0..7).step(2)]
        v.freeze
        assert_raise(RuntimeError) { v.store_binary(dtype[9, 9, 9, 9].to_binary) }
      end
    end
  end

  test "cast any object that responds to to_a" do
    object = Struct.new(:to_a).new([1, 2, 3])
    assert { Cumo::NArray.cast(object) == [1, 2, 3] }
  end

  # A view marks the axes it wants reduced, and mulsum used to answer another
  # class by standing a copy of the receiver in its place, which does not carry
  # the marking. Numo answers the whole array here too.
  test "mulsum reduces the axes a view marked even when the operands differ" do
    a = Cumo::Int8.new(4, 6).seq % 5
    same = Cumo::Int8.new(4, 6).fill(2)
    types = [Cumo::SFloat, Cumo::DFloat, Cumo::Int32, Cumo::Int64]
    [[[:sum, true], [6]], [[true, :sum], [4]], [[:sum, :sum], []]].each do |index, shape|
      marked = a[*index]
      want = Cumo::DFloat.cast(a)[*index].mulsum(Cumo::DFloat.cast(same))
      assert_equal(shape, marked.mulsum(same).shape, index.inspect)
      types.each do |other|
        got = marked.mulsum(other.cast(same))
        assert_equal(shape, got.shape, "#{index.inspect} #{other}")
        assert { got == other.upcast(Cumo::Int8).cast(want) }
      end
    end
  end

  test "mulsum keeps the marking through the operand order it picks" do
    a = Cumo::Int8.new(4, 6).seq % 5
    wide = Cumo::SFloat.new(4, 6).fill(2.0)
    # The wider operand takes the receiver's place when nothing is marked, and
    # that is the path the marking has to survive.
    assert_equal([], a.mulsum(wide).shape)
    assert_equal([6], a[:sum, true].mulsum(wide).shape)
    assert_equal([4], a[true, :sum].mulsum(wide).shape)
    assert { a[:sum, true].mulsum(wide) == Cumo::SFloat.cast(a)[:sum, true].mulsum(wide) }
  end

  test "median of two middle elements whose sum the type cannot hold" do
    [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64].each do |t|
      max = t::MAX
      min = t::MIN
      means = {
        [max, max] => max, [max - 1, max] => max - 1, [0, max] => max / 2, [-1, max] => max / 2,
        [min, min] => min, [min, min + 1] => min + 1, [min, -1] => min / 2, [min, 0] => min / 2,
        [min, max] => 0, [-4, -1] => -2, [-1, 2] => 0
      }
      assert_equal(means.values, t.cast(means.keys).median(axis: 1).to_a, t)
      assert_equal([max], t[min, max, max, max].median.to_a, t)
    end
    [Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64].each do |t|
      max = t::MAX
      means = { [max, max] => max, [max - 1, max] => max - 1, [1, max] => (max + 1) / 2, [0, max] => max / 2 }
      assert_equal(means.values, t.cast(means.keys).median(axis: 1).to_a, t)
    end
    { Cumo::SFloat => [2.0**127, 2.0**-149], Cumo::DFloat => [2.0**1023, 2.0**-1074] }.each do |t, (large, tiny)|
      means = {
        [large, large * 1.5] => large * 1.25, [-large * 1.5, -large] => -large * 1.25, [t::MAX, t::MAX] => t::MAX,
        [-large, large] => 0.0, [tiny, tiny] => tiny, [large, Float::INFINITY] => Float::INFINITY
      }
      [false, true].each do |nan|
        assert_equal(means.values, t.cast(means.keys).median(axis: 1, nan: nan).to_a, "#{t} nan: #{nan}")
      end
      assert_equal([large], t[large, Float::NAN, large].median.to_a, t)
    end
  end

  # median and sort stood a copy of the receiver in its place before reading the
  # axes it marked, and the copy does not carry the marking. sort_index in the
  # same directory reads them first and copies after, which is what these do now.
  test "median and sort reduce the axes a view marked" do
    f = Cumo::SFloat.new(4, 6).seq + 1
    assert_equal(f.median(axis: 0).to_a, f[:sum, true].median.to_a, "median on axis 0")
    assert_equal(f.median(axis: 1).to_a, f[true, :sum].median.to_a, "median on axis 1")
    assert_equal(f.median.to_a, f[:sum, :sum].median.to_a, "median on every axis")
    assert_equal([1, 6], f[:sum, true].median(keepdims: true).shape, "median with keepdims")
    assert_equal([f.median(axis: 0).to_a], f[:sum, true].median(keepdims: true).to_a, "median with keepdims answers the axis")

    i = Cumo::Int32.cast([[3, 1, 2], [9, 8, 7], [4, 6, 5]])
    assert_equal(i.median(axis: 0).to_a, i[:sum, true].median.to_a, "median of an integer type")

    src = [[3, 1, 2, 9], [9, 8, 7, 0], [4, 6, 5, 1]]
    make = -> { Cumo::Int32.cast(src) }
    down = [[3, 1, 2, 0], [4, 6, 5, 1], [9, 8, 7, 9]]
    assert_equal(down, make.call.sort(axis: 0).to_a, "sort on axis 0 answers its columns")
    assert_equal(down, make.call[:sum, true].sort.to_a, "sort on axis 0")
    assert_equal(make.call.sort(axis: 1).to_a, make.call[true, :sum].sort.to_a, "sort on axis 1")

    # A column slice and an index-backed view reach the reduction by other
    # routes, and the marking has to survive those too.
    assert_equal(make.call[true, 0..2].sort(axis: 1).to_a,
                 make.call[true, 0..2][true, :sum].sort.to_a, "sort of a column slice")
    picked = Cumo::Int32[2, 0]
    assert_equal(make.call[picked, true].sort(axis: 1).to_a,
                 make.call[picked, true][true, :sum].sort.to_a, "sort of an index view")
    assert_equal([4, 2], make.call[picked, true].median(axis: 1).to_a, "median of an index view answers its rows")
    assert_equal(make.call[picked, true].median(axis: 1).to_a,
                 make.call[picked, true][true, :sum].median.to_a, "median of an index view")

    # The copy still runs where it ran before: sort writes the receiver only
    # when it was handed one to write, and median never writes its input.
    written = make.call
    written.inplace.sort
    assert_equal(make.call.sort.to_a, written.to_a, "inplace sort writes the receiver")
    left = make.call
    left.sort
    assert_equal(src, left.to_a, "sort leaves a plain receiver")
    whole = Cumo::SFloat[3, 1, 2]
    whole.median
    assert_equal([3.0, 1.0, 2.0], whole.to_a, "median leaves its input")
    assert(Cumo::SFloat[3.0, Float::NAN, 1.0].median(nan: true).to_a.first.nan?, "nan: still reaches the iterator")

    # inplace! is the only spelling that leaves both the marking and the flag
    # standing, and it writes the marked axes back through a view with no copy.
    flagged = make.call
    flagged[:sum, true].inplace!.sort
    assert_equal(down, flagged.to_a, "an inplace! marked view writes its columns back")

    # inplace hands back a view without the marking, which is settled as spec.
    assert_equal(make.call.sort.to_a, make.call[:sum, true].inplace.sort.to_a, "inplace drops the marking")

    # An argument can run Ruby while it is parsed, so the flag the copy turns on
    # has to be read before that and not after.
    sneaky = Class.new do
      def initialize(t) = @t = t
      def <=>(_other) = 0
      def to_int
        @t.inplace!
        0
      end
    end
    target = make.call
    target.sort(axis: (sneaky.new(target)..0))
    assert_equal(src, target.to_a, "a flag set while the axis is parsed does not reach the copy")
  end

  test "UPCAST names the types initialised after it" do
    all_types = [Cumo::DComplex, Cumo::DFloat, Cumo::SComplex, Cumo::SFloat, Cumo::HFloat, Cumo::BFloat,
                 Cumo::Int64, Cumo::UInt64, Cumo::Int32, Cumo::UInt32, Cumo::Int16,
                 Cumo::UInt16, Cumo::Int8, Cumo::UInt8, Cumo::Bit, Cumo::RObject]

    missing = all_types.flat_map { |a| all_types.reject { |b| a::UPCAST[b] }.map { |b| [a, b] } }
    undeclared = all_types.map { |a| [a, Cumo::Bit] } + [[Cumo::RObject, Cumo::RObject]]
    assert_equal(undeclared.map(&:to_s).sort, missing.map(&:to_s).sort)
    assert_equal([], all_types.reject { |a| a::UPCAST.frozen? })
    assert_equal([], all_types.select { |a| a::UPCAST.key?(false) })

    disagree = all_types.combination(2).select do |a, b|
      a::UPCAST[b] && b::UPCAST[a] && a::UPCAST[b] != b::UPCAST[a]
    end
    assert_equal([], disagree)

    assert_equal(Cumo::DFloat, Cumo::DFloat::UPCAST[Cumo::SFloat])
    assert_equal(Cumo::SFloat, Cumo::SFloat::UPCAST[Cumo::HFloat])
    assert_equal(Cumo::RObject, Cumo::Int8::UPCAST[Cumo::RObject])
    assert_equal(Cumo::RObject, Cumo::Bit::UPCAST[Cumo::RObject])
  end

  test "an unsigned type and Int8 meet in a type that holds both" do
    assert_equal(Cumo::Int16, Cumo::UInt8::UPCAST[Cumo::Int8])
    assert_equal(Cumo::Int32, Cumo::UInt16::UPCAST[Cumo::Int8])
    assert_equal(Cumo::Int64, Cumo::UInt32::UPCAST[Cumo::Int8])
    assert_equal(Cumo::Int64, Cumo::UInt64::UPCAST[Cumo::Int8])

    assert_equal([199], (Cumo::UInt8[200] + Cumo::Int8[-1]).to_a)
    assert_equal([199], (Cumo::Int8[-1] + Cumo::UInt8[200]).to_a)
    assert_equal([40001], (Cumo::UInt16[40000] + Cumo::Int8[1]).to_a)
    assert_equal([3_000_000_001], (Cumo::UInt32[3_000_000_000] + Cumo::Int8[1]).to_a)
  end

  sub_test_case "#dot between types" do
    dot_types = [
      Cumo::Int32,
      Cumo::Int64,
      Cumo::UInt8,
      Cumo::SFloat,
      Cumo::DFloat,
      Cumo::SComplex,
      Cumo::DComplex,
    ]

    dot_types.each do |atype|
      dot_types.each do |btype|
        test "#{atype}.dot(#{btype})" do
          upcast = atype::UPCAST[btype] || btype::UPCAST[atype]
          a = atype[1..6].reshape(2, 3)
          b = btype[1..6].reshape(3, 2)
          assert { a.dot(b).instance_of?(upcast) }
          assert { a.dot(b) == [[22, 28], [49, 64]] }
          assert { a.dot(btype[1..3]) == [14, 32] }
          assert { atype[1..3].dot(b) == [22, 28] }
          assert { atype[1..3].dot(btype[1..3]) == 14 }
        end
      end
    end
  end

  sub_test_case "reshape argument validation" do
    test "a negative size raises" do
      # A negative size used to be cast to size_t, so reshape(-2, -3) produced
      # a shape of [2**64-2, 2**64-3] whose product wraps back to 6 and passes
      # the "total size must be same" check.
      assert_raise(ArgumentError) { Cumo::DFloat.new(6).seq.reshape(-2, -3) }
      assert_raise(ArgumentError) { Cumo::DFloat.new(6).seq.reshape(2, -3) }
      assert_raise(ArgumentError) { Cumo::DFloat.new(6).seq.reshape(-6) }
      assert_raise(ArgumentError) { Cumo::DFloat.new(1).seq.reshape(-1, -1) }
      assert_raise(ArgumentError) { Cumo::DFloat.new(6).seq.reshape!(-2, -3) }
    end

    test "a zero total with an unfixed dimension raises" do
      # The unfixed dimension is solved by dividing by the total, so a zero
      # total used to reach a division by zero and abort with SIGFPE.
      assert_raise(ArgumentError) { Cumo::Int32[1, 2, 3].reshape(0, nil) }
      assert_raise(ArgumentError) { Cumo::DFloat.new(6).seq.reshape(0, true) }
    end

    test "an overflowing total raises" do
      # 2**30 * 2**30 * 16 is 2**64, which wraps to a total of zero.
      assert_raise(ArgumentError) { Cumo::DFloat.new(6).seq.reshape(2**30, 2**30, 16, nil) }
    end

    test "a valid reshape is unaffected" do
      a = Cumo::DFloat.new(6).seq
      assert { a.reshape(2, 3).shape == [2, 3] }
      assert { a.reshape(2, nil).shape == [2, 3] }
      assert { a.reshape(nil, 3).shape == [2, 3] }
      assert { a.reshape(6).to_a == [0, 1, 2, 3, 4, 5] }
      assert_raise(ArgumentError) { a.reshape(4, nil) }
      assert_raise(ArgumentError) { a.reshape(nil, nil) }
      assert_raise(ArgumentError) { a.reshape(0, 6) }
    end
  end

  test "Cumo::DFloat.cast(Cumo::RObject[1, nil, 3])" do
    assert_equal(Cumo::DFloat[1, Float::NAN, 3].format_to_a,
                 Cumo::DFloat.cast(Cumo::RObject[1, nil, 3]).format_to_a)
  end

  test "Cumo::RObject#free" do
    a = Cumo::RObject.new(3)
    a.seq
    assert { a.free }
    assert { !a.free }
  end

  test "GC does not raise with Cumo::RObject" do
    5.times { Cumo::RObject.new(1000).seq.sum }
    assert_nothing_raised { GC.start }
  end

  test "Cumo::RObject#format with a long element" do
    ['A' * 47, 'A' * 48, 'A' * 4096].each do |src|
      a = Cumo::RObject[src]

      formatted = a.format
      assert_kind_of(Cumo::RObject, formatted)
      assert_equal([src], formatted.to_a)

      formatted = a.format_to_a
      assert_kind_of(Array, formatted)
      assert_equal([src], formatted)
    end
  end

  test "Cumo::RObject with a scalar operand" do
    a = Cumo::RObject.new(3)
    a.store(1)
    assert_equal([1, 1, 1], a.to_a)
    assert_equal([1, 2, 3], (Cumo::RObject.new(3).seq + 1).to_a)
  end

  test "Cumo::RObject view" do
    a = Cumo::RObject[0, 1, 2, 3, 4, 5]

    assert_equal([0, 1, 2], a[0..2].copy.to_a)
    assert_equal(3, a[0..2].sum)
    assert_equal(6, a[[0, 2, 4]].sum)
    assert_equal([0, 4, 8], (a[[0, 2, 4]] + a[[0, 2, 4]]).to_a)

    a[[0, 2, 4]] = Cumo::RObject[10, 20, 30]
    assert_equal([10, 1, 20, 3, 30, 5], a.to_a)
  end

  test "Cumo::RObject 2-d view" do
    a = Cumo::RObject.new(3, 4).seq
    b = a[true, [3, 1, 0, 2]]

    assert_equal([[3, 1, 0, 2], [7, 5, 4, 6], [11, 9, 8, 10]], b.to_a)
    assert_equal([[6, 2, 0, 4], [14, 10, 8, 12], [22, 18, 16, 20]], (b + b).to_a)
    assert_equal([21, 15, 12, 18], b.sum(axis: 0).to_a)
  end

  test "single element array" do
    assert { Cumo::SFloat[1].mean == 1.0 }
    assert { Cumo::DFloat[1].mean == 1.0 }
    assert { Cumo::SComplex[1].mean == 1.0 }
    assert { Cumo::DComplex[1].mean == 1.0 }

    assert { Cumo::SFloat[1].var.to_f.nan? }
    assert { Cumo::DFloat[1].var.to_f.nan? }
    assert { Cumo::SComplex[1].var.to_f.nan? }
    assert { Cumo::DComplex[1].var.to_f.nan? }

    assert { Cumo::SFloat[1].stddev.to_f.nan? }
    assert { Cumo::DFloat[1].stddev.to_f.nan? }
    assert { Cumo::SComplex[1].stddev.to_f.nan? }
    assert { Cumo::DComplex[1].stddev.to_f.nan? }

    assert { Cumo::SFloat[1].rms == 1.0 }
    assert { Cumo::DFloat[1].rms == 1.0 }
    assert { Cumo::SComplex[1].rms == 1.0 }
    assert { Cumo::DComplex[1].rms == 1.0 }

    assert { Cumo::Int32[1].mean == 1.0 }
    assert { Cumo::Int32[1].var.to_f.nan? }
    assert { Cumo::Int32[1].stddev.to_f.nan? }
    assert { Cumo::Int32[1].rms == 1.0 }
  end

  test "mean, var, stddev and rms of an integer array" do
    int_types = types.select { |dtype| dtype.name.include?("Int") }
    int_types.each do |dtype|
      a = dtype[[1, 2, 3], [5, 7, 11]]
      ref = Cumo::DFloat.cast(a)

      [[], [0], [1]].each do |axis|
        assert { a.mean(*axis).instance_of?(Cumo::DFloat) }
        assert { (a.mean(*axis) - ref.mean(*axis)).abs.max.extract_cpu < 1e-12 }
        assert { (a.var(*axis) - ref.var(*axis)).abs.max.extract_cpu < 1e-12 }
        assert { (a.stddev(*axis) - ref.stddev(*axis)).abs.max.extract_cpu < 1e-12 }
        assert { (a.rms(*axis) - ref.rms(*axis)).abs.max.extract_cpu < 1e-12 }
      end

      assert { a.mean == 29.0 / 6 }
      assert { a.mean(0) == [3, 4.5, 7] }
      assert { a.mean(axis: 1, keepdims: true).shape == [2, 1] }
    end
  end

  test "concatenate with empty arrays" do
    a = Cumo::DFloat[1, 2, 3]
    empty = Cumo::DFloat[]
    assert { Cumo::NArray.concatenate([empty, a]) == [1, 2, 3] }
    assert { Cumo::NArray.concatenate([a, empty]) == [1, 2, 3] }
    assert { Cumo::NArray.concatenate([empty, empty]) == [] }
    assert { a.concatenate(empty) == [1, 2, 3] }
    assert { empty.concatenate(a) == [1, 2, 3] }
    assert { empty.concatenate(empty) == [] }
  end

  test "empty array leaves no CUDA error behind" do
    {
      Cumo::DFloat => [1.0, 2.0, 3.0, 4.0],
      Cumo::Int32 => [1, 2, 3, 4],
      Cumo::SComplex => [Complex(1), Complex(2), Complex(3), Complex(4)],
    }.each do |dtype, expected|
      empty = dtype.new(0)
      assert_equal([], empty.seq.to_a)
      assert_equal([], (empty + 1).to_a)
      assert_equal([], empty.copy.to_a)
      assert_equal([], (empty * empty).to_a)
      assert_equal([], dtype.new(4).seq[[]].to_a)

      # an error left behind by the launches above surfaces on the next one
      assert_equal(expected, (dtype.new(4).seq + 1).to_a)
    end
  end

  test "parse" do
    assert { Cumo::DFloat.parse("2 -3 5\n4 9 7\n2 -1 6") == Cumo::DFloat[[2, -3, 5], [4, 9, 7], [2, -1, 6]] }
    assert { Cumo::DFloat.parse("1 2; 3 4") == Cumo::DFloat[[1, 2], [3, 4]] }
  end

  test "parse rejects non-literal tokens" do
    ['system("id")', '`id`', 'Kernel.exit', '$stdout', 'self', 'x', 'TRUE', 'True', '[1, 2]'].each do |src|
      assert_raise(ArgumentError) { Cumo::DFloat.parse(src) }
    end
  end

  test "parse rejects expressions" do
    ['1+1', '2*3', '3/4', '3r', '1/3r'].each do |src|
      assert_raise(ArgumentError) { Cumo::DFloat.parse(src) }
    end
  end

  test "parse error names the token" do
    error = assert_raise(ArgumentError) { Cumo::DFloat.parse('1 2 oops 4') }
    assert { error.message.include?('oops') }
  end

  test "parse integer literals" do
    assert { Cumo::Int64.parse('1 -3 +4 1_000') == Cumo::Int64[[1, -3, 4, 1000]] }
    assert { Cumo::Int64.parse('0x1f -0x1f 0b101 0o17 017') == Cumo::Int64[[31, -31, 5, 15, 15]] }
  end

  test "parse float literals" do
    assert { Cumo::DFloat.parse('1.5 -2.5 1e5 1.2e-3') == Cumo::DFloat[[1.5, -2.5, 100_000.0, 0.0012]] }
  end

  test "parse complex literals" do
    expected = Cumo::DComplex[[Complex(0, 2), Complex(2, 3), Complex(0, -2), Complex(0, 1.5)]]
    assert { Cumo::DComplex.parse('2i 2+3i -2i 1.5i') == expected }
  end

  test "parse boolean literals" do
    assert { Cumo::NArray.parse('true false nil') == Cumo::Bit[[1, 0, 0]] }
    assert { Cumo::NArray.parse("true false\nfalse true") == Cumo::Bit[[1, 0], [0, 1]] }
  end

  test "argmax/argmin" do
    [Cumo::DFloat, Cumo::Int32, Cumo::UInt8].each do |dtype|
      a = dtype[3, 4, 1, 2]
      assert { a.argmax == 1 }
      assert { a.argmin == 2 }

      b = dtype[[3, 4, 1], [2, 0, 5]]
      assert { b.argmax == 5 }
      assert { b.argmin == 4 }
      assert { b.argmax(axis: 1) == [1, 2] }
      assert { b.argmax(axis: 0) == [0, 0, 1] }
      assert { b.argmin(axis: 1) == [2, 1] }
      assert { b.argmin(axis: 0) == [1, 1, 0] }
      assert { b.at(b.argmax(axis: 0), 0..-1) == [3, 4, 5] }
      assert { b.at(b.argmin(axis: 0), 0..-1) == [2, 0, 1] }
    end

    # NaN-aware (nan:true returns the NaN position; nan:false ignores NaN)
    c = Cumo::DFloat[3.0, Float::NAN, 1.0, 5.0]
    assert { c.argmax == 3 }
    assert { c.argmax(nan: true) == 1 }
    assert { c.argmin == 2 }
    assert { c.argmin(nan: true) == 1 }
  end

  # Ruby floors the quotient and gives the remainder the divisor's sign. C
  # truncates toward zero, so every type but RObject, which asks Ruby, used to
  # part company with it once the signs differed, and the floats were wrong
  # even for positive input because the quotient was not rounded at all.
  test "divmod and modulo follow Ruby on every signed type" do
    # the divisible pairs are here for the remainder of zero, which must be
    # left alone rather than pushed to the divisor's sign
    pairs = [[7, 3], [-7, 3], [7, -3], [-7, -3], [6, 3], [-6, 3], [6, -3], [-6, -3]]
    [
      Cumo::DFloat,
      Cumo::SFloat,
      Cumo::Int8,
      Cumo::Int16,
      Cumo::Int32,
      Cumo::Int64,
      Cumo::RObject
    ].each do |dtype|
      float = dtype == Cumo::DFloat || dtype == Cumo::SFloat
      pairs.each do |x, y|
        value = float ? x.to_f : x
        want_q, want_r = value.divmod(y)
        q, r = dtype[value].divmod(y)
        label = "#{dtype} #{x} #{y}"
        assert_equal(want_q, q.to_a.first, label)
        assert_equal(want_r, r.to_a.first, label)
        assert_equal(value % y, (dtype[value] % y).to_a.first, label)
        # what divmod means: the pair puts the value back together
        assert_equal(value, q.to_a.first * y + r.to_a.first, label)
      end
    end
  end

  test "division rounds the quotient down as Ruby does on every signed type" do
    xs = [7, -7, 7, -7, 6, -6, 6, -6]
    ys = [2, 2, -2, -2, 2, 2, -2, -2]
    want = xs.zip(ys).map { |x, y| x / y }
    [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64].each do |dtype|
      a = dtype[*xs]
      b = dtype[*ys]
      assert_equal(want, (a / b).to_a, "#{dtype} array by array")
      assert_equal(want, a.divmod(b)[0].to_a, "#{dtype} divmod")
      assert_equal(xs.map { |x| x / -2 }, (a / -2).to_a, "#{dtype} array by scalar")
      assert_equal(ys.map { |y| -7 / y }, (-7 / b).to_a, "#{dtype} scalar by array")
      c = a.dup
      c.inplace / b
      assert_equal(want, c.to_a, "#{dtype} inplace")
      d = a.dup
      d.inplace / -2
      assert_equal(xs.map { |x| x / -2 }, d.to_a, "#{dtype} inplace by scalar")
    end
  end

  # DATA_MIN / -1 is left out: Ruby's answer does not fit the type
  test "division rounds the quotient down at the ends of a signed type" do
    { Cumo::Int8 => 8, Cumo::Int16 => 16, Cumo::Int32 => 32, Cumo::Int64 => 64 }.each do |dtype, bits|
      low = -(1 << (bits - 1))
      high = (1 << (bits - 1)) - 1
      pairs = [[low, 3], [low, -3], [low, 1], [low, high], [high, low], [low, low], [high, -1], [0, -1], [-1, 2], [1, -2]]
      xs, ys = pairs.transpose
      assert_equal(pairs.map { |x, y| x / y }, (dtype[*xs] / dtype[*ys]).to_a, dtype.to_s)
    end
  end

  test "division rounds the quotient down with a transposed operand on either side" do
    x = Cumo::Int32.new(64, 64).seq(-2048)
    y = Cumo::Int32.cast(Array.new(64) { |i| Array.new(64) { |j| [-3, -2, -1, 1, 2, 3][(i + j) % 6] } })
    [[x.transpose, y], [x, y.transpose]].each do |p, q|
      want = p.to_a.flatten.zip(q.to_a.flatten).map { |s, t| s / t }
      assert_equal(want, (p / q).to_a.flatten)
    end
  end

  # The quotient a float divmod answers is a whole number, which it only is
  # once it has been rounded: (x - r) / y lands beside one often enough that a
  # third of a percent of double pairs miss it.
  test "divmod on floats answers a whole quotient" do
    [
      [Cumo::DFloat, -200.0, 3.2],
      [Cumo::DFloat, -200.0, -6.3],
      [Cumo::DFloat, 200.0, -3.2],
      [Cumo::SFloat, -200.0, -1.6]
    ].each do |dtype, x, y|
      q, r = dtype[x].divmod(y)
      label = "#{dtype} #{x} #{y}"
      assert_equal(q.to_a.first.floor, q.to_a.first, label)
      assert_equal(x.divmod(y).first, q.to_a.first, label)
      assert_in_delta(x.divmod(y).last, r.to_a.first, dtype == Cumo::SFloat ? 1e-4 : 1e-9, label)
    end
  end

  # x - r runs off the bottom of the type, so the quotient is corrected in
  # place instead
  test "divmod holds at the low end of a signed type" do
    [
      [Cumo::Int8, -128],
      [Cumo::Int16, -32_768],
      [Cumo::Int32, -2_147_483_648],
      [Cumo::Int64, -9_223_372_036_854_775_808]
    ].each do |dtype, low|
      q, r = dtype[low].divmod(3)
      assert_equal(low.divmod(3), [q.to_a.first, r.to_a.first], dtype.to_s)
    end
  end

  test "divmod by an infinite divisor follows Ruby" do
    q, r = Cumo::DFloat[-7.0].divmod(Float::INFINITY)
    assert_equal([-1.0, Float::INFINITY], [q.to_a.first, r.to_a.first])
  end

  test "divmod on unsigned types is unchanged" do
    [Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64].each do |dtype|
      q, r = dtype[7, 9].divmod(4)
      assert_equal([[1, 2], [3, 1]], [q.to_a, r.to_a], dtype.to_s)
      assert_equal([3, 1], (dtype[7, 9] % 4).to_a, dtype.to_s)
    end
  end

  # a short array takes the scalar path, this many take the kernel
  test "divmod follows Ruby through the kernel too" do
    n = 1 << 16
    a = Cumo::Int32.new(n).seq(-n / 2)
    q, r = a.divmod(3)
    got = [q.to_a, r.to_a]
    want = (0...n).map { |i| (i - n / 2).divmod(3) }
    assert_equal(want.transpose, got)

    f = Cumo::DFloat.new(n).seq(-n / 2.0)
    fq, fr = f.divmod(3)
    fwant = (0...n).map { |i| (i - n / 2.0).divmod(3) }
    fq_want, fr_want = fwant.transpose
    assert_equal([fq_want.map(&:to_f), fr_want], [fq.to_a, fr.to_a])
  end

  # The quotient goes into the buffer of an inplace operand, or of one divmod
  # converted for itself, so both operands have to be read before it is written.
  test "divmod reads both operands before it writes the quotient" do
    ways = {
      "self inplace" => ->(a, b) { a.inplace.divmod(b) },
      "other inplace" => ->(a, b) { a.divmod(b.inplace) },
      "both inplace" => ->(a, b) { a.inplace.divmod(b.inplace) },
      "other an Array" => ->(a, b) { a.divmod(b.to_a) },
      "other of another class" => ->(a, b) { a.divmod(Cumo::Int8.cast(b)) },
      "self of another class" => ->(a, b) { Cumo::Int8.cast(a).divmod(b) },
      "self an inplace view" => lambda { |a, b|
        base = a.class.zeros(a.size * 2)
        base[(0..-1).step(2)] = a
        base[(0..-1).step(2)].inplace.divmod(b)
      }
    }
    unsigned = [Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64]
    signed = [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64]
    floats = [Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat]
    (unsigned + signed + floats).each do |dtype|
      x = [7, -7, 100, 5, -1, 9, 8]
      y = [3, 3, -7, 5, 2, 10, 3]
      x, y = [x, y].map { |v| v.map(&:abs) } if unsigned.include?(dtype)
      want = x.zip(y).map { |v, w| v.divmod(w) }.transpose
      ways.each do |label, way|
        assert_equal(want, way.call(dtype[*x], dtype[*y]).map(&:to_a), "#{dtype} #{label}")
      end
    end
  end

  test "divmod by a number answers what an array of it does" do
    integers = [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64]
    floats = [Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat]
    (integers + floats).each do |dtype|
      base = dtype[7, 100, 5, 0, 9, 8, 1, 127]
      base[3..] = [-7, -1, 0, -127, -100] unless dtype.name.include?("UInt")
      arrays = [base, base.reshape(2, 4).transpose, base[(0..-1).step(3)], base[[3, 0, 0, 5]], dtype.cast(7), dtype.new(0)]
      numbers = dtype.name.include?("UInt") ? [3, 200] : [3, -3]
      numbers += [0.5, -2.5, Float::INFINITY, 0.0] if floats.include?(dtype)
      arrays.product(numbers) do |a, number|
        want = a.divmod(a.class.new(a.shape).fill(number))
        assert_equal(want.map { |x| [x.class, x.shape, x.to_binary] }, a.divmod(number).map { |x| [x.class, x.shape, x.to_binary] }, [dtype, a.shape, number])
      end

      want = base.to_a.map { |x| x.divmod(3) }.transpose
      r = base.inplace.divmod(3)[1]
      assert_equal(want, [base, r].map(&:to_a), dtype)
    end
  end

  test "divmod by zero raises for an integer type with elements" do
    a = Cumo::Int32[1, 2]
    assert_raise(ZeroDivisionError) { a.divmod(0) }
    assert_raise(ZeroDivisionError) { a.inplace.divmod(0) }
    assert_equal([1, 2], a.to_a)
    assert_equal([[], []], Cumo::Int32[].divmod(0).map(&:to_a))
    assert_raise(RangeError) { a.divmod(2**40) }
  end

  test "an inplace divmod leaves the quotient in self and other alone" do
    a = Cumo::Int32[7, -7]
    b = Cumo::Int32[3, 3]
    q, r = a.inplace.divmod(b)
    assert_equal([[2, -3], [1, 2], [2, -3], [3, 3]], [q, r, a, b].map(&:to_a))
  end

  test "divmod returns quotient and remainder" do
    [Cumo::Int32, Cumo::Int64, Cumo::RObject].each do |dtype|
      a = dtype[17, 20, 23]
      b = dtype[5, 6, 7]
      q, r = a.divmod(b)
      assert { q == [3, 3, 3] }
      assert { r == [2, 2, 2] }
    end

    # floored division semantics with negatives (Cumo::RObject was returning
    # the quotient as the remainder before the fix)
    q, r = Cumo::RObject[-7, 7, 17].divmod(Cumo::RObject[3, 3, 5])
    assert { q == [-3, 2, 3] }
    assert { r == [2, 1, 2] }
  end

  test "a number given to maximum, divmod, insert, hstack, poly and real= does not synchronize" do
    script = <<~'RUBY'
      require "cumo/narray"
      $stderr.sync = true
      [Cumo::SFloat, Cumo::Int32].each do |dtype|
        x = dtype.new(64).seq(1)
        dtype.maximum(x, 2)
        dtype.minimum(2, x)
        x.poly(1, 2, 3)
        x.outer(2)
        x.append(2)
        x.divmod(3)
        x.insert(3, 1)
        x.insert(-1, [1, 2])
        x.delete(3)
        x.delete(3..5)
        x.delete(3...64)
        y = x.reshape(8, 8)
        y.insert(3, 1, axis: 1)
        y.delete(-1, 1)
        dtype.hstack([x, 2])
        dtype.hstack([1, 2])
        dtype.vstack([x[0..0], 2])
        dtype.dstack([x[0..0], 2])
        dtype.column_stack([x[0..0], 2])
      end
      x = Cumo::DFloat.new(64).seq(1)
      Cumo::DFloat.maximum(x, 2.0, nan: true)
      x.divmod(0.5)
      # the array the loop cast for 0.5 is the quotient here
      x.sum.divmod(0.5)[0] + x
      Cumo::DComplex.new(64).seq.real = 2.0
      # the fill was of the memory that is let go of
      reused = Cumo::SFloat.cast(5)
      reused.allocate
      reused.free
      reused.fill(1)
      print "done"
    RUBY
    out = run_child(script, env: { "RUBYOPT" => nil, "CUMO_SHOW_WARNING" => "1" })
    assert_equal("done", out.lines.last)
    assert_not_include(out, "synchronizes with CPU")
  end

  test "a number given while the GPU is busy reaches the kernel" do
    slow = Cumo::SFloat.new(3000, 3000).seq
    (store_types - [Cumo::RObject, Cumo::Bit]).each do |dtype|
      x = dtype.new(4).seq(1)
      calls = { "poly" => [-> { x.poly(1, 2) }, [3, 5, 7, 9]] }
      calls["maximum"] = [-> { dtype.maximum(x, 3) }, [3, 3, 3, 4]] if dtype.respond_to?(:maximum)
      calls["divmod"] = [-> { x.divmod(3)[0] }, [0, 0, 1, 1]] if x.respond_to?(:divmod)
      calls["real="] = [-> { x.dup.tap { |y| y.real = 5 } }, [5] * 4] if x.respond_to?(:real=)
      calls["insert"] = [-> { x.insert(1, 5) }, [1, 5, 2, 3, 4]]
      calls["delete"] = [-> { x.delete(1) }, [1, 3, 4]]
      calls["hstack"] = [-> { dtype.hstack([6, x, 5]) }, [6, 1, 2, 3, 4, 5]]
      calls["hstack of numbers"] = [-> { dtype.hstack([6, 5]) }, [6, 5]]
      calls.each do |name, (call, want)|
        Array.new(4) { dtype.new(1).fill(9) }.each(&:free)
        slow.dot(slow).free
        result = call.call
        assert_equal(dtype[*want].to_a, result.to_a, "#{dtype} #{name}")
      end
    end
  end

  # A child starts without a stream, and whether one was made is what decides.
  test "an Array written to one element or apart returns while the GPU works" do
    omit "a launch waits for its kernel here" if ENV["CUDA_LAUNCH_BLOCKING"] == "1"
    omit "giving memory back waits without the pool" unless Cumo::CUDA::MemoryPool.enabled?
    result = run_child(<<~'RUBY')
      require "cumo/narray"
      def into(dtype, *index, values) = dtype.new(4, 3).fill(0).tap { |a| a[*index] = values }
      types = [Cumo::Int8, Cumo::Int64, Cumo::HFloat, Cumo::SFloat, Cumo::DComplex, Cumo::Bit]
      calls = types.flat_map do |t|
        [[-> { t[1] }, [1]],
         [-> { t[[1]] }, [[1]]],
         [-> { t[0..0] }, [0]],
         [-> { t[*[1] * 70] }, [1] * 70],
         [-> { into(t, 1, 2..2, [1]) }, [[0, 0, 0], [0, 0, 1], [0, 0, 0], [0, 0, 0]]],
         [-> { into(t, true, 1, [1, 0, 1]) }, [[0, 1, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0]]],
         [-> { into(t, [2, 0], 0, [1, 1]) }, [[1, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0]]]]
      end
      slow = Cumo::SFloat.new(3000, 3000).fill(1)
      calls.each { |call, _| call.call }
      wrong = calls.each_with_index.reject do |(call, want), _|
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        2.times { slow.dot(slow).free }
        got = call.call
        early = !Cumo::CUDA::Runtime.cudaStreamQuery(0)
        Array.new(8) { Cumo::UInt8.new(512).fill(0x3a) }
        early && got.to_a == want
      end
      Cumo::CUDA::Stream.new
      slow.dot(slow).free
      got = Cumo::SFloat[1]
      print wrong.map { |_, i| [types[i / 7], i % 7] }, !Cumo::CUDA::Runtime.cudaStreamQuery(0), got.to_a
    RUBY
    assert_equal("[]true[1.0]", result)
  end

  SEND_PRELUDE = <<~'RUBY'
    require "cumo/narray"
    SLOW = Cumo::SFloat.new(3000, 3000).fill(1)
    def while_busy
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      2.times { SLOW.dot(SLOW).free }
      calculated = Cumo::CUDA::Event.new.record
      result = yield
      [!calculated.done?, result]
    end
  RUBY

  # A child starts without a stream, and whether one was made is what decides.
  test "from_binary, store_binary, an Array of many rows and lists of indices return while the GPU works" do
    omit "a launch waits for its kernel here" if ENV["CUDA_LAUNCH_BLOCKING"] == "1"
    omit "giving memory back waits without the pool" unless Cumo::CUDA::MemoryPool.enabled?
    result = run_child(SEND_PRELUDE + <<~'RUBY')
      to = Cumo::Int32.new(1000).fill(0)
      rows = Array.new(200) { |i| [i] * 30 }
      cube = Cumo::Int32.new(3, 3, 3).seq
      x = Cumo::DFloat[1, 2]
      calls = {
        "from_binary" => [-> { Cumo::Int32.from_binary([1, 2, 3].pack("l*")) }, [1, 2, 3]],
        "store_binary" => [-> { to.store_binary([7].pack("l") * 1000) && to }, [7] * 1000],
        "3 MB" => [-> { Cumo::UInt8.from_binary("\1" * 3_000_000) }, [1] * 3_000_000],
        "rows" => [-> { Cumo::Int32[*rows] }, rows],
        "rows of one" => [-> { Cumo::Int32[[1], [2], [3], [4]] }, [[1], [2], [3], [4]]],
        "rows of bits" => [-> { Cumo::Bit[*rows.map { |r| r.map { |v| v % 2 } }] }, rows.map { |r| r.map { |v| v % 2 } }],
        "three lists of indices" => [-> { cube[[2, 0], [1, 2], [0, 2]] }, [[[21, 23], [24, 26]], [[3, 5], [6, 8]]]],
        "a list of indices again" => [-> { Array.new(5) { |i| cube[0, 0, [i % 3, 1]] } }, [[0, 1], [1, 1], [2, 1], [0, 1], [1, 1]]],
        "at again" => [-> { Array.new(5) { |i| cube.at([0], [1], [i % 3]) } }, [[3], [4], [5], [3], [4]]],
        "poly again" => [-> { Array.new(5) { |i| x.poly(i, x, 1) } }, Array.new(5) { |i| [i + 2, i + 8] }]
      }
      wrong = calls.reject do |_, (call, want)|
        while_busy(&call)
        early, got = while_busy(&call)
        early && (got.is_a?(Array) ? got.map(&:to_a) : got.to_a) == want
      end
      print wrong.keys
    RUBY
    assert_equal("[]", result)
  end

  test "from_binary and store_binary warn of waiting only when they wait" do
    omit "a launch waits for its kernel here" if ENV["CUDA_LAUNCH_BLOCKING"] == "1"
    calls = {
      "a = Cumo::UInt8.from_binary('1' * 100); a.store_binary('2' * 100)" => [],
      "a = Cumo::UInt8.from_binary('1' * 5_000_000); a.store_binary('2' * 5_000_000)" => %w[from_binary store_binary],
      "while_busy { 4.times { Cumo::UInt8.from_binary('1' * 1_000_000) } }" => [],
      "while_busy { 5.times { Cumo::UInt8.from_binary('1' * 1_000_000) } }" => %w[from_binary]
    }
    warned = calls.keys.to_h do |call|
      out = run_child(SEND_PRELUDE + call, env: { "RUBYOPT" => nil, "CUMO_SHOW_WARNING" => "1" })
      [call, out.scan(/from_binary|store_binary/)]
    end
    assert_equal(calls, warned)
  end

  test "copies to the device that are queued at once keep their bytes" do
    result = run_child(SEND_PRELUDE + <<~'RUBY')
      send_bytes = lambda do |byte, size|
        bytes = byte.chr * size
        array = Cumo::UInt8.from_binary(bytes)
        bytes.replace("\0" * size)
        array
      end
      sizes = [1, 63, 64, 65, 4096, 100_000, 1_000_000, 1_048_576, 1_048_577, 2_500_000, 4_194_304, 4_194_305]
      wrong = sizes.reject do |size|
        _, sent = while_busy { Array.new(10) { |i| send_bytes.call(i + 1, size) } }
        sent.each_with_index.all? { |array, i| array.eq(i + 1).all? }
      end
      _, sent = while_busy { Array.new(12) { |i| Thread.new { send_bytes.call(i + 1, 300_000) } }.map(&:value) }
      wrong << :threads unless sent.each_with_index.all? { |array, i| array.eq(i + 1).all? }
      _, sent = while_busy { send_bytes.call(7, 3_000_000) }
      stream = Cumo::CUDA::Stream.new(non_blocking: true)
      sum = nil
      stream.with { sum = sent.sum }
      wrong << :stream unless sum.to_i == 21_000_000
      print wrong
    RUBY
    assert_equal("[]", result)
  end

  # A non-blocking stream is ordered after no other, the null stream included.
  def each_number_on_two_streams
    null = Cumo::CUDA::Stream.null
    one, other = Array.new(2) { Cumo::CUDA::Stream.new(non_blocking: true) }
    slow = Cumo::SFloat.new(3000, 3000).seq
    slow.dot(slow).free
    { "null" => [null, one], "one" => [one, other], "one to null" => [one, null] }.each do |name, (first, second)|
      3.times do
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        first.use
        Array.new(4) { Cumo::SFloat.new(1).fill(9) }.each(&:free)
        3.times { slow.dot(slow).free }
        result = yield(second)
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        assert_equal([5, 7], result.to_a, name)
      end
    end
  ensure
    Cumo::CUDA::Stream.null.use
  end

  test "an array cast from a number is ready for another stream once used" do
    x = Cumo::SFloat[1, 7]
    each_number_on_two_streams do |other|
      number = Cumo::SFloat.cast(5)
      Cumo::SFloat.maximum(x, number)
      other.use
      Cumo::SFloat.maximum(x, number)
    end
  end

  test "an array cast from a number is ready for another stream once allocated" do
    x = Cumo::SFloat[1, 7]
    each_number_on_two_streams do |other|
      number = Cumo::SFloat.cast(5)
      number.allocate
      other.use
      Cumo::SFloat.maximum(x, number.view)
    end
  end

  test "an array cast from a number is ready for another stream outside of a loop" do
    row = Cumo::SFloat[[1, 2]]
    each_number_on_two_streams do |other|
      number = Cumo::SFloat.cast(5)
      number.allocate
      other.use
      number.expand_dims(0).expand_dims(0).dot(row)[0, true] - Cumo::SFloat[0, 3]
    end
  end

  # Two numbers are stacked as views of them.
  test "an array cast from a number is ready for another stream that stacks it" do
    [Cumo::SFloat[7], Cumo::SFloat.cast(7).tap(&:to_a)].each do |tail|
      each_number_on_two_streams do |other|
        number = Cumo::SFloat.cast(5)
        number.allocate
        other.use
        Cumo::SFloat.hstack([number, tail])
      end
      each_number_on_two_streams do |other|
        number = Cumo::SFloat.cast(5)
        number.define_singleton_method(:allocate) { super().tap { other.use } }
        Cumo::SFloat.hstack([number, tail])
      end
    end
  end

  # allocate runs for the result, for the number, and for the result again.
  test "a stack whose result is freed while a number is given its memory" do
    script = <<~'RUBY'
      require "cumo/narray"
      other = Cumo::CUDA::Stream.new(non_blocking: true)
      slow = Cumo::SFloat.new(3000, 3000).seq
      slow.dot(slow).free
      tail = Cumo::SFloat.new(1000).fill(7)
      steps = []
      Cumo::SFloat.prepend(Module.new do
        define_method(:allocate) { super().tap { steps.shift&.call(self) } }
      end)
      stack = lambda do |&again|
        result = nil
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        Array.new(4) { Cumo::SFloat.new(1).fill(9) }.each(&:free)
        3.times { slow.dot(slow).free }
        steps.replace([->(a) { result = a }, ->(_) { result.free }, again])
        answer = Cumo::SFloat.hstack([5, tail])
        raise "allocate did not run again" unless steps.empty?
        Cumo::CUDA::Stream.null.use
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        answer[[0, 1, -1]].to_a
      end
      answers = Array.new(3) { stack.call { other.use } }
      freed = begin
        stack.call { tail.free }
      rescue RuntimeError => e
        e.message
      end
      print [answers.uniq, freed].inspect
    RUBY
    assert_equal('[[[5.0, 7.0, 7.0]], "cannot read unallocated NArray"]', run_child(script, env: { "RUBYOPT" => nil }))
  end

  test "a number does not come after what another stream writes over it" do
    x = Cumo::SFloat[1, 7]
    each_number_on_two_streams do |other|
      number = Cumo::SFloat.cast(3)
      number.allocate
      other.use
      number.fill(5)
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      Cumo::SFloat.maximum(x, number)
    end
  end

  # The quotient goes into the array that the loop cast for the divisor, so the
  # second allocate is the one of the remainder. In poly it is the one of the 0.
  test "a number is ready when giving another array its memory switches the stream" do
    script = <<~'RUBY'
      require "cumo/narray"
      other = Cumo::CUDA::Stream.new(non_blocking: true)
      slow = Cumo::SFloat.new(3000, 3000).seq
      slow.dot(slow).free
      x = Cumo::SFloat.cast(15)
      x.to_a
      left = 0
      Cumo::SFloat.prepend(Module.new do
        define_method(:allocate) do
          other.use if (left -= 1).zero?
          super()
        end
      end)
      calls = [-> { x.divmod(3)[0] }, -> { x.poly(5, 0) }]
      answers = (calls * 3).map do |call|
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        4.times { Cumo::SFloat.new(1).fill(9).free }
        3.times { slow.dot(slow).free }
        left = 2
        answer = call.call
        switched = !Cumo::CUDA::Stream.current.null?
        Cumo::CUDA::Stream.null.use
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        [switched, answer.to_a]
      end
      print answers.uniq.inspect
    RUBY
    assert_equal("[[true, [5.0]]]", run_child(script, env: { "RUBYOPT" => nil }))
  end

  test "casting a number converts it once" do
    number = Class.new(Numeric) do
      attr_reader :calls

      def to_f
        @calls = @calls.to_i + 1
        5.0
      end
    end.new
    [Cumo::SFloat.cast(number), Cumo::SFloat.cast(number).freeze].each do |a|
      a.allocate
      assert_equal([5], a.to_a)
      a.allocate
      assert_equal([5], a.to_a)
    end
    assert_equal(2, number.calls)
    assert_equal([5, 7], Cumo::SFloat.maximum(Cumo::SFloat[1, 7], number).to_a)
    assert_equal(3, number.calls)
  end

  # sum and the like answer one of these where Numo answers a Ruby number, so
  # an Array of them has to mean what an Array of the numbers does.
  test "a 0-dimensional array in an Array counts as its element" do
    store_types.each do |dtype|
      [Cumo::Int32, Cumo::DFloat, Cumo::HFloat, dtype].uniq.each do |source|
        zero_dim = ->(v) { source.new.store(v) }
        a = zero_dim.call(3)
        b = zero_dim.call(4)
        label = "#{dtype} of #{source}"
        assert_equal(dtype[3, 4], dtype[a, b], label)
        assert_equal(dtype[3, 1], dtype[a, 1], label)
        assert_equal(dtype[[3, 4], [1, 2]], dtype[[a, b], [1, 2]], label)
        assert_equal(dtype[[3, 0], [1, 2]], dtype[a, [1, 2]], label)
        assert_equal(dtype[[3], [4]], dtype[[a], [b]], label)
        x = dtype.zeros(4)
        x[(0..2).step(2)] = [a, b]
        x[[3, 1]] = [b, a]
        assert_equal(dtype[3, 3, 4, 4], x, label)
      end
    end
  end

  test "a reduction in an Array is kept by the methods that take an Array" do
    x = Cumo::DFloat[3, 1, 9, 4]
    assert_equal([Cumo::DFloat[17, 9]], [Cumo::NArray[x.sum, x.max]])
    assert_equal([Cumo::DFloat[2, 1.5]], [Cumo::NArray[x.max_index, 1.5]])
    assert_equal([2], Cumo::NArray.array_shape([x.sum, 1]))
    assert_equal([3, 1, 9, 4, 17, 9], x.append([x.sum, x.max]).to_a)
    assert_equal([3, 1, 9, 4, 17], Cumo::NArray.concatenate([x, [x.sum]]).to_a)
    assert_equal([20, 2, 11, 7], (x + [x.sum, 1, 2, 3]).to_a)
    assert_equal([9, 3], x[[x.max_index, 0]].to_a)
    x[[x.max_index, 0]] = 0
    assert_equal([0, 1, 0, 4], x.to_a)
    m = Cumo::DFloat[[3, 1, 9, 4], [5, 6, 7, 8]]
    assert_equal([[9, 3], [7, 5]], m[true, [m[0, true].max_index, 0]].to_a)
    assert_equal([[9], [7]], m[true, [m[0, true].max_index]].to_a)
    assert_equal([5.0, "a"], Cumo::RObject[x.sum, "a"].to_a)
  end

  # An input repeats along an axis of length 1. A receiver that did so kept one
  # of the values written to it and lost the others without an error.
  sub_test_case "a receiver that cannot hold what is stored into it" do
    smaller = [[[1], [2]], [[1, 3], [2, 3]], [[2, 1], [2, 3]], [[2, 1], [3]], [[1, 1], [3]],
               [[3], [2, 3]], [[2, 3], [4, 2, 3]]]
    holds = [[[3], [1, 3]], [[1], [1, 1]], [[2, 3], [3]], [[2, 3], [2, 1]], [[2, 3], [1, 1, 1]],
             [[1, 0], [0]], [[2, 0], [1]], [[2, 3], [2, 3]]]

    [Cumo::DFloat, Cumo::HFloat, Cumo::Int32, Cumo::DComplex, Cumo::RObject, Cumo::Bit].each do |dtype|
      test "store #{dtype}" do
        smaller.each do |to, from|
          [dtype, Cumo::DFloat, Cumo::Bit].uniq.each do |other|
            next if dtype == Cumo::Bit && other == Cumo::DFloat

            x = dtype.zeros(*to)
            label = "#{other}#{from} into #{to}"
            assert_raise(Cumo::NArray::ShapeError, label) { x.store(other.ones(*from)) }
            assert_equal(dtype.zeros(*to), x, label)
          end
        end
        holds.each do |to, from|
          assert_equal(dtype.ones(*to), dtype.zeros(*to).store(dtype.ones(*from)), "#{from} into #{to}")
        end
        # nothing is lost where there is nothing to store
        [[[1], [0]], [[3], [0, 3]]].each do |to, from|
          assert_equal(dtype.ones(*to), dtype.ones(*to).store(dtype.ones(*from)), "#{from} into #{to}")
        end
      end
    end

    test "[]=" do
      [[[3], [0..0], [2]], [[3], [[0]], [2]], [[3], [0], [2]], [[2, 3], [0..0, true], [2, 3]],
       [[2, 3], [true, 0..0], [2, 3]], [[2, 3], [0, true], [2, 3]], [[2, 3], [0, 0], [2]],
       [[2, 3], [], [4, 2, 3]]].each do |shape, index, from|
        x = Cumo::DFloat.new(*shape).seq
        assert_raise(Cumo::NArray::ShapeError, index.to_s) { x[*index] = Cumo::DFloat.zeros(*from) }
        assert_equal(Cumo::DFloat.new(*shape).seq, x, index.to_s)
      end
      x = Cumo::DFloat.new(3).seq
      assert_raise(Cumo::NArray::ShapeError) { x[x.eq(1)] = Cumo::DFloat[7, 8] }
      x[0] = Cumo::DFloat[5]
      x[x.eq(1)] = Cumo::DFloat[7]
      assert_equal([5, 7, 2], x.to_a)

      bits = Cumo::Bit[0, 1, 0]
      assert_raise(Cumo::NArray::ShapeError) { bits[0..0] = Cumo::Bit[1, 1] }
      assert_equal([0, 1, 0], bits.to_a)
    end

    test "a 0-dimensional receiver" do
      x = Cumo::DFloat.cast(5)
      assert_raise(Cumo::NArray::ShapeError) { x.store(Cumo::DFloat[1, 2]) }
      assert_equal(5, x.to_f)
      assert_equal(3, x.store(Cumo::DFloat[3]).to_f)
    end

    test "the parts of a complex array" do
      smaller.each do |to, from|
        x = Cumo::SComplex.ones(*to)
        assert_raise(Cumo::NArray::ShapeError, "#{from} into #{to}") { x.imag = Cumo::SFloat.ones(*from) }
        assert_raise(Cumo::NArray::ShapeError, "#{from} into #{to}") { x.set_real(Cumo::SFloat.zeros(*from)) }
        assert_equal(Cumo::SComplex.ones(*to), x, "#{from} into #{to}")
      end
      x = Cumo::SComplex.ones(2, 2)
      x.imag = Cumo::SFloat[3, 4]
      assert_equal([[1 + 3i, 1 + 4i]] * 2, x.to_a)
    end
  end

  test "an empty row in an Array keeps its place" do
    types = [Cumo::DFloat, Cumo::HFloat, Cumo::Int32, Cumo::SComplex, Cumo::RObject, Cumo::Bit]
    types.each do |dtype|
      {
        [[], [1]] => [[0], [1]],
        [[1], []] => [[1], [0]],
        [[1, 1], [], [1]] => [[1, 1], [0, 0], [1, 0]],
        [[], 1, [1]] => [[0], [1], [1]],
        [[1...1], [1]] => [[0], [1]],
        [1...1, [1]] => [[0], [1]],
        [[], 0..1, [1, 1]] => [[0, 0], [0, 1], [1, 1]],
        [[1, [], 1], [[1]]] => [[[1], [0], [1]], [[1], [0], [0]]],
        [[], dtype[[1, 1], [1, 1]]] => [[[0, 0], [0, 0]], [[1, 1], [1, 1]]],
        [[[[[[], [1]]]]]] => [[[[[[0], [1]]]]]],
        [[], dtype[1, 1]] => [[0, 0], [1, 1]],
        [[], [[1, 1]]] => [[[0, 0]], [[1, 1]]],
        [[[], []], [[1]]] => [[[0], [0]], [[1], [0]]],
        [[[], [1]], [[1], []]] => [[[0], [1]], [[1], [0]]]
      }.each do |rows, want|
        got = dtype.cast(rows)
        assert_equal(want, got.to_a, "#{dtype}: #{rows}")
        assert_equal(got.shape, Cumo::NArray.array_shape(rows), "#{dtype}: #{rows}")
        assert_equal(got.shape, dtype.new_like(rows).shape, "#{dtype}: #{rows}")
      end
    end

    assert_equal([[0], [7]], Cumo::NArray[[], [7]].to_a)
    assert_equal([[1], [8]], (Cumo::Int32.ones(2, 1) + [[], [7]]).to_a)
    assert_equal([[0], [7], [8]], Cumo::NArray.vstack([[[], [7]], [[8]]]).to_a)
  end

  test "a Range among the rows of an Array is one row" do
    [Cumo::DFloat, Cumo::HFloat, Cumo::Int32, Cumo::SComplex, Cumo::RObject, Cumo::Bit].each do |dtype|
      {
        [0..1, [1, 1]] => [[0, 1], [1, 1]],
        [[1, 1], 0..1] => [[1, 1], [0, 1]],
        [0..1, 0..1, 0..1, [1, 1]] => [[0, 1], [0, 1], [0, 1], [1, 1]],
        [0..1, [1, 1, 1]] => [[0, 1, 0], [1, 1, 1]],
        [1.step(0, -1), [1, 1]] => [[1, 0], [1, 1]],
        [0..1, dtype[1, 1]] => [[0, 1], [1, 1]],
        [0..1, dtype[[1, 0], [1, 1]]] => [[[0, 1], [0, 0]], [[1, 0], [1, 1]]],
        [1, 0..1, [1, 1]] => [[1, 0], [0, 1], [1, 1]],
        [[0..1, [1, 1]], [[1, 0], [1, 1]]] => [[[0, 1], [1, 1]], [[1, 0], [1, 1]]],
        [0..1, [[1, 0], [1, 1]]] => [[[0, 1], [0, 0]], [[1, 0], [1, 1]]],
        [[0..1], [[1, 0]]] => [[[0, 1]], [[1, 0]]]
      }.each do |ary, expected|
        got = dtype.cast(ary)
        assert_equal(expected, got.to_a, "#{dtype}: #{ary}")
        assert_equal(got.shape, Cumo::NArray.array_shape(ary), "#{dtype}: #{ary}")
      end
    end
    assert_equal([[0, 1], [7, 8]], Cumo::NArray[0..1, [7, 8]].to_a)
    assert_equal([[1, 2], [8, 9]], (Cumo::Int32.ones(2, 2) + [0..1, [7, 8]]).to_a)
  end

  test "a Range longer than the other rows of an Array is not cut" do
    [Cumo::DFloat, Cumo::HFloat, Cumo::Int32, Cumo::SComplex, Cumo::RObject, Cumo::Bit].each do |dtype|
      assert_equal([[0, 1], [1, 0]], dtype.cast([0..1, [1]]).to_a, dtype.to_s)
    end
    {
      [0..3, [5, 6]] => [[0, 1, 2, 3], [5, 6, 0, 0]],
      [[], 3.step(0, -1), [5, 6]] => [[0, 0, 0, 0], [3, 2, 1, 0], [5, 6, 0, 0]],
      [Cumo::Int32[5, 6], 0..3] => [[5, 6, 0, 0], [0, 1, 2, 3]],
      [0..2, [[1, 2], [3, 4]]] => [[[0, 1, 2], [0, 0, 0]], [[1, 2, 0], [3, 4, 0]]],
      [Cumo::Int32[[1, 2], [3, 4]], 0..2] => [[[1, 2, 0], [3, 4, 0]], [[0, 1, 2], [0, 0, 0]]],
      [0..2, [0..4, [1]]] => [[[0, 1, 2, 0, 0], [0, 0, 0, 0, 0]], [[0, 1, 2, 3, 4], [1, 0, 0, 0, 0]]],
      [[[[[0..2, 0..1, [5]]]]]] => [[[[[[0, 1, 2], [0, 1, 0], [5, 0, 0]]]]]]
    }.each do |ary, expected|
      got = Cumo::Int32.cast(ary)
      assert_equal(expected, got.to_a, ary.inspect)
      assert_equal(got.shape, Cumo::NArray.array_shape(ary), ary.inspect)
    end
  end

  test "an Array that a Range among its rows empties keeps the rows it had" do
    rows = [[1, 2]]
    range = Class.new(Range) { define_method(:begin) { rows.clear && super() } }
    rows << range.new(0, 1)
    assert_equal([[0, 0], [0, 0]], Cumo::Int32.cast(rows).to_a)
  end

  test "a Range among the rows of an Array of indices is one row" do
    a = Cumo::Int32[10, 20, 30, 40]
    assert_equal([[10, 20], [30, 40]], a[[0..1, [2, 3]]].to_a)
    assert_equal([11, 21, 31, 41], a.add_at([0..1, [2, 3]], 1).to_a)
  end

  # Along the last axis a store passes over an empty Array
  test "an empty Array among the elements of a row takes no place" do
    [Cumo::DFloat, Cumo::RObject, Cumo::Bit].each do |dtype|
      {
        [1, [], 1] => [1, 1], [[], 1] => [1], [[[], []], 1] => [1], [[1, [], 1], [1]] => [[1, 1], [1, 0]],
        [] => [], [[]] => [], [[], []] => [], [[[], []], []] => []
      }.each do |ary, want|
        got = dtype.cast(ary)
        assert_equal(want, got.to_a, "#{dtype}: #{ary}")
        assert_equal(got.shape, Cumo::NArray.array_shape(ary), "#{dtype}: #{ary}")
      end
    end
  end

  test "what allocate answers is kept as an object in an Array" do
    empty = Cumo::RObject.allocate
    assert_same(empty, Cumo::RObject[empty, 1].to_a[0])
    assert_raise(TypeError) { Cumo::DFloat[Cumo::DFloat.allocate, 1] }
  end

  test "an Array that holds parts of the destination is read before any is written" do
    (store_types + [Cumo::Bit]).each do |dtype|
      swapped = dtype[[0, 1], [1, 1]]
      make = -> { dtype[[1, 1], [0, 1]] }
      x = make.call
      x.store([x[1, true], x[0, true]])
      assert_equal(swapped.to_a, x.to_a, "#{dtype} rows")
      x = make.call
      x[true, true] = [[x[1, 0], x[1, 1]], [x[0, 0], x[0, 1]]]
      assert_equal(swapped.to_a, x.to_a, "#{dtype} elements")
      x = dtype[0, 1, 1]
      x[0..1] = [x[1], x[0]]
      assert_equal(dtype[1, 0, 1].to_a, x.to_a, "#{dtype} two elements")
    end
    x = Cumo::Int32.new(3, 2, 2).seq
    want = [x[2, true, true].to_a, x[0, true, true].to_a, x[1, true, true].to_a]
    rows = [x[2, true, true], x[0, true, true], x[1, true, true]]
    x.store(rows)
    assert_equal(want, x.to_a)
    assert_equal([2, 2], rows[0].shape)
  end

  test "an RObject element that is an Array or a Range is stored whole" do
    x = Cumo::RObject[0, 1].map { |i| i == 0 ? [1, 2] : (0..3) }
    assert_equal([[1, 2], 0..3, 5], Cumo::RObject[x[0], x[1], 5].to_a)
    assert_equal([[[1, 2], 0], [7, 8]], Cumo::RObject[x[0], [7, 8]].to_a)
    y = Cumo::RObject.zeros(2)
    y[0..1] = [x[1], x[0]]
    assert_equal([0..3, [1, 2]], y.to_a)
    assert_raise(TypeError) { Cumo::DFloat[x[0], 5] }
  end

  [Cumo::SComplex, Cumo::DComplex].each do |dtype|
    test "an RObject array takes the elements of a #{dtype} one by one" do
      z = [1 + 2i, -3 + 0.5i, 4i]
      x = dtype.cast(z)
      assert_equal(z, Cumo::RObject.cast(x).to_a)
      assert_equal(z.reverse, Cumo::RObject.cast(x.reverse).to_a)
      assert_equal(z.rotate, Cumo::RObject.cast(x[[1, 2, 0]]).to_a)
      assert_equal(z, Cumo::RObject.cast(Class.new(dtype).new(3).store(x)).to_a)
      assert_equal([[1, 0, 0], z], Cumo::RObject[1, x].to_a)
      assert_equal("[(1.0+2.0i)]", Cumo::RObject.cast(dtype.cast(1 + 2i)).to_a.inspect)
      odd = [Complex(-0.0, Float::NAN), Complex(-Float::INFINITY, -0.0)]
      assert_equal(odd.inspect, Cumo::RObject.cast(dtype.cast(odd)).to_a.inspect)

      a = Cumo::RObject.zeros(2, 3)
      a[true, [2, 0, 1]] = x
      assert_equal([z.rotate] * 2, a.to_a)
      a[true, [2, 0, 1]] = x[[1, 2, 0]]
      assert_equal([z.rotate(2)] * 2, a.to_a)
      assert_raise(Cumo::NArray::ShapeError) { a.transpose.store(x) }
    end

    test "RObject arithmetic with a #{dtype} is that of Ruby" do
      x = dtype[1 + 2i, -3 + 0.5i, 4i]
      z = x.to_a
      r = [2, 3.5, Rational(1, 2)]
      a = Cumo::RObject.cast(r)
      %i[+ - * / **].each do |op|
        assert_equal(r.zip(z).map { |e, f| e.public_send(op, f) }, a.public_send(op, x).to_a, op)
        assert_equal(z.zip(r).map { |e, f| e.public_send(op, f) }, x.public_send(op, a).to_a, op)
      end
      assert_equal([1, 1, 1], Cumo::RObject.cast(z).eq(x).to_a)
      assert_equal([2, *z], Cumo::RObject[2].concatenate(x).to_a)
      assert_equal([r.zip(z).sum { |e, f| e * f }], a.dot(x).to_a)
    end
  end

  test "RObject#conj is the conj of each element" do
    a = Cumo::RObject[[1 + 2i, 3, 2.5], [Rational(1, 2), Complex(Rational(1, 2), -3), 2**80]]
    expected = [[1 - 2i, 3, 2.5], [Rational(1, 2), Complex(Rational(1, 2), 3), 2**80]]
    assert_equal(expected, a.conj.to_a)
    assert_equal(expected, a.conjugate.to_a)
    assert_equal(expected.transpose, a.transpose.conj.to_a)
    assert_equal(expected.map(&:rotate), a[true, [1, 2, 0]].conj.to_a)
    assert_equal(1 + 2i, a.to_a[0][0])
    a[1, [2, 1]].inplace.conj
    assert_equal([[1 + 2i, 3, 2.5], expected[1]], a.to_a)

    element = Object.new
    element.define_singleton_method(:conj) { [self] }
    assert_same(element, Cumo::RObject[element].conj.to_a[0][0])
  end

  test "RObject#conj raises NoMethodError for an element without conj" do
    assert_raise(NoMethodError) { Cumo::RObject[1i, nil].conj }
    assert_raise(NoMethodError) { Cumo::RObject["a"].conj }
  end

  test "RObject bit operators are those of Ruby" do
    x = [[6, -3, 2**80], [255, 0, 12]]
    y = [[3, 5, 2**80 - 1], [-16, 7, 10]]
    a = Cumo::RObject[*x]
    b = Cumo::RObject[*y]
    %i[& | ^].each do |op|
      expected = x.zip(y).map { |r, s| r.zip(s).map { |e, f| e.public_send(op, f) } }
      assert_equal(expected, a.public_send(op, b).to_a, op)
      assert_equal(expected.transpose, a.transpose.public_send(op, b.transpose).to_a, op)
      assert_equal(x.map { |r| r.map { |e| e.public_send(op, 5) } }, a.public_send(op, 5).to_a, op)
      assert_equal(x.map { |r| r.map { |e| 5.public_send(op, e) } }, 5.public_send(op, a).to_a, op)
      assert_equal([-1.public_send(op, 2**80), 2.public_send(op, 3)], Cumo::Int32[-1, 2].public_send(op, Cumo::RObject[2**80, 3]).to_a, op)
    end
    assert_equal(x.map { |r| r.map(&:~) }, (~a).to_a)
    ~a.inplace
    assert_equal(x.map { |r| r.map(&:~) }, a.to_a)
    assert_equal([false, true], (Cumo::RObject[true, nil] ^ Cumo::RObject[true, 1]).to_a)
  end

  test "RObject#reciprocal is one divided by each element" do
    a = Cumo::RObject[1, 2, -2, 2r, 0.5, 1 + 2i]
    expected = [1, 0, -1, 1/2r, 2.0, Complex(1/5r, -2/5r)]
    assert_equal(expected, a.reciprocal.to_a)
    assert_equal(expected.map(&:class), a.reciprocal.to_a.map(&:class))
    assert_equal(expected.reverse, a.reverse.reciprocal.to_a)
    assert_raise(ZeroDivisionError) { Cumo::RObject[1, 0].reciprocal }
  end

  test "RObject reductions treat a NaN as DFloat does" do
    nan = Float::NAN
    answer = lambda do |a, name, opts|
      result = a.public_send(name, **opts)
      (result.is_a?(Array) ? result : [result]).map { |x| x.to_a.flatten.map { |e| e.to_f.nan? ? :nan : e.to_f.round(9) } }
    end
    rows = [[3.0, nan, 1.0, 2.5], [nan, 4.0, 6.0, nan], [nan, nan, nan, nan], [7.0, 5.0, 9.0, 8.0]]
    d = Cumo::DFloat[*rows]
    o = Cumo::RObject[*rows]
    pairs = [[d, o], [d.transpose, o.transpose], [d[[3, 0, 1], [1, 0, 3]], o[[3, 0, 1], [1, 0, 3]]]]
    %i[sum prod mean var stddev rms min max ptp minmax max_index min_index argmax argmin cumsum cumprod].each do |name|
      pairs.product([{}, { nan: true }], [{}, { axis: 0 }, { axis: 1 }]) do |(x, y), nan_opt, axis_opt|
        opts = nan_opt.merge(axis_opt)
        assert_equal(answer.call(x, name, opts), answer.call(y, name, opts), "#{name} #{opts}")
      end
    end
  end

  test "RObject cumsum and cumprod with nan: true keep a NaN that the arithmetic makes" do
    a = Cumo::RObject[Float::NAN, Float::INFINITY, -Float::INFINITY, 1.0]
    assert_equal([0, Float::INFINITY], a.cumsum(nan: true).to_a.first(2))
    assert_equal([true, true], a.cumsum(nan: true).to_a.last(2).map(&:nan?))
    a = Cumo::RObject[Float::NAN, 0.0, Float::INFINITY, 1.0]
    assert_equal([1, 0.0], a.cumprod(nan: true).to_a.first(2))
    assert_equal([true, true], a.cumprod(nan: true).to_a.last(2).map(&:nan?))
  end

  test "RObject mulsum, maximum and minimum treat a NaN as DFloat does" do
    nan = Float::NAN
    a = Cumo::RObject[1.0, nan, 3.0, nan]
    b = Cumo::RObject[4.0, 5.0, nan, nan]
    assert_equal([4.0], a.mulsum(b, nan: true).to_a)
    assert_equal([4.0, 0, 0, 0], a.reshape(1, 4).mulsum(b.reshape(1, 4), axis: 0, nan: true).to_a)
    assert_equal("[4.0, 5.0, 3.0, NaN]", Cumo::RObject.maximum(a, b).to_a.inspect)
    assert_equal("[1.0, 5.0, 3.0, NaN]", Cumo::RObject.minimum(a, b).to_a.inspect)
    assert_equal("[4.0, NaN, NaN, NaN]", Cumo::RObject.maximum(a, b, nan: true).to_a.inspect)
    assert_equal("[1.0, NaN, NaN, NaN]", Cumo::RObject.minimum(a, b, nan: true).to_a.inspect)
    %i[maximum minimum].each do |name|
      assert_equal([1/2r, 1/2r], Cumo::RObject.public_send(name, [1/2r, nan], [nan, 1/2r]).to_a, name)
      assert_equal([true, true], Cumo::RObject.public_send(name, [1/2r, nan], [nan, 1/2r], nan: true).to_a.map { |e| e.is_a?(Float) && e.nan? }, name)
    end
  end

  test "RObject takes an element as a NaN by its nan?" do
    assert_equal([5/6r], Cumo::RObject[1/2r, Float::NAN, 1/3r].sum(nan: true).to_a)
    assert_equal(["a"], Cumo::RObject["b", "a"].min(nan: true).to_a)
    klass = Struct.new(:value) do
      def nan? = value.nil?
      def <(other) = value < other.value
      def >(other) = value > other.value
      def +(other) = self.class.new(value + other.value)
      def -(other) = self.class.new(value - other.value)
    end
    [[nil, 2, 5], [2, nil, 5], [2, 5, nil]].each do |values|
      a = Cumo::RObject[*values.map { |v| klass.new(v) }]
      assert_equal([[2], [5]], a.minmax.map { |x| x.to_a.map(&:value) }, values)
      assert_equal([2, 5, 3], [a.min, a.max, a.ptp].map { |x| x.to_a[0].value }, values)
      assert_equal([values.index(2), values.index(5)] * 2, [a.argmin, a.argmax, a.min_index, a.max_index].map { |x| x.to_a[0] }, values)
      assert_equal([nil, nil], [a.min(nan: true), a.max(nan: true)].map { |x| x.to_a[0].value }, values)
      assert_equal([values.index(nil)] * 2, [a.argmin(nan: true), a.argmax(nan: true)].map { |x| x.to_a[0] }, values)
    end
    a = Cumo::RObject[klass.new(nil), klass.new(2), klass.new(nil), klass.new(5)]
    assert_equal([0, 2, 2, 7], a.cumsum(nan: true).to_a.map { |e| e.is_a?(klass) ? e.value : e })
    raising = Class.new { def nan? = raise(IndexError) }
    assert_raise(IndexError) { Cumo::RObject[1, raising.new].sum(nan: true) }
  end

  test "a sequence of decimal steps gives the values of its to_a" do
    [0.1, 0.3, 0.05].product([0.0, 1.4, -2.5], (1..12).to_a) do |step, first, count|
      last = (first + step * count).round(3)
      [
        first.step(last, step), (first..last).step(step), last.step(first, -step),
        first.step(last + step / 2, step), last.step(first - step / 2, -step)
      ].each do |seq|
        assert_equal(seq.to_a, Cumo::DFloat[seq].to_a, seq.inspect)
      end
    end
    seq = (10**16...10**16 + 10).step(4)
    assert_equal(seq.to_a, Cumo::DFloat[seq].to_a)
  end

  test "a sequence of decimal steps does not go past its end in any class" do
    seq = 1.4.step(1.0, -0.2)
    assert_equal([1, 1, 1], Cumo::Int32[seq].to_a)
    assert_equal([1, 1, 1, 0], Cumo::Bit[0.3.step(0.0, -0.1)].to_a)
    assert_equal([[1.4, 1.2, 1.0], [1.0, 2.0, 0.0]], Cumo::NArray[[seq], [1, 2]].to_a)
    [Cumo::DFloat, Cumo::RObject].each do |klass|
      a = klass.new(4).fill(9)
      a[[3, 0, 2, 1]] = [0.0.step(0.3, 0.1)]
      assert_equal([0.1, 0.3, 0.2, 0.0], a.to_a, klass)
      a = klass.new(6).fill(9)
      a[(0..-1).step(2)] = [seq]
      assert_equal([1.4, 9, 1.2, 9, 1.0, 9], a.to_a, klass)
    end
  end

  test "a sequence with no element gives none" do
    [0...0, 1...1, 5..1, (0...0).step(2), (0.0...0.0).step(0.1), (0.1 + 0.2).step(0.3, 0.1), 1.0.prev_float.step(1.0, -1.0)].each do |seq|
      assert_equal([], seq.to_a, seq.inspect)
      [Cumo::Int32, Cumo::DFloat, Cumo::RObject, Cumo::Bit].each do |klass|
        assert_equal([0], klass[seq].shape, seq.inspect)
      end
      assert_equal([7, 8], Cumo::Int32[7, seq, 8].to_a, seq.inspect)
    end
    assert_equal([0], Cumo::Int32[0..0].to_a)
  end

  test "a Range from an Integer to a Float gives the values of its to_a" do
    [4.35 * 100, 3.0.next_float, 3.0, 2.5, -0.5].each do |last|
      [0..last, 0...last, -7..last, -7...last].each do |seq|
        assert_equal(seq.to_a, Cumo::Int32[seq].to_a, seq.inspect)
      end
    end
  end

  test "a sequence of Integers past 2**53 gives the values of its to_a" do
    b = 2**53 + 1
    t = 1_798_790_000_123_456_789
    signed = [
      b..b + 2, b...b + 3, b - 3..b, -b - 2..-b, b..(b + 3).to_f, b...(b + 3).to_f, -b - 2..(-b).to_f, -b - 2...(-b).to_f, b..b.to_r, b - 1...b - 1/2r, t..t + 99, t...t + 3, 2**63 - 3..2**63 - 1, -(2**63)..-(2**63) + 2,
      b.step(b + 4, 2), (b + 4).step(b, -2), (b...b + 4) % 2, (b...b + 5) % 2, 0.step(3 * b, b), t.step(t + 10**9, 5 * 10**8),
      (-(2**63)).step(2**63 - 1, 2**62), -1.step(2**63, 2**62), (2 - b).step(b - 2, 2**52 + 1), b.step(b + 1, 2**70), b..b - 1, b...b,
    ]
    unsigned = [2**63 - 1..2**63 + 1, 2**64 - 3..2**64 - 1, 2**64 - 3...2**64, -146.step(2**64 - 1, 2**61 + 1), (2**64 - 1).step(0, -(2**64 - 1)), (-(2**63)).step(2**64 - 1, 3 * 2**63 - 1), 1.step(2**64 - 1, 2**63 + 1)]
    { Cumo::Int64 => signed, Cumo::UInt64 => signed + unsigned, Cumo::DFloat => signed + unsigned, Cumo::SFloat => signed + unsigned }.each do |klass, seqs|
      seqs.each do |seq|
        want = seq.to_a
        want = klass[*want].to_a unless want.empty?
        assert_equal(want, klass[seq].to_a, "#{klass}[#{seq.inspect}]")
      end
    end
    assert_equal([100], Cumo::RObject[t..t + 99].shape)
    assert_equal([[t, t + 1], [5, 6]], Cumo::NArray[[t..t + 1], [5, 6]].to_a)
    a = Cumo::Int64.zeros(6)
    a[(0..-1).step(2)] = [t..t + 2]
    a[[5, 3, 1]] = [b.step(b + 4, 2)]
    assert_equal([t, b + 4, t + 1, b + 2, t + 2, b], a.to_a)
    a = Cumo::RObject.zeros(6)
    a[(0..-1).step(2)] = [t...t + 3]
    a[[5, 3, 1]] = [b.step(b + 4, 2)]
    assert_equal([t, b + 4, t + 1, b + 2, t + 2, b], a.to_a)
    assert_equal([1, 1, 1], Cumo::Bit[t...t + 3].to_a)
  end

  test "an RObject takes the elements of a Range or a sequence as its to_a gives them" do
    t = 1_798_790_000_123_456_789
    [
      1..3, 1...3, 3..1, -2..2, 1..3.5, 1...3.0, 1..7/2r, 1...3r,
      1.step(10, 3), 10.step(1, -3), (1...10) % 3, 1.step(5.5, 2), 0.step(1, 0.1), (1..3.5) % 1,
      1.step(2, 1/2r), 0r.step(1, 1/10r), (0...1) % (1/3r), (0..1) % (1/3r), 1.step(0, -1/4r), 1.step(3, 1r), 0r.step(2, 1), 1.step(7/2r), 1r.step(0r, 1/3r), (0r...0r) % (1/3r), 0.step(Rational(10**17 - 1, 10**17), 1), 0.step(1, 0.1.to_r),
      0.step(Rational(3, 10**400), Rational(1, 10**400)), (0...Rational(-3, 10**400)) % Rational(-1, 10**400), (2**60).step(2**60 + Rational(3, 10**17), Rational(1, 10**17)),
      t..t + 2, 2**62 - 2..2**62 + 1, -(2**62) - 1..-(2**62) + 1, 2**63 - 1..2**63 + 1, 2**64 - 1..2**64 + 1, -1.step(2**63, 2**62), (2**70).step(2**70 + 5, 2),
      -(2**63)..-(2**63) + 2, -(2**63) - 1..-(2**63) + 1, 2**64 - 2..2**64 - 1, (-(2**63)).step(2**64 - 1, 3 * 2**63 - 1), (2**64 - 1).step(-(2**63), -(3 * 2**63 - 1)),
    ].each do |seq|
      want = seq.to_a
      assert_equal([want, want.map(&:class)], [Cumo::RObject[seq].to_a, Cumo::RObject[seq].to_a.map(&:class)], seq.inspect)
      assert_equal(want.size, Cumo::DFloat[seq].size, seq.inspect)
    end
    a = Cumo::RObject[1r..3].to_a
    assert_equal([[1r, 2r, 3r], [Rational] * 3], [a, a.map(&:class)])
    assert_equal([0.5, 1.5, 2.5].inspect, Cumo::RObject[0.5..3].to_a.inspect)
    assert_equal([1, 2, 3, "a"].inspect, Cumo::NArray[1..3, "a"].to_a.inspect)
    a = Cumo::RObject.zeros(6)
    a[[4, 2, 0]] = [1r.step(2, 1/3r)]
    a[(1..-1).step(2)] = [0.step(1, 1/3r)]
    assert_equal([5/3r, 0, 4/3r, 1/3r, 1r, 2/3r].inspect, a.to_a.inspect)
  end

  test "a sequence of a Numeric that is not built in gives Floats" do
    number = Class.new(Numeric) do
      attr_accessor :to_f

      def to_r = raise("not to be called")
      def <=>(other) = to_f <=> other.to_f
    end
    one, three = [1.0, 3.0].map { |value| number.new.tap { |x| x.to_f = value } }
    [one..three, 1r.step(three, 1), 1.step(three), one.step(3, 1)].each do |seq|
      a = Cumo::RObject[seq].to_a
      assert_equal([[1.0, 2.0, 3.0], [Float] * 3], [a, a.map(&:class)], seq.inspect)
    end
    assert_equal([1, 2, 3].inspect, Cumo::RObject[1..three].to_a.inspect)
    assert_equal([1, 2], Cumo::Int32[one...three].to_a)
  end

  test "a sequence of Integers out of 64 bits has the length of its to_a" do
    [
      2**70..2**70 + 2, -(2**70)...-(2**70) + 2, 2**64 - 1..2**64 + 1, 0.step(-(2**70), -(2**69)), (2**70).step(2**70 + 5, 2),
      2**70..2**69, 2**70...2**70, 0.step(2**70, -5),
    ].each do |seq|
      assert_equal(seq.to_a.map(&:to_f), Cumo::DFloat[seq].to_a, seq.inspect)
    end
    [0..2**64, 0...2**64, 0..2**64 - 1, -(2**70)..0].each do |seq|
      assert_raise(RangeError, seq.inspect) { Cumo::Int8[seq] }
    end
    [10**400..10**400 + 2, (-(10**308)).step(10**308, 2 * 10**308)].each do |seq|
      assert_raise(ArgumentError) { Cumo::DFloat[seq] }
    end
  end

  test "an infinite step gives only the first value" do
    inf = Float::INFINITY
    [0.0.step(10.0, inf), (0.0...10.0).step(inf), 5.0.step(1.0, -inf), 1.0.step(5.0, -inf)].each do |seq|
      assert_equal(seq.to_a, Cumo::DFloat[seq].to_a, seq.inspect)
    end
  end

  test "an RObject array keeps a part of itself as the object it is given" do
    x = Cumo::RObject[1, 2, 3, 4]
    part = x[0..1]
    x.store([part, 5, 6, 7])
    assert_same(part, x.to_a[0])
  end

  test "indexing a 0-dimensional array" do
    # Indexing a 0-d (scalar) array reaches na_get_strides_nadata with ndim == 0.
    # Before the fix this wrote strides[-1] out of bounds; the result must stay correct.
    [Cumo::DFloat, Cumo::Int32].each do |dtype|
      a = dtype.cast(3)
      assert { a.ndim == 0 }
      assert { a[nil] == [3] }
      assert { a[nil].shape == [1] }
      assert { a[true] == [3] }
    end
  end

  test "a rest subscript on a 0-dimensional array reads its element" do
    [Cumo::DFloat, Cumo::Int32, Cumo::Bit].each do |dtype|
      a = dtype.cast(1)
      [a[false], a[false], a.slice(false), a[:rest], a[:~]].each do |v|
        assert { v.shape == [] }
        assert { v.to_a == [1] }
      end
    end

    v = Cumo::DFloat[1, 2, 3, 4][2]
    assert { v[false].to_a == [3] }
    assert { v[false][false].to_a == [3] }
    assert { (Cumo::DFloat.new(2, 3).seq[1, 2][false] + 1).to_a == [6] }
    assert { Cumo::Bit[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0][10][false].to_a == [1] }

    b = Cumo::DFloat[1, 2, 3]
    b[1][false] = 9
    assert { b.to_a == [1, 9, 3] }
    c = Cumo::DFloat.cast(5.0)
    c[false] = 7
    assert { c.to_a == [7] }
  end

  test "an index array on a 0-dimensional array selects its element for each entry" do
    assert_equal([7, 7], Cumo::DFloat.cast(7)[Cumo::Int32[0, 0]].to_a)
    assert_equal([[7, 7], [7, 7]], Cumo::DFloat.cast(7)[Cumo::Int32[[0, 0], [0, 0]]].to_a)
    a = Cumo::DFloat.new(5).seq
    assert_equal([2, 2, 2], a[2][[0, -1, 0]].to_a)
    assert_equal([1, 1], Cumo::Bit[0, 1, 0][1][Cumo::Int32[0, 0]].to_a)
    assert_equal([7, 7], Cumo::RObject.cast(7)[Cumo::Int32[0, 0]].to_a)
  end

  test "writing through an index array on a 0-dimensional view stays at its element" do
    z = Cumo::DFloat.zeros(5)
    v = z[2]
    v[Cumo::Int32[0, 0]] = 1
    assert_equal([0, 0, 1, 0, 0], z.to_a)
    b = Cumo::Bit.zeros(3)
    w = b[1]
    w[[0, 0]] = 1
    assert_equal([0, 1, 0], b.to_a)
  end

  test "an index array out of range on a 0-dimensional array raises IndexError" do
    assert_raise(IndexError) { Cumo::DFloat.cast(7)[Cumo::Int32[0, 1]] }
    assert_raise(IndexError) { Cumo::DFloat.new(5).seq[2][Cumo::Int32[-2]] }
  end

  test ":new on a 0-dimensional array still adds an axis of length one" do
    assert_equal([7], Cumo::DFloat.cast(7)[:new].to_a)
    v = Cumo::DFloat.new(5).seq[2][:new]
    assert_equal([1], v.shape)
    assert_equal([2], v.to_a)
  end

  def subscript_that_runs(value, &before)
    subscript = Object.new
    subscript.define_singleton_method(:to_int) do
      before&.call
      value
    end
    subscript
  end

  test "an index whose to_int reshapes the array raises RuntimeError" do
    x = Cumo::DFloat.new(3, 2).seq
    assert_raise(RuntimeError) { x[[2, subscript_that_runs(0) { x.reshape!(1, 6) }], true] }

    x = Cumo::DFloat.new(3, 2).seq
    assert_raise(RuntimeError) { x[[2, subscript_that_runs(0) { x.reshape!(1, 6) }], true] = 9 }
    assert_equal([[0, 1, 2, 3, 4, 5]], x.to_a)

    x = Cumo::DFloat.new(3, 2).seq
    assert_raise(RuntimeError) { x.at([2, subscript_that_runs(0) { x.reshape!(2, 3) }], [0, 1]) }
  end

  test "an index whose to_int leaves the shape as it was still reads" do
    x = Cumo::DFloat.new(3, 2).seq
    assert_equal([[4, 5], [0, 1]], x[[2, subscript_that_runs(0)], true].to_a)
    assert_equal([[4, 5], [0, 1]], x[[2, subscript_that_runs(0) { x.reshape!(3, 2) }], true].to_a)

    base = Cumo::DFloat.new(3, 2).seq
    v = base[0..2, true]
    assert_equal([[4, 5], [0, 1]], v[[2, subscript_that_runs(0) { base.reshape!(1, 6) }], true].to_a)
  end

  test "indexing an array that was only allocated does not crash" do
    x = Cumo::DFloat.allocate
    assert_equal([1], x[:new].shape)
    assert_equal([0], x[true].shape)
    assert_raise(IndexError) { x[[0]] }
  end

  test "inspect shows the value of a scalar cast to an array" do
    assert_equal("Cumo::DFloat#shape=[]\n5", Cumo::DFloat.cast(5.0).inspect)
    assert_equal("Cumo::DFloat(view)#shape=[1]\n[5]", Cumo::DFloat.cast(5.0)[true].inspect)
    assert_equal("Cumo::Int32(view)#shape=[1]\n[7]", Cumo::Int32.cast(7)[nil].inspect)
    assert_equal("Cumo::SComplex#shape=[]\n1+2i", Cumo::SComplex.cast(1 + 2i).inspect)
    assert_equal("Cumo::DFloat#shape=[2](empty)", Cumo::DFloat.new(2).inspect)
    assert_equal("Cumo::DFloat(view)#shape=[1](empty)", Cumo::DFloat.new(2)[0..0].inspect)
    assert_equal("Cumo::DFloat#shape=[]\n5", Cumo::DFloat.cast(5.0).freeze.inspect)
    assert_equal("Cumo::DFloat(view)#shape=[1]\n[5]", Cumo::DFloat.cast(5.0).freeze[true].inspect)

    x = Cumo::DFloat.cast(5.0)
    x.inspect
    x.fill(2)
    assert { (x + Cumo::DFloat[1]).to_a == [3] }
    y = Cumo::DFloat.cast(5.0)
    y[true].inspect
    assert { (y - Cumo::DFloat[1, 2]).to_a == [4, 3] }
  end

  test "a frozen scalar cast to an array can be read" do
    x = Cumo::DFloat.cast(5.0).freeze
    assert { x.to_a == [5] }
    assert { (x + 1).to_a == [6] }
    assert { x.sum.to_a == [5] }
    assert { (x + Cumo::DFloat[1]).to_a == [6] }
    assert_raise(RuntimeError) { x.fill(1) }

    d = x.dup
    d.fill(9)
    assert { (d + Cumo::DFloat[1]).to_a == [10] }
    assert { (x + Cumo::DFloat[1]).to_a == [6] }

    s = Ractor.make_shareable(Cumo::DFloat.cast(5.0))
    assert { (s * Cumo::DFloat[1, 2]).to_a == [5, 10] }
  end

  sub_test_case "write barrier protection of data arrays" do
    setup do
      omit "Ruby 3.2 and older never protect these arrays" if Gem::Version.new(RUBY_VERSION) < Gem::Version.new("3.3")
    end

    def wb_protected?(a)
      ObjectSpace.dump(a).include?('"wb_protected":true')
    end

    test "only a buffer of 1 MiB or more leaves it" do
      assert { !wb_protected?(Cumo::SFloat.new(1 << 18).seq) }
      assert { wb_protected?(Cumo::SFloat.new((1 << 18) - 1).seq) }
      assert { !wb_protected?(Cumo::Bit.zeros(1 << 23)) }
      assert { wb_protected?(Cumo::Bit.zeros((1 << 23) - 32)) }
    end

    test "a shareable array keeps it when its buffer comes later" do
      a = Ractor.make_shareable(Cumo::DFloat.new(1 << 17))
      a.allocate
      assert { Ractor.shareable?(a) }
      assert { wb_protected?(a) }
    end
  end

  test "adding a new axis to a narray-view" do
    # cumo_na_index_aref_naview read na1->stridx[q[i].orig_dim] before checking
    # orig_dim against na1->base.ndim. A trailing :new keeps orig_dim == ndim,
    # so the read went one element past the end of the view's stridx array.
    a = Cumo::DFloat.new(4).seq
    v = a[1..2]
    assert { v.shape == [2] }

    assert { v[true, :new].shape == [2, 1] }
    assert { v[true, :new] == [[1], [2]] }
    assert { v[:new, true].shape == [1, 2] }
    assert { v[:new, true] == [[1, 2]] }

    b = Cumo::DFloat.new(3, 4).seq
    u = b[true, 1..2]
    assert { u.shape == [3, 2] }

    assert { u[true, true, :new].shape == [3, 2, 1] }
    assert { u[true, true, :new] == [[[1], [2]], [[5], [6]], [[9], [10]]] }
    assert { u[true, :new, true].shape == [3, 1, 2] }
    assert { u[true, :new, true] == [[[1, 2]], [[5, 6]], [[9, 10]]] }
  end

  test "adding a new axis in front of an index-backed dimension" do
    b = Cumo::Int32.new(4, 3).seq
    v = b[[3, 2, 1, 0], true]
    assert { v.to_a == [[9, 10, 11], [6, 7, 8], [3, 4, 5], [0, 1, 2]] }

    assert { v[:new, true, true].shape == [1, 4, 3] }
    assert { v[:new, true, true] == [v.to_a] }
    assert { v[:new, false] == [v.to_a] }
    assert { v[:new, :new, true, true] == [[v.to_a]] }
    assert { v[:new, 0, true] == [[9, 10, 11]] }
    assert { v[:new, true, 1] == [[10, 7, 4, 1]] }
    assert { v[:new, 1..2, true] == [[[6, 7, 8], [3, 4, 5]]] }

    w = b[true, [2, 0]]
    assert { w[true, :new, true] == w.to_a.map { |row| [row] } }

    x = b[[2, 0], [1, 2]]
    assert { x[:new, true, true] == [x.to_a] }

    c = Cumo::Int32.new(8, 3).seq
    u = c[7.step(0, -1).to_a, true]
    assert { u[:new, true, true] == [u.to_a] }

    a = Cumo::Int32.new(4, 8).seq
    assert { a.dot(u) == a.dot(u.dup) }

    y = Cumo::Int32.new(8, 3).seq
    y[[3, 2, 1, 0], true][:new, true, true] = Cumo::Int32.new(1, 4, 3).seq(100)
    assert { y[0..3, true] == [[109, 110, 111], [106, 107, 108], [103, 104, 105], [100, 101, 102]] }
    assert { y[4..7, true] == [[12, 13, 14], [15, 16, 17], [18, 19, 20], [21, 22, 23]] }

    assert { b[:new, 0, true].contiguous? }
    assert { b[:new, :new, true, true].contiguous? }
    assert { b[true, :new, :new, true].contiguous? }
  end

  test "at() rejects :new" do
    # :new leaves q[i].orig_dim == ndim, which made cumo_na_index_at_naview read
    # one element past the end of the view's stridx array. That union member was
    # then used as a device index pointer, so a[..].at([0],[0],:new) died with
    # "an illegal memory access was encountered". at() must reject :new instead.
    a = Cumo::DFloat.new(3, 3).seq
    v = a[true, 0..1]

    # sanity: at() itself still works on both data and view arrays
    assert { a.at([0, 1], [0, 1]) == [0, 4] }
    assert { v.at([0, 1], [0, 1]) == [0, 4] }

    [a, v].each do |x|
      assert_raise(IndexError) { x.at([0], [0], :new) }
      assert_raise(IndexError) { x.at([0], :new, [0]) }
      assert_raise(IndexError) { x.at(:new, [0], [0]) }
    end
  end

  test "map yields once per element" do
    # m_num_to_data used to evaluate its argument twice, so m_map's
    # rb_yield() ran twice for every element.
    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      a = dtype[1, 2, 3]
      count = 0
      result = a.map { |x| count += 1; x * 2 }
      assert { count == 3 }
      assert { result == [2, 4, 6] }
    end

    # nil from the block still becomes NaN
    assert { Cumo::DFloat[1, 2].map { nil }.to_a.all? { |x| x.nan? } }
  end

  sub_test_case "map and map_with_index" do
    def views(dtype)
      {
        "whole" => ->(a) { a },
        "slice" => ->(a) { a[1..2, 1..3] },
        "transposed" => ->(a) { a.transpose },
        "reversed" => ->(a) { a[(3..0).step(-1), (4..0).step(-2)] },
        "index" => ->(a) { a[[3, 0], [4, 1, 2]] },
        "column" => ->(a) { a[true, 2] },
        "0-dim" => ->(a) { a[1, 2] },
        "empty" => ->(a) { a[0...0, true] }
      }.map { |label, pick| ["#{dtype} #{label}", dtype.new(4, 5).seq(1), pick] }
    end

    [
      Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64,
      Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64,
      Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat,
      Cumo::SComplex, Cumo::DComplex, Cumo::RObject
    ].each do |dtype|
      test "#{dtype} answers a new array, or writes in place" do
        views(dtype).each do |label, a, pick|
          %i[map map_with_index].each do |meth|
            a.seq(1)
            before = a.to_a
            view = pick[a]
            want = (view * 2).to_a
            yielded = 0
            got = view.public_send(meth) { |x, *_i| (yielded += 1) && (x * 2) }
            assert_equal([dtype, view.shape, want], [got.class, got.shape, got.to_a], "#{label} #{meth}")
            assert_equal(view.size, yielded, "#{label} #{meth} yields once per element")
            assert_equal(before, a.to_a, "#{label} #{meth} leaves its source")
            expected = a.dup
            pick[expected].store(want) unless view.empty?
            view.inplace.public_send(meth) { |x, *_i| x * 2 }
            assert_equal(expected.to_a, a.to_a, "#{label} #{meth} in place")
          end
        end
      end
    end

    test "the result is ready for the kernel after it" do
      a = Cumo::DFloat.new(300, 300).seq
      3.times do |i|
        assert_equal((2 * a.sum) + (90_000 * i), (a.map { |x| x + i } + a).sum)
        assert_equal((2 * a.sum) + (90_000 * i), (a.map_with_index { |x, *_| x + i } + a).sum)
      end
    end

    test "a block that runs a kernel writes the elements around it" do
      a = Cumo::DFloat.new(4, 5).seq
      want = (a * 2).to_a
      %i[map map_with_index].each do |meth|
        assert_equal(want, a.public_send(meth) { |x, *_| (a[0, 0] + x).to_a[0] + x }.to_a, meth.to_s)
      end
    end

    test "map_with_index yields the subscripts of each element" do
      views(Cumo::Int32).each do |label, a, pick|
        view = pick[a.seq(1)]
        next if view.shape.empty?

        got = []
        view.map_with_index { |x, *i| (got << i) && x }
        first, *rest = view.shape.map { |n| Array(0...n) }
        assert_equal(first.product(*rest), got, label)
      end
    end

    test "an element visited twice in place is written twice, whatever the block runs" do
      %i[map map_with_index].product([[0, 0, 1, 1], [0, 1, 0, 1]], [false, true]).each do |meth, at, kernel|
        a = Cumo::Int32[1, 2, 3]
        a[at].inplace.public_send(meth) do |x, *_|
          a + 1 if kernel
          x + 10
        end
        assert_equal([21, 22, 3], a.to_a, "#{meth} #{at} #{kernel}")
      end
    end

    test "a block sees the elements already written in place" do
      %i[map map_with_index].each do |meth|
        a = Cumo::Int32.new(4).fill(1)
        sums = []
        a.inplace.public_send(meth) do |x, *_|
          sums << Integer(a.sum)
          x + 1
        end
        assert_equal([4, 5, 6, 7], sums, meth.to_s)
      end
    end

    test "leaving early keeps what was written in place" do
      %i[map map_with_index].each do |meth|
        a = Cumo::Int32.new(5).seq
        assert_equal(:left, a.public_send(meth) { |x, *_| x == 3 ? (break :left) : x + 10 })
        assert_equal([0, 1, 2, 3, 4], a.to_a)
        assert_raise(IndexError) { a.inplace.public_send(meth) { |x, *_| x == 3 ? raise(IndexError) : x + 10 } }
        assert_equal([10, 11, 12, 3, 4], a.to_a, meth.to_s)
      end
    end
  end

  test "Cumo::RObject#rand stays within range" do
    # m_rand multiplied by the raw VALUE instead of NUM2DBL(max),
    # so the generated values fell outside the requested interval.
    Cumo::NArray.srand(0)
    a = Cumo::RObject.new(1000).rand.to_a
    assert { a.min >= 0 && a.max < 1 }

    Cumo::NArray.srand(0)
    b = Cumo::RObject.new(1000).rand(10).to_a
    assert { b.min >= 0 && b.max < 10 }

    Cumo::NArray.srand(0)
    c = Cumo::RObject.new(1000).rand(-2, 3).to_a
    assert { c.min >= -2 && c.max < 3 }
  end

  sub_test_case "#rand / #rand_norm" do
    real_types = [Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex, Cumo::RObject]
    signed_types = [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64]
    unsigned_types = [Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64]
    rand_types = real_types.map { |t| [t, []] } +
                 (signed_types + unsigned_types).map { |t| [t, [2, 60]] }

    rand_types.each do |dtype, args|
      test "#{dtype}#rand repeats under the same seed" do
        Cumo::NArray.srand(7)
        a = dtype.new(64).rand(*args).to_a
        Cumo::NArray.srand(7)
        assert_equal(a, dtype.new(64).rand(*args).to_a)
      end

      test "#{dtype}#rand continues the same sequence under the same seed" do
        Cumo::NArray.srand(7)
        dtype.new(64).rand(*args)
        a = dtype.new(64).rand(*args).to_a
        Cumo::NArray.srand(7)
        dtype.new(64).rand(*args)
        assert_equal(a, dtype.new(64).rand(*args).to_a)
      end

      test "#{dtype}#rand moves on between calls" do
        Cumo::NArray.srand(7)
        a = dtype.new(64).rand(*args).to_a
        b = dtype.new(64).rand(*args).to_a
        assert_not_equal(a, b)
      end

      # Every element draws from its own subsequence, so where the call
      # boundaries fall must not change what any of them gets.
      test "#{dtype}#rand does not depend on how the calls are split" do
        Cumo::NArray.srand(7)
        whole = dtype.new(128).rand(*args).to_a
        Cumo::NArray.srand(7)
        halves = dtype.new(64).rand(*args).to_a + dtype.new(64).rand(*args).to_a
        assert_equal(whole, halves)
      end

      test "#{dtype}#rand stays within range" do
        Cumo::NArray.srand(7)
        low, high = args.empty? ? [0.0, 1.0] : args
        drawn = dtype.new(256).rand(*args).to_a
        values = drawn.flat_map { |x| x.is_a?(Complex) ? [x.real, x.imag] : [x] }
        assert { values.all? { |x| x >= low && x < high } }
      end
    end

    # A draw is a uniform number times the span, plus low. Both the product and
    # the sum round to the nearest value the type holds, which is the upper
    # bound itself once low is far enough from zero. The bfloat16 range is
    # wider because its steps around 1000 are, and a narrower one would hold
    # one value and never round up to the bound.
    far_ranges = [
      [Cumo::HFloat, 1000.0, 1001.0],
      [Cumo::BFloat, 1000.0, 1008.0],
      [Cumo::SFloat, 1_000_000.0, 1_000_001.0],
      [Cumo::DFloat, 1e15, 1e15 + 1],
      [Cumo::RObject, 1e15, 1e15 + 1],
      [Cumo::SComplex, Complex(1e6, 1e6), Complex(1e6 + 1, 1e6 + 1)],
      [Cumo::DComplex, Complex(1e15, 1e15), Complex(1e15 + 1, 1e15 + 1)],
    ]

    def assert_within(low, high, drawn)
      values = drawn.flat_map { |x| x.is_a?(Complex) ? [x.real, x.imag] : [x] }
      lo = low.is_a?(Complex) ? low.real : low
      hi = high.is_a?(Complex) ? high.real : high
      # A NaN answers false to both, so the count has to be of what is inside.
      assert_equal(values.size, values.count { |x| x >= lo && x < hi })
    end

    far_ranges.each do |dtype, low, high|
      test "#{dtype}#rand leaves out a bound far from zero" do
        Cumo::NArray.srand(7)
        assert_within(low, high, dtype.new(2000).rand(low, high).to_a)
      end

      test "#{dtype}#rand answers low for a range with nothing in it" do
        Cumo::NArray.srand(7)
        assert_equal([low] * 4, dtype.new(4).rand(low, low).to_a)
      end
    end

    # The span of each of these is wider than the type holds, so a draw cannot
    # be taken from it. The bounds are weighted instead, which both keeps the
    # draw inside them and leaves it spread. The bounds are the largest value
    # of the type, since a bound it has to round would move on the way in.
    [Cumo::BFloat, Cumo::SFloat, Cumo::DFloat].map { |t| [t, -t::MAX, t::MAX] }.each do |dtype, low, high|
      test "#{dtype}#rand spreads over a range wider than its span" do
        Cumo::NArray.srand(7)
        drawn = dtype.new(2000).rand(low, high).to_a
        assert_within(low, high, drawn)
        assert_operator(drawn.uniq.size, :>, 100)
      end
    end

    # The sum goes through a Float, which cannot tell these two bounds apart,
    # so every draw reaches the upper one and the only value left is low.
    test "RObject#rand answers low for bounds no Float lies between" do
      Cumo::NArray.srand(7)
      low = 2**54 - 1
      assert_equal([low] * 4, Cumo::RObject.new(4).rand(low, 2**54).to_a)
    end

    [[0, Float::INFINITY], [-1e308, 1e308], [0, 10**400]].each do |low, high|
      test "RObject#rand answers numbers below a bound no Float can reach, #{low} to #{high.class}" do
        Cumo::NArray.srand(7)
        drawn = Cumo::RObject.new(4).rand(low, high).to_a
        assert_equal(drawn.size, drawn.count { |x| x >= low && x < high })
      end
    end

    # The bounds of these do not answer <, so the draw is left as it was.
    test "RObject#rand takes bounds that do not compare" do
      Cumo::NArray.srand(7)
      drawn = Cumo::RObject.new(8).rand(Complex(1, 2), Complex(2, 2)).to_a
      assert_equal(drawn.size, drawn.count { |x| x.imag == 2 && x.real >= 1 && x.real < 2 })
    end

    test "rand over a view" do
      a = Cumo::DFloat.new(8, 8).seq
      a[1..6, 1..6].rand
      assert { a[1..6, 1..6].to_a.flatten.all? { |x| x >= 0.0 && x < 1.0 } }

      b = Cumo::DFloat.new(8, 8).seq.transpose
      b.rand
      assert { b.to_a.flatten.all? { |x| x >= 0.0 && x < 1.0 } }

      c = Cumo::DFloat.new(8, 8).seq
      c[[7, 0, 3], true].rand
      assert { c[[7, 0, 3], true].to_a.flatten.all? { |x| x >= 0.0 && x < 1.0 } }
      assert_equal(Cumo::DFloat.new(8, 8).seq[[1, 2, 4, 5, 6], true].to_a, c[[1, 2, 4, 5, 6], true].to_a)
    end

    # Every element draws from the subsequence at its index in the shape, so
    # the view a shape is filled through does not change what it gets.
    [[Cumo::DFloat, :rand], [Cumo::Int32, :rand], [Cumo::SFloat, :rand_norm]].each do |dtype, meth|
      test "#{dtype}##{meth} draws the same values whatever the layout" do
        args = dtype == Cumo::Int32 ? [0, 100] : []
        Cumo::NArray.srand(11)
        flat = dtype.new(24).send(meth, *args).to_a
        Cumo::NArray.srand(11)
        assert_equal(flat, dtype.new(24, 1).send(meth, *args).to_a.flatten)
        Cumo::NArray.srand(11)
        assert_equal(flat, dtype.new(4, 6).send(meth, *args).to_a.flatten)
        Cumo::NArray.srand(11)
        assert_equal(flat, dtype.zeros(6, 4).transpose.send(meth, *args).to_a.flatten)
        Cumo::NArray.srand(11)
        assert_equal(flat, dtype.zeros(4, 12)[true, (0...12).step(2)].send(meth, *args).to_a.flatten)
        Cumo::NArray.srand(11)
        assert_equal(flat, dtype.zeros(8, 6)[[1, 7, 3, 4], true].send(meth, *args).to_a.flatten)
        Cumo::NArray.srand(11)
        assert_equal(flat, dtype.zeros(2, 3, 4).send(meth, *args).to_a.flatten)
      end
    end

    # A column vector used to fill one row per launch, which took seconds
    # for a million rows; one launch fills it in the time the flat shape takes.
    test "rand fills a column vector in one pass" do
      n = 1 << 20
      time = ->(a, meth) do
        a.send(meth)
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        5.times.map do
          t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          a.send(meth)
          Cumo::CUDA::Runtime.cudaDeviceSynchronize
          Process.clock_gettime(Process::CLOCK_MONOTONIC) - t
        end.min
      end
      %i[rand rand_norm].each do |meth|
        flat = time.call(Cumo::SFloat.new(n), meth)
        column = time.call(Cumo::SFloat.new(n, 1), meth)
        assert_operator column, :<, flat * 20 + 0.001, meth.to_s
      end
    end

    test "rand is uniform" do
      a = Cumo::DFloat.new(1 << 20).rand
      assert { (a.mean.extract_cpu - 0.5).abs < 0.005 }
      counts = Array.new(10, 0)
      Cumo::Int32.new(1 << 20).rand(0, 10).to_a.each { |x| counts[x] += 1 }
      assert { counts.all? { |c| (c - (1 << 20) / 10).abs < (1 << 20) / 100 } }
    end

    [Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex].each do |dtype|
      test "#{dtype}#rand_norm repeats under the same seed" do
        Cumo::NArray.srand(3)
        a = dtype.new(64).rand_norm.to_a
        Cumo::NArray.srand(3)
        assert_equal(a, dtype.new(64).rand_norm.to_a)
      end

      test "#{dtype}#rand_norm does not depend on how the calls are split" do
        Cumo::NArray.srand(3)
        whole = dtype.new(128).rand_norm.to_a
        Cumo::NArray.srand(3)
        halves = dtype.new(64).rand_norm.to_a + dtype.new(64).rand_norm.to_a
        assert_equal(whole, halves)
      end
    end

    test "rand_norm follows mu and sigma" do
      a = Cumo::DFloat.new(1 << 20).rand_norm
      assert { a.mean.extract_cpu.abs < 0.01 }
      assert { (a.stddev.extract_cpu - 1.0).abs < 0.01 }

      b = Cumo::DFloat.new(1 << 20).rand_norm(10, 0.1)
      assert { (b.mean.extract_cpu - 10).abs < 0.01 }
      assert { (b.stddev.extract_cpu - 0.1).abs < 0.005 }

      c = Cumo::DComplex.new(1 << 19).rand_norm(Complex(1, 2), 0.5)
      assert { (c.real.mean.extract_cpu - 1).abs < 0.01 }
      assert { (c.imag.mean.extract_cpu - 2).abs < 0.01 }
      assert { (c.real.stddev.extract_cpu - 0.5).abs < 0.01 }
    end

    test "rand_norm over a view" do
      a = Cumo::DFloat.new(8, 8).seq
      a[1..6, 1..6].rand_norm
      assert { a[1..6, 1..6].to_a.flatten.size == 36 }

      b = Cumo::DFloat.new(8, 8).seq.transpose
      b.rand_norm
      assert { b.to_a.flatten.size == 64 }
    end
  end

  test "store fills every slot after a Range" do
    assert_equal([9.0, 0.0, 1.0, 5.0], Cumo::DFloat.cast([9, 0...2, 5]).to_a)
    assert_equal([0, 1, 2, 5], Cumo::Int64.cast([(0...3), 5]).to_a)
    assert_equal([9, 0.0, 1.0, 5], Cumo::RObject.cast([9, 0...2, 5]).to_a)
  end

  test "store re-reads a source array the elements rewrite" do
    grow = Class.new do
      def initialize(a) = @a = a
      # the append reallocates the element storage the loop was reading
      def to_f
        @a.concat(Array.new(4096, 7.7))
        1.0
      end
      def to_int = 1
    end

    [Cumo::DFloat, Cumo::Int32, Cumo::RObject].each do |dtype|
      src = Array.new(8) { |i| i + 100 }
      src[0] = grow.new(src)
      assert_nothing_raised { dtype.cast(src) }

      src = Array.new(8) { |i| i + 100 }
      src[0] = grow.new(src)
      assert_nothing_raised { dtype.new(8).store(src) }
    end
  end

  # Shrinking the source keeps the buffer, so this reads past the end rather
  # than through a freed pointer: wrong values, no crash.
  test "store stops where a shrunk source array ends" do
    shrink = Class.new do
      def initialize(a) = @a = a
      def to_int
        4.times { @a.shift }
        1
      end
      def to_f = to_int.to_f
    end

    {
      Cumo::Int64 => [1, 105, 106, 107, 0, 0, 0, 0],
      Cumo::DFloat => [1.0, 105.0, 106.0, 107.0, 0.0, 0.0, 0.0, 0.0],
    }.each do |dtype, expected|
      src = Array.new(8) { |i| i + 100 }
      src[0] = shrink.new(src)
      assert_equal(expected, dtype.cast(src).to_a)

      src = Array.new(8) { |i| i + 100 }
      src[0] = shrink.new(src)
      assert_equal(expected, dtype.new(8).store(src).to_a)
    end
  end

  test "zero-sized multi-dimensional arrays" do
    # The free functions used to skip releasing base.shape when size == 0,
    # leaking the shape array allocated for ndim >= 2.
    [Cumo::DFloat, Cumo::Int32, Cumo::Bit, Cumo::RObject].each do |dtype|
      a = dtype.new(0, 3)
      assert { a.size == 0 }
      assert { a.ndim == 2 }
      assert { a.shape == [0, 3] }
      assert { a.to_a.flatten == [] }
    end

    # exercise the free path explicitly
    assert_nothing_raised do
      1000.times { Cumo::DFloat.new(0, 3) }
      GC.start
    end
  end

  test "repeated reshape! keeps contents" do
    # na_alloc_shape did not free the previous shape before allocating a new
    # one, leaking it on every reshape of an array that already had a shape.
    a = Cumo::DFloat.new(2, 3, 4).seq
    src = a.to_a.flatten

    100.times do
      a.reshape!(4, 3, 2)
      a.reshape!(24)
      a.reshape!(2, 3, 4)
    end

    assert { a.shape == [2, 3, 4] }
    assert { a.to_a.flatten == src }
  end

  test "sort and sort_index over many values" do
    # The partition loop used `for (;;)` with the pointer updates at the end
    # of the body, which some compilers could optimize incorrectly.
    rng = Random.new(42)

    arr = Array.new(100) { rng.rand(-1.0...1.0) }
    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      a = dtype.cast(arr)
      assert { a.sort.to_a == a.to_a.sort }
      assert { a[a.sort_index].to_a == a.to_a.sort }
    end

    arr = Array.new(100) { rng.rand(-100...100) }
    [Cumo::Int64, Cumo::Int32, Cumo::Int16, Cumo::Int8].each do |dtype|
      a = dtype.cast(arr)
      assert { a.sort.to_a == a.to_a.sort }
      assert { a[a.sort_index].to_a == a.to_a.sort }
    end

    arr = Array.new(100) { rng.rand(0...100) }
    [Cumo::UInt64, Cumo::UInt32, Cumo::UInt16, Cumo::UInt8].each do |dtype|
      a = dtype.cast(arr)
      assert { a.sort.to_a == a.to_a.sort }
      assert { a[a.sort_index].to_a == a.to_a.sort }
    end
  end

  test "flatten on empty arrays" do
    # na_flatten_dim returned the array unchanged whenever size == 0, so a
    # multi-dimensional empty array kept its dimensions instead of becoming 1-D.
    [[0, 3], [2, 0], [0, 0], [0, 2, 3], [2, 0, 3]].each do |shape|
      f = Cumo::DFloat.new(*shape).flatten
      assert { f.ndim == 1 }
      assert { f.shape == [0] }
    end

    # non-empty arrays and views keep working
    a = Cumo::DFloat.new(2, 3).seq
    assert { a.flatten.to_a == [0, 1, 2, 3, 4, 5] }
    assert { a.transpose.flatten.to_a == [0, 3, 1, 4, 2, 5] }
    assert { Cumo::DFloat.cast(5).flatten.shape == [] }
  end

  test "store with a sub-narray longer than the destination" do
    # The zero-fill passed n-i as an unsigned kernel length. When a nested
    # NArray was longer than the destination, i exceeded n and n-i wrapped
    # around, so the kernel wrote far out of bounds (CUDA error 700).
    # Values below match Numo::NArray.
    [Cumo::DFloat, Cumo::Int32].each do |dtype|
      a = dtype.zeros(2, 3)
      a.store([dtype.new(5).seq, dtype.new(5).seq])
      assert { a.to_a == [[0, 1, 2], [0, 1, 2]] }
    end

    # an oversized nested plain Array truncates the same way
    d = Cumo::DFloat.zeros(2, 3)
    d.store([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    assert { d.to_a == [[1, 2, 3], [6, 7, 8]] }
  end

  test "store with a sub-narray shorter than the destination" do
    # The inner copy used the destination length as its element count, so it
    # read past the end of a shorter sub-narray. The stale values only became
    # visible once the memory behind the source had been reused, which needed
    # a previous full-length store plus a GC.
    a = Cumo::DFloat.zeros(2, 3)
    a.store([Cumo::DFloat.new(3).seq, Cumo::DFloat.new(3).seq])
    GC.start

    b = Cumo::DFloat.zeros(2, 3)
    b.store([Cumo::DFloat.new(2).seq, Cumo::DFloat.new(2).seq])
    assert { b.to_a == [[0, 1, 0], [0, 1, 0]] }

    # sanity: the full-length store is still correct
    assert { a.to_a == [[0, 1, 2], [0, 1, 2]] }
  end

  test "store survives a GC between a cast sub-narray and a row that raises" do
    script = <<~RUBY
      require "cumo/narray"
      caught = 0
      GC.stress = true
      10.times do
        Cumo::DFloat.new(2, 3).store([Cumo::Int32[1, 0, 1], Cumo::DFloat.new(2, 3)])
      rescue Cumo::NArray::ShapeError
        caught += 1
      end
      GC.stress = false
      print caught
    RUBY
    assert_equal("10", run_child(script))
  end

  test "store into a strided view is not clobbered by a later allocation" do
    # Storing a Ruby Array into a strided destination stages it in a device
    # buffer and launches a kernel to scatter it. The buffer was released right
    # after the launch, so the memory pool could hand it out again while the
    # kernel was still reading it; from_binary then memcpy'd over it from the
    # host, which does not wait for the stream.
    n = 1_000_000
    src = Array.new(n, 7.0)
    poison = [-1.0].pack("d") * n

    5.times do
      a = Cumo::DFloat.zeros(n, 2)
      a[true, 0] = src
      Cumo::DFloat.from_binary(poison)
      assert { a[true, 0].eq(7.0).count_true == n }
    end
  end

  # cumo_na_parse_narray_index() copied an NArray index straight to the device
  # with no bounds check, so an out-of-range index read out of bounds and a
  # negative one -- which is an ordinary way to index -- became a huge size_t
  # and segfaulted. Every case below is written twice, once for [] and once for
  # at(): they share cumo_na_parse_narray_index(), so one fix closes both, and
  # without both a later at_mode branch could reopen one of them unnoticed.
  #
  # Passing here is not the same as being in bounds: the memory pool rounds
  # allocations up, so a small out-of-range read used to land inside the same
  # chunk and quietly return a value.
  test "an out-of-range NArray index raises" do
    a = Cumo::DFloat.new(4).seq
    v = Cumo::DFloat.new(8).seq[0..3]

    [a, v].each do |x|
      [Cumo::Int32, Cumo::Int64].each do |itype|
        assert_raise(IndexError) { x[itype[4]] }
        assert_raise(IndexError) { x[itype[9999]] }
        assert_raise(IndexError) { x[itype[0, 4]] }
        assert_raise(IndexError) { x.at(itype[4]) }
        assert_raise(IndexError) { x.at(itype[9999]) }
      end
      assert_raise(IndexError) { x[Cumo::Int64[1 << 40]] }
      assert_raise(IndexError) { x.at(Cumo::Int64[1 << 40]) }
    end
  end

  test "at frees its index array once when a launch raises" do
    require "fiddle"
    so = $LOADED_FEATURES.grep(%r{/cumo\.so\z}).first
    begin
      set_device = Fiddle::Function.new(Fiddle.dlopen(so)["cudaSetDevice"], [Fiddle::TYPE_INT], Fiddle::TYPE_INT)
    rescue Fiddle::DLError
      omit "cumo.so does not export the CUDA runtime here"
    end
    a = Cumo::DFloat.new(3, 3).seq

    [a, a.transpose, a.reverse, a[[0, 1, 2], [0, 1, 2]]].each do |x|
      8.times do
        # The next launch reports the error this call leaves behind.
        set_device.call(9999)
        assert_raise(Cumo::CUDA::RuntimeError) { x.at([0, 1], [1, 2]) }
      end
    end
    live = Array.new(40) { |i| Cumo::Int64.new(2).fill(i) }
    GC.start
    Array.new(40) { |i| Cumo::Int64.new(2).fill(1000 + i) }
    assert_equal(Array.new(40) { |i| [i, i] }, live.map(&:to_a))
  end

  test "an operation works after the buffer of a loop could not be allocated" do
    small = Cumo::DFloat.ones(4, 4, 4, 4)
    ids = [0, 1, 2, 3]
    zeros = [0] * 4096
    # 2**48 elements, which take no memory until a loop needs a buffer
    big = Cumo::DFloat.ones(1, 1, 1, 1)[zeros, zeros, zeros, zeros]

    30.times { small[ids, ids, ids, ids].inplace + 1 }
    10.times do
      assert_raise(Cumo::CUDA::OutOfMemoryError, Cumo::CUDA::RuntimeError) { big.inplace + 1 }
      assert_equal([3, 4], (Cumo::DFloat[1, 2] + 2).to_a)
    end
  end

  test "a negative NArray index counts from the end" do
    a = Cumo::DFloat.new(4).seq
    v = Cumo::DFloat.new(8).seq[0..3]

    [a, v].each do |x|
      assert { x[Cumo::Int32[-1]] == [3] }
      assert { x[Cumo::Int32[-4]] == [0] }
      assert { x[Cumo::Int32[-1, -2]] == [3, 2] }
      assert { x.at(Cumo::Int32[-1]) == [3] }
      # same index as a Ruby Array, which was always checked
      assert { x[Cumo::Int32[-1]] == x[[-1]] }
      assert { x.at(Cumo::Int32[-1]) == x.at([-1]) }
      # one past the end going backwards
      assert_raise(IndexError) { x[Cumo::Int32[-5]] }
      assert_raise(IndexError) { x.at(Cumo::Int32[-5]) }
    end
  end

  test "an NArray index is checked in every dimension" do
    a = Cumo::DFloat.new(3, 4).seq

    assert { a[Cumo::Int32[0, 2], Cumo::Int32[1, 3]] == [[1, 3], [9, 11]] }
    assert { a[Cumo::Int32[-1], Cumo::Int32[-1]] == [[11]] }
    assert_raise(IndexError) { a[Cumo::Int32[3], Cumo::Int32[0]] }
    assert_raise(IndexError) { a[Cumo::Int32[0], Cumo::Int32[4]] }
    assert_raise(IndexError) { a[Cumo::Int32[0], Cumo::Int32[-5]] }
    assert { a.at(Cumo::Int32[0, 2], Cumo::Int32[1, 3]) == [1, 11] }
    assert_raise(IndexError) { a.at(Cumo::Int32[0, 3], Cumo::Int32[0, 0]) }
  end

  test "an Int32 or Int64 index view is read from its own first element" do
    x = Cumo::DFloat.new(10).seq * 10
    [Cumo::Int32, Cumo::Int64].each do |itype|
      idx = itype[9, 9, 2, -1, 5, -10, 9]
      assert { x[idx[2..5]] == [20, 90, 50, 0] }
      assert { x.at(idx[2..5]) == [20, 90, 50, 0] }
      assert { x[idx[3..3]] == [90] }
      y = x.dup
      y[idx[2..4]] = -1
      assert { y == [0, 10, -1, 30, 40, -1, 60, 70, 80, -1] }
    end
  end

  test "a stepped Int32 or Int64 index view is read element by element" do
    x = Cumo::DFloat.new(10).seq * 10
    [Cumo::Int32, Cumo::Int64].each do |itype|
      idx = itype[1, 9, 3, 9, -2, 9]
      assert { x[idx[(0..-1) % 2]] == [10, 30, 80] }
      assert { x[idx.reverse] == [90, 80, 90, 30, 90, 10] }
      y = x.dup
      y[idx[(0..-1) % 2]] = -1
      assert { y == [0, -1, 20, -1, 40, 50, 60, 70, -1, 90] }
    end
  end

  test "indexing by a Bit array is unaffected by the range check" do
    # A Bit index goes through where(), whose result is in range by
    # construction, so the check must not reject it.
    a = Cumo::DFloat.new(6).seq

    assert { a[a > 2.0] == [3, 4, 5] }
    assert { a[a.eq(0.0)] == [0] }
    assert { a[a > 99.0].size == 0 }
    assert { a[Cumo::Bit[1, 0, 1, 0, 1, 0]] == [0, 2, 4] }
  end

  test "a non-Integer step raises" do
    # cumo_na_parse_range() took the step through NUM2SSIZET(), which truncates
    # a Float, and then divided by it: a step under 1 truncated to 0 and killed
    # the process with SIGFPE, which Ruby cannot rescue, while a step above 1
    # was silently truncated and walked with a step the caller never asked for.
    a = Cumo::DFloat.new(10).seq

    assert_raise(ArgumentError) { a[(0..9).step(0.5)] }
    assert_raise(ArgumentError) { a[(0..9).step(1.5)] }
    assert_raise(ArgumentError) { a[(0..9) % 0.5] }
    assert_raise(ArgumentError) { a.at((0..9).step(0.5)) }

    assert { a[(0..9).step(2)] == [0, 2, 4, 6, 8] }
    assert { a[(0..9) % 3] == [0, 3, 6, 9] }
    assert { a[9.step(0, -2)] == [9, 7, 5, 3, 1] }
  end

  test "a new axis on a data array does not read past the strides" do
    # cumo_na_index_aref_nadata() indexes an ALLOCA_N buffer of exactly
    # base.ndim entries with q[i].orig_dim, and a trailing :new leaves
    # orig_dim == base.ndim (cumo_na_index_parse_args() advances j but not k
    # for :new). The view path got this guard in #160; the data path, which is
    # where a plain NArray is routed, did not. The read was 8 bytes past the
    # end and nothing observable depended on it -- the value became the stride
    # of a size-1 dimension whose only index is zero -- so the results below
    # were already correct. They pin the behaviour the guard has to preserve.
    a = Cumo::DFloat.new(4).seq
    assert { a[true, :new].shape == [4, 1] }
    assert { a[true, :new].to_a == [[0], [1], [2], [3]] }
    assert { a[:new, true].shape == [1, 4] }
    assert { a[:new, true].to_a == [[0, 1, 2, 3]] }

    b = Cumo::DFloat.new(2, 3).seq
    assert { b[true, true, :new].shape == [2, 3, 1] }
    assert { b[true, true, :new].to_a == [[[0], [1], [2]], [[3], [4], [5]]] }

    v = Cumo::DFloat.new(6).seq[0..3]
    assert { v[true, :new].to_a == [[0], [1], [2], [3]] }
  end

  sub_test_case "max_index/min_index with nan: true" do
    nan = Float::NAN

    test "one dimension" do
      a = Cumo::DFloat[3, 4, nan, 2]
      assert_equal([2], a.max_index(nan: true).to_a)
      assert_equal([2], a.min_index(nan: true).to_a)

      b = Cumo::DFloat[3, 4, 1, 2]
      assert_equal([1], b.max_index(nan: true).to_a)
      assert_equal([2], b.min_index(nan: true).to_a)
    end

    test "the index is into the whole array, not into the axis" do
      b = Cumo::DFloat[[3, 4, 1], [nan, 2, 5]]
      assert_equal([3], b.max_index(nan: true).to_a)
      assert_equal([3], b.min_index(nan: true).to_a)
      assert_equal([3, 1, 5], b.max_index(axis: 0, nan: true).to_a)
      assert_equal([1, 3], b.max_index(axis: 1, nan: true).to_a)
      assert_equal([3, 4, 2], b.min_index(axis: 0, nan: true).to_a)
      assert_equal([2, 3], b.min_index(axis: 1, nan: true).to_a)
    end

    test "SFloat and a view" do
      assert_equal([2], Cumo::SFloat[3, 4, nan, 2].max_index(nan: true).to_a)
      assert_equal([2], Cumo::DFloat[3, 4, nan, 2, 9][0...4].max_index(nan: true).to_a)
    end

    test "the kernel path is unaffected" do
      a = Cumo::DFloat[[3, 4, 1], [9, 2, 5]]
      assert_equal([3], a.max_index.to_a)
      assert_equal([1, 3], a.max_index(axis: 1).to_a)
      assert_equal([2], a.min_index.to_a)
    end
  end

  sub_test_case "poly" do
    test "evaluates the polynomial" do
      x = Cumo::DFloat.new(4).seq(1)
      assert_equal([3.0, 5.0, 7.0, 9.0], x.poly(1.0, 2.0).to_a)
      assert_equal([6.0, 17.0, 34.0, 57.0], x.poly(1.0, 2.0, 3.0).to_a)
      assert_equal([3.0, 3.0, 3.0, 3.0], x.poly(3.0).to_a)
      assert_equal([1.0, 2.0, 3.0, 4.0], x.poly.to_a)
      assert_equal([5.0], Cumo::DFloat[2.0].poly(1.0, 2.0).to_a)
    end

    test "narray coefficients" do
      x = Cumo::DFloat.new(4).seq(1)
      a0 = Cumo::DFloat[1, 1, 1, 1]
      a1 = Cumo::DFloat[2, 2, 2, 2]
      assert_equal([3.0, 5.0, 7.0, 9.0], x.poly(a0, a1).to_a)
    end

    test "every dtype" do
      assert_equal([3.0, 5.0, 7.0, 9.0], Cumo::SFloat.new(4).seq(1).poly(1.0, 2.0).to_a)
      assert_equal([3, 5, 7, 9], Cumo::Int32.new(4).seq(1).poly(1, 2).to_a)
      assert_equal([3, 5, 7, 9], Cumo::RObject.new(4).seq(1).poly(1, 2).to_a)
    end
  end

  sub_test_case "integer #sum / #prod widen to 64 bits" do
    # The shared-memory tree merges partials that have already outgrown the
    # element type, so anything narrower than 64 bits has to survive the merge.
    sum_widths = {
      Cumo::Int8 => 5,
      Cumo::Int16 => 12,
      Cumo::Int32 => 30,
      Cumo::Int64 => 50,
      Cumo::UInt8 => 5,
      Cumo::UInt16 => 12,
      Cumo::UInt32 => 30,
      Cumo::UInt64 => 50
    }

    sum_widths.each do |dtype, bits|
      test "#{dtype}#sum over partials wider than the element" do
        [4, 8, 64, 1024].each do |n|
          assert_equal(n * (2**bits), dtype.new(n).fill(2**bits).sum)
        end
      end

      test "#{dtype}#sum over a long sequence" do
        a = dtype.new(100_000).seq
        assert_equal(a.to_a.sum, a.sum)
      end

      test "#{dtype}#sum over an axis" do
        a = dtype.new(4, 256).seq
        rows = a.to_a
        assert_equal(rows.map(&:sum), a.sum(axis: 1).to_a)
        assert_equal(rows.transpose.map(&:sum), a.sum(axis: 0).to_a)
      end
    end

    # A merged partial only outgrows a 32 bit element once the whole product has
    # outgrown the 64 bit accumulator, so prod can only show this on 8 and 16 bit.
    prod_values = {
      Cumo::Int8 => 8,
      Cumo::UInt8 => 8,
      Cumo::Int16 => 32,
      Cumo::UInt16 => 32
    }

    prod_values.each do |dtype, value|
      test "#{dtype}#prod over partials wider than the element" do
        assert_equal(value**8, dtype.new(8).fill(value).prod)
      end
    end

    sum_widths.each_key do |dtype|
      test "#{dtype}#prod over small values" do
        a = dtype.new(6).seq(1)
        assert_equal(a.to_a.reduce(:*), a.prod)
      end
    end
  end

  sub_test_case "bincount" do
    int_types = [
      Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64,
      Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64,
    ]

    test "counts every value" do
      int_types.each do |dtype|
        assert_equal([1, 3, 1, 1, 0, 0, 0, 1], dtype[0, 1, 1, 3, 2, 1, 7].bincount.to_a)
      end
    end

    test "the result is as long as the largest value plus one" do
      x = Cumo::Int32[0, 1, 1, 3, 2, 1, 7, 23]
      assert_equal(x.max.to_a.first + 1, x.bincount.size)
    end

    test "minlength extends but does not truncate" do
      assert_equal([1, 2, 0, 0, 0, 0], Cumo::Int32[0, 1, 1].bincount(minlength: 6).to_a)
      assert_equal([1, 1, 0, 0, 0, 1], Cumo::Int32[0, 1, 5].bincount(minlength: 2).to_a)
    end

    test "weights" do
      x = Cumo::Int32[0, 1, 1, 2, 2, 2]
      w = Cumo::DFloat[0.3, 0.5, 0.2, 0.7, 1.0, -0.6]
      [0.3, 0.7, 1.1].zip(x.bincount(w).to_a) { |want, got| assert_in_delta(want, got, 1e-12) }
      assert_equal([1.0, 2.0, 3.0], x.bincount(Cumo::SFloat[1, 1, 1, 1, 1, 1]).to_a)
      assert_raise(Cumo::NArray::ShapeError) { Cumo::Int32[0, 1].bincount(Cumo::DFloat[1, 2, 3]) }
    end

    test "a negative element raises" do
      assert_raise(ArgumentError) { Cumo::Int32[0, -1, 2].bincount }
    end

    test "views and multi-dimensional input" do
      assert_equal([1, 2, 0, 1], Cumo::Int32[0, 1, 1, 3, 9][0...4].bincount.to_a)
      assert_equal([[1, 1, 0, 0], [0, 1, 0, 1]], Cumo::Int32[[0, 1], [1, 3]].bincount.to_a)
    end

    test "an item too large to size the output raises" do
      assert_raise(RangeError) { Cumo::UInt64[(2**64) - 1].bincount }
      assert_raise(RangeError) { Cumo::UInt64[(2**64) - 1, (2**62) + 1000].bincount(minlength: 8) }
    end

    test "the arguments are converted before the array is scanned" do
      setter = Class.new do
        def initialize(array, value)
          @array = array
          @value = value
        end

        def to_int
          @array[0] = @value
          3
        end

        def to_f
          @array[0] = @value
          1.0
        end
      end

      a = Cumo::Int32[0, 1, 2]
      r = a.bincount(minlength: setter.new(a, 100_000))
      assert_equal(100_001, r.size)
      assert_equal([1, 1, 1, 3], [r[100_000], r[1], r[2]].map { |x| x.to_a.first } << r.to_a.sum)

      a = Cumo::Int32[0, 1, 2]
      r = a.bincount([setter.new(a, 100_000), 2.0, 3.0])
      assert_equal(100_001, r.size)
      assert_equal([1.0, 2.0, 3.0], [r[100_000], r[1], r[2]].map { |x| x.to_a.first })

      a = Cumo::Int32[0, 1, 2]
      assert_raise(ArgumentError) { a.bincount(minlength: setter.new(a, -1)) }
    end

    def bincount_expect(nested, length)
      return nested.map { |row| bincount_expect(row, length) } if nested.first.is_a?(Array)

      counts = Array.new(length, 0)
      nested.each { |x| counts[x] += 1 }
      counts
    end

    def bincount_expect_weighted(nested, weights, length)
      if nested.first.is_a?(Array)
        return nested.zip(weights).map { |row, w| bincount_expect_weighted(row, w, length) }
      end

      sums = Array.new(length, 0.0)
      nested.each_with_index { |x, i| sums[x] += weights[i] }
      sums
    end

    test "every element of a view is counted" do
      # The count ran on the host, one element at a time, behind a device
      # synchronization. The expectations are tallied in Ruby rather than taken
      # from a contiguous copy, so a wrong address cannot cancel out.
      rows = 12
      cols = 25
      lim = 37
      xs = Array.new(rows * cols) { |i| (i * 7) % lim }
      idx = [9, 0, 4, 11, 2]

      views = {
        "contiguous" => ->(a) { a },
        "column slice" => ->(a) { a[true, 3...(cols - 4)] },
        "reversed" => ->(a) { a[true, (cols - 1).step(0, -1)] },
        "row stride" => ->(a) { a[0.step(rows - 1, 3), true] },
        "index view" => ->(a) { a[idx, true] },
        # the index has to be on the last axis for one to reach the kernel; on
        # an outer axis ndloop walks it itself
        "column index" => ->(a) { a[true, [7, 0, 19, 3, 24, 11]] },
        "transpose" => ->(a) { a.transpose },
      }

      int_types.each do |dtype|
        next if dtype == Cumo::Int8 # lim does not fit

        src = dtype.cast(xs).reshape(rows, cols)
        views.each do |what, take|
          v = take.call(src)
          length = v.to_a.flatten.max + 1
          assert_equal(bincount_expect(v.to_a, length), v.bincount.to_a, "#{dtype} #{what}")
          assert_equal(bincount_expect(v.to_a, length + 9), v.bincount(minlength: length + 9).to_a,
                       "#{dtype} #{what} minlength")
        end

        flat = dtype.cast(xs)
        [flat[[13, 2, 40, 7, 99, 0, 61]], flat[(0...(rows * cols)).step(5)],
         flat[((rows * cols) - 1).step(0, -2)]].each_with_index do |v, i|
          length = v.to_a.max + 1
          assert_equal(bincount_expect(v.to_a, length), v.bincount.to_a, "#{dtype} 1-d view #{i}")
        end
      end

      # weights, whose sums stay exact so the order the additions run in cannot
      # show up in the answer
      ws = Array.new(rows * cols) { |i| ((i * 3) % 11) - 5.0 }
      [Cumo::SFloat, Cumo::DFloat].each do |wtype|
        src = Cumo::Int32.cast(xs).reshape(rows, cols)
        weight = wtype.cast(ws).reshape(rows, cols)
        views.each do |what, take|
          v = take.call(src)
          w = take.call(weight)
          length = v.to_a.flatten.max + 1
          got = v.bincount(w).to_a
          want = bincount_expect_weighted(v.to_a, w.to_a, length)
          assert_equal(want, got, "#{wtype} #{what}")
        end
      end
    end

    test "a view of one row is repeated over the rows of the other operand" do
      # the neighbours are what a row stride left on the repeated axis reads
      one_row = {
        "row slice" => ->(rows) { rows[1..1, true] },
        "new axis" => ->(rows) { rows[1, true][:new, true] },
        "expand_dims" => ->(rows) { rows[1, true].expand_dims(0) },
        "row index" => ->(rows) { rows[[1], true] },
        "transpose" => ->(rows) { rows.transpose.dup.transpose[1..1, true] },
        "reversed" => ->(rows) { rows[true, 2.step(0, -1)].dup[1..1, 2.step(0, -1)] },
      }
      xs = [[0, 1, 2], [2, 0, 0], [1, 1, 2]]
      [Cumo::SFloat, Cumo::DFloat].each do |wtype|
        weights = wtype[[100, 200, 300], [1, 2, 4], [500, 600, 700], [800, 900, 1000]]
        items = Cumo::Int32[[2, 2, 2], [0, 2, 1], [1, 1, 1], [0, 0, 0]]
        one_row.each do |what, take|
          assert_equal([[1, 2, 4], [6, 0, 1], [0, 3, 4]],
                       Cumo::Int32.cast(xs).bincount(take.call(weights)).to_a, "#{wtype} weight, #{what}")
          assert_equal([[100, 300, 200], [1, 4, 2], [500, 700, 600], [800, 1000, 900]],
                       take.call(items).bincount(weights).to_a, "#{wtype} items, #{what}")
        end

        plane = wtype[xs.map { |row| row.map { |v| 2**v } }, Array.new(3) { [100, 200, 300] }]
        assert_equal([[[1, 2, 4], [2, 0, 4], [0, 4, 4]]] * 2,
                     Cumo::Int32.cast([xs, xs]).bincount(plane[0..0, false]).to_a, "#{wtype} leading axis of three")
      end
    end

    test "a last axis of one element taken by an index" do
      items = Cumo::Int32[[0, 1, 2], [2, 0, 0], [1, 1, 2]]
      weights = Cumo::DFloat[[1, 2, 4], [8, 16, 32], [64, 128, 256]]
      assert_equal([[0, 0, 1], [1, 0, 0], [0, 0, 1]], items[true, [2]].bincount.to_a)
      assert_equal([[0, 0, 4], [32, 0, 0], [0, 0, 256]], items[true, [2]].bincount(weights[true, [2]]).to_a)
      assert_equal([[0, 0, 256], [0, 0, 4]], items[[2, 0], [2]].bincount(weights[[2, 0], [2]]).to_a)
      # with the leading axis repeated as well
      assert_equal([[0, 0, 32], [32, 0, 0], [0, 0, 32]], items[true, [2]].bincount(weights[[1], [2]]).to_a)
      assert_equal([[0, 0, 4], [0, 0, 32], [0, 0, 256]], items[[2], [2]].bincount(weights[true, [2]]).to_a)
    end

    test "an array large enough that the filling kernel is still running" do
      r = (Cumo::Int32.new(1 << 20).seq % 997).bincount
      assert_equal(997, r.size)
      assert_equal(1 << 20, r.to_a.sum)
    end

    test "each bin is right when the blocks count in shared memory first" do
      # 32 items or more per bin take the shared memory kernel, which keeps a
      # copy of the bins per warp when they are few and one copy when many.
      [3, 2000].each do |length|
        count = length * 100
        xs = Array.new(count) { |i| (i * 7919) % length }
        ws = Array.new(count) { |i| (((i * 13) % 9) - 4) * 0.25 }
        x = Cumo::Int32.cast(xs)
        assert_equal(bincount_expect(xs, length), x.bincount.to_a, "#{length} bins")
        picked = (0...count).step(2).to_a
        assert_equal(bincount_expect(picked.map { |i| xs[i] }, length),
                     x[picked].bincount(minlength: length).to_a, "#{length} bins, index view")
        [Cumo::SFloat, Cumo::DFloat].each do |wtype|
          assert_equal(bincount_expect_weighted(xs, ws, length), x.bincount(wtype.cast(ws)).to_a,
                       "#{length} bins, #{wtype} weights")
        end
      end
    end
  end

  # The expected arrays are numpy.add.at's for the same operands, except where a
  # single subscript of a multi-dimensional array counts its elements in order,
  # as []= does.
  sub_test_case "add_at" do
    [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64,
     Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex].each do |dtype|
      test "#{dtype}#add_at adds every value of a place selected more than once" do
        a = dtype.zeros(5)
        assert_same(a, a.add_at(Cumo::Int32[1, 3, 1, 1], 1))
        assert_equal([0, 3, 0, 1, 0], a.to_a)
        a.add_at([4, -1], dtype[1, 2])
        assert_equal([0, 3, 0, 1, 3], a.to_a)
      end

      test "#{dtype}#add_at takes the subscripts of []=" do
        a = dtype.zeros(3, 2)
        a.add_at(Cumo::Int64[2, 0, 2], true, dtype[[1, 2], [3, 4], [5, 6]])
        assert_equal([[3, 4], [0, 0], [6, 8]], a.to_a)
        a.add_at(1, true, 1)
        assert_equal([[3, 4], [1, 1], [6, 8]], a.to_a)
        a.add_at(Cumo::Int32[5, 5], 2)
        assert_equal([[3, 4], [1, 1], [6, 12]], a.to_a)
      end

      # Four places share one 32-bit word for the narrowest types, which have
      # no atomic of their own.
      test "#{dtype}#add_at when many threads add to the same places" do
        a = dtype.zeros(4).add_at(Cumo::Int32.cast(Array.new(800) { |i| (i * 7) % 4 }), 1)
        assert_equal(dtype.cast([200] * 4).to_a, a.to_a)
      end
    end

    test "add_at refuses what numpy refuses" do
      assert_raise(IndexError) { Cumo::DFloat.zeros(3).add_at(Cumo::Int32[3], 1) }
      assert_raise(Cumo::NArray::ShapeError) { Cumo::DFloat.zeros(3).add_at(Cumo::Int32[0, 1], Cumo::DFloat[1, 2, 3]) }
      assert_raise(Cumo::NArray::ShapeError) { Cumo::DFloat.zeros(3).add_at(0..2, Cumo::DFloat.ones(1, 3)) }
      assert_raise(RuntimeError) { Cumo::DFloat.zeros(3).freeze.add_at(0, 1) }
    end

    # Without the copy, the thread that reads the last value would read it after
    # other threads had added to it, which takes more than one block to show.
    test "add_at reads values held in self's own memory before it adds" do
      n = 2**20
      a = Cumo::DFloat.ones(n)
      a.add_at(Cumo::Int32.new(n).fill(n - 1), a)
      assert_equal(n + 1, a[-1].to_f)
      assert_equal(1, a[0].to_f)
    end

    # numpy's add.at refuses these, though []= takes them as indexing the one element.
    test "add_at takes no subscripts on a 0-dimensional array" do
      assert_raise(IndexError) { Cumo::DFloat.cast(7).add_at(Cumo::Int32[0, 0], 1) }
      a = Cumo::DFloat.zeros(5)
      assert_raise(IndexError) { a[2].add_at(Cumo::Int32[0, 0], 1) }
      assert_equal([0, 0, 0, 0, 0], a.to_a)
      assert_equal(8, Cumo::DFloat.cast(7).add_at(1).to_f)
    end

    test "add_at adds at every element of an index array of more than one dimension" do
      assert_equal([1, 4, 0, 0, 0, 5], Cumo::DFloat.zeros(6).add_at(Cumo::Int32[[0, 5], [5, 1]], Cumo::DFloat[[1, 2], [3, 4]]).to_a)
      assert_equal([1, 1, 0, 0, 0, 2], Cumo::DFloat.zeros(6).add_at([[0, 5], [5, 1]], 1).to_a)
      assert_equal([1, 2, 1, 0, 0], Cumo::DFloat.zeros(5).add_at(Cumo::Int32[[0, 1], [1, 2]], 1).to_a)
    end

    test "add_at through a view writes the array it views" do
      a = Cumo::DFloat.zeros(6)
      a[(0..5).step(2)].add_at(Cumo::Int32[1, 1], 1)
      assert_equal([0, 0, 2, 0, 0, 0], a.to_a)
    end

    test "add_at casts the values to the receiver's type first" do
      assert_equal([2, 0], Cumo::Int32.zeros(2).add_at(Cumo::Int32[0, 0], 1.5).to_a)
      assert_equal([254, 0], Cumo::UInt8.zeros(2).add_at(Cumo::Int32[0, 0], -1).to_a)
    end

    # Read where they sit, the indices would change under the add, which takes
    # more than one block to show.
    test "add_at reads indices held in self's own memory before it adds" do
      n = 10**7
      a = Cumo::Int32.new(n).seq(1)
      a[-1] = 0
      sum = a.sum.to_i
      a.add_at(a, n)
      assert_equal(sum + (n * n), a.sum.to_i)
      assert_equal(n, a.min.to_i)
    end

    test "add_at reads values through a view of an index array" do
      src = Cumo::DFloat[10, 20, 30, 40]
      assert_equal([40, 0, 0], Cumo::DFloat.zeros(3).add_at(Cumo::Int32[0], src.at(Cumo::Int32[3])).to_a)
      assert_equal([40, 0, 40], Cumo::DFloat.zeros(3).add_at(Cumo::Int32[0, 2], src[Cumo::Int32[1, 3]][1..1]).to_a)
    end

    test "add_at refuses what []= refuses" do
      assert_raise(RuntimeError) { Cumo::DFloat.new(5).add_at(Cumo::Int32[1], 1) }
      assert_raise(TypeError) { Cumo::DFloat.zeros(4).add_at([0..2], 1) }
    end

    # A number cast lazily takes its buffer only when it is read, which runs
    # allocate. That is Ruby, and free to give up the buffer of the index array
    # or to freeze the receiver.
    test "add_at refuses what the allocate of its values changed" do
      lazy_one = lambda do |&hook|
        one = Cumo::SFloat.cast(1.0)
        one.define_singleton_method(:allocate) do
          hook&.call
          super()
        end
        one.expand_dims(0)
      end
      assert_equal([0, 256, 0, 0], Cumo::SFloat.zeros(4).add_at(Cumo::Int32.new(256).fill(1), lazy_one.call).to_a)

      idx = Cumo::Int32.new(256).fill(1)
      other = nil
      given_up = lazy_one.call do
        idx.free
        other = Cumo::Int32.new(256).fill(3)
      end
      error = assert_raise(RuntimeError) { Cumo::SFloat.zeros(4).add_at(idx, given_up) }
      assert_equal("index lost its buffer before the call", error.message)
      assert_equal([3], other.to_a.uniq)

      idx = Cumo::Int32.new(256).fill(1)
      remade = lazy_one.call do
        idx.send(:initialize, 2)
        idx.fill(3)
      end
      error = assert_raise(Cumo::NArray::ShapeError) { Cumo::SFloat.zeros(4).add_at(idx, remade) }
      assert_equal("index no longer holds the 256 elements the call needs", error.message)

      a = Cumo::SFloat.zeros(4)
      remade_self = lazy_one.call do
        a.send(:initialize, 2)
        a.fill(0)
      end
      error = assert_raise(Cumo::NArray::ShapeError) { a.add_at(Cumo::Int32[1], remade_self) }
      assert_equal("self no longer holds the 4 elements the call needs", error.message)

      a = Cumo::SFloat.zeros(4)
      error = assert_raise(RuntimeError) { a.add_at(Cumo::Int32[1], lazy_one.call { a.freeze }) }
      assert_equal("cannot write to frozen NArray.", error.message)
      assert_equal([0, 0, 0, 0], a.to_a)
    end

    # cast is Ruby, and the values are read by the width of the receiver's type.
    # Run in a child, so the cast replaced here stays out of the other tests.
    test "add_at refuses a cast that returns an array of another class" do
      assert_child_raises("TypeError: cast did not return a Cumo::DFloat", <<~RUBY)
        small = Cumo::Int8.new(256).seq
        idx = Cumo::Int32.new(256).fill(1)
        Cumo::DFloat.define_singleton_method(:cast) { |*| small }
        begin
          Cumo::DFloat.zeros(4).add_at(idx, 1)
        rescue TypeError => e
          raise "TypeError: \#{e.message}"
        end
      RUBY
    end

    test "add_at reads values that cast answered from self before it adds" do
      assert_child_raises("no error", <<~RUBY)
        n = 2**20
        idx = (Cumo::Int32.new(n).seq + 1) % n
        a = Cumo::DFloat.ones(n)
        b = Cumo::DFloat.ones(n)
        b_view = b[0..-1]
        answer = nil
        Cumo::DFloat.define_singleton_method(:cast) { |*| answer }
        [[a, a], [b, b_view]].each do |target, given|
          answer = given
          target.add_at(idx, 1)
          got = target.to_a.tally
          raise "got \#{got}" unless got == { 2.0 => n }
        end
      RUBY
    end

    test "add_at adds the same reading indices in place as through a view" do
      [Cumo::Int32, Cumo::Int64].each do |klass|
        n = 2**20
        idx = klass.cast((Cumo::DFloat.new(n).rand * 1000).floor - 500)
        spaced = klass.zeros(2 * n)
        spaced[(0...(2 * n)).step(2)] = idx
        values = (Cumo::DFloat.new(n).rand * 8).floor
        in_place = Cumo::DFloat.zeros(1000).add_at(idx, values)
        viewed = Cumo::DFloat.zeros(1000).add_at(spaced[(0...(2 * n)).step(2)], values)
        assert_equal(viewed.to_a, in_place.to_a)
      end
    end
  end

  # Such an index array selects into a new array rather than a view, so the
  # store used to land in that array and go nowhere. It goes in flattened
  # instead, with the value spread over its shape, as add_at does.
  sub_test_case "[]= with an index array of more than one dimension" do
    test "writes at every element of the index array" do
      a = Cumo::DFloat.new(5).seq
      a[Cumo::Int32[[0, 1], [2, 3]]] = 99
      assert_equal([99, 99, 99, 99, 4], a.to_a)
    end

    test "counts the elements of a receiver of more than one dimension" do
      a = Cumo::DFloat.zeros(3, 4)
      a[Cumo::Int32[[0, 5], [11, 1]]] = 1
      assert_equal([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], a.to_a)
    end

    test "takes a Ruby Array of rows for the index array" do
      a = Cumo::DFloat.new(5).seq
      a[[[0, 1], [2, 3]]] = 99
      assert_equal([99, 99, 99, 99, 4], a.to_a)
      # Cumo::NArray[] answers two dimensions for a row of NArrays as well
      b = Cumo::DFloat.new(6).seq
      b[[Cumo::Int32[0, 1], Cumo::Int32[2, 3]]] = 9
      assert_equal([9, 9, 9, 9, 4, 5], b.to_a)
      # and for one whose first element is not the row, where it pads the
      # places with zeros as Cumo::NArray[] does
      c = Cumo::DFloat.new(5).seq
      c[[0, [1, 2]]] = 9
      assert_equal([9, 9, 9, 3, 4], c.to_a)
    end

    test "spreads the value over the shape of the index array" do
      a = Cumo::DFloat.new(5).seq
      a[Cumo::Int32[[0, 1], [2, 3]]] = Cumo::DFloat[[10, 11], [12, 13]]
      assert_equal([10, 11, 12, 13, 4], a.to_a)
      b = Cumo::DFloat.new(5).seq
      b[Cumo::Int32[[0, 1], [2, 3]]] = Cumo::DFloat[[7, 8]]
      assert_equal([7, 8, 7, 8, 4], b.to_a)
      c = Cumo::DFloat.new(5).seq
      assert_raise(Cumo::NArray::ShapeError) { c[Cumo::Int32[[0, 1], [2, 3]]] = Cumo::DFloat[1, 2, 3] }
    end

    test "writes through a view into the array it views" do
      base = Cumo::DFloat.new(4, 4).seq
      base[0..1, 0..1][Cumo::Int32[[0, 1], [2, 3]]] = 99
      assert_equal([[99, 99], [99, 99]], base[0..1, 0..1].to_a)
      assert_equal(2.0, base[0, 2].to_f)
    end

    test "answers the errors the other subscripts do" do
      a = Cumo::DFloat.new(5).seq
      assert_raise(IndexError) { a[Cumo::Int32[[0, 1], [2, 9]]] = 1 }
      assert_raise(RuntimeError) { a.freeze[Cumo::Int32[[0, 1], [2, 3]]] = 1 }
      assert_equal([0, 1, 2, 3, 4], a.to_a)
    end

    # A value with nothing in it leaves the array it is stored into as it was,
    # and the receiver is no different.
    test "a value with nothing in it writes nothing" do
      a = Cumo::DFloat[7, 8]
      a[Cumo::Int32[[0], [1]]] = Cumo::DFloat[]
      assert_equal([7, 8], a.to_a)
      b = Cumo::Bit[1, 1]
      b[Cumo::Int32[[0], [1]]] = Cumo::Bit[]
      assert_equal([1, 1], b.to_a)
      c = Cumo::RObject[7, 8]
      c[Cumo::Int32[[0], [1]]] = Cumo::RObject[]
      assert_equal([7, 8], c.to_a)
      # one whose shape does not broadcast is refused, as it is elsewhere
      d = Cumo::DFloat.new(5).seq
      assert_raise(Cumo::NArray::ShapeError) { d[Cumo::Int32[[0, 1], [2, 3]]] = Cumo::DFloat.zeros(0, 2) }
      assert_equal([0, 1, 2, 3, 4], d.to_a)
    end

    test "an index out of range is answered before the value is read" do
      a = Cumo::Int32.zeros(1)
      assert_raise(IndexError) { a[Cumo::Int32[[1]]] = [["bad"]] }
      assert_raise(IndexError) { a[Cumo::Int32[[1]]] = 5 }
    end

    test "an index array with nothing in it writes nothing" do
      a = Cumo::DFloat.new(3).seq
      a[Cumo::Int32.zeros(0, 2)] = 9
      assert_equal([0, 1, 2], a.to_a)
    end

    test "a Cumo::Bit receiver writes at every element of it" do
      a = Cumo::Bit.new(6).fill(0)
      a[Cumo::Int32[[0, 1], [4, 5]]] = 1
      assert_equal([1, 1, 0, 0, 1, 1], a.to_a)
    end

    test "a Cumo::RObject receiver writes at every element of it" do
      a = Cumo::RObject.new(5).seq
      a[Cumo::Int32[[0, 1], [2, 3]]] = 99
      assert_equal([99, 99, 99, 99, 4], a.to_a)
    end

    # The value reaches the same store as with every other subscript, which
    # keeps an object an object rather than asking it for an Array.
    test "a value that is not an array goes in as it is" do
      a = Cumo::RObject.new(5).seq
      a[Cumo::Int32[[0, 1], [2, 3]]] = nil
      assert_equal([nil, nil, nil, nil, 4], a.to_a)
      b = Cumo::RObject.new(3).seq
      b[Cumo::Int32[[0, 1]]] = (1..2)
      assert_equal([1..2, 1..2, 2], b.to_a)
    end

    # A Ruby Array is padded and truncated to the shape it is stored into, and
    # an NArray broadcasts, which is what the other subscripts do as well.
    test "a Ruby Array value is padded and truncated as it is elsewhere" do
      a = Cumo::DFloat.new(5).seq
      a[Cumo::Int32[[0, 1], [2, 3]]] = [[7, 8]]
      assert_equal([7, 8, 0, 0, 4], a.to_a)
      b = Cumo::DFloat.new(5).seq
      b[Cumo::Int32[[0, 1], [2, 3]]] = [[7, 8, 9], [1, 2, 3]]
      assert_equal([7, 8, 1, 2, 4], b.to_a)
      c = Cumo::DFloat.new(2, 2).seq
      c[true, true] = [[7, 8]]
      assert_equal([[7, 8], [0, 0]], c.to_a)
      # A flat one goes in as it does for a selection of the same shape, which
      # is the shape of the index array
      d = Cumo::DFloat.new(5).seq
      d[Cumo::Int32[[0, 1], [2, 3]]] = [1, 2]
      e = Cumo::DFloat.zeros(2, 2)
      e[true, true] = [1, 2]
      assert_equal(e.to_a.flatten + [4], d.to_a)
    end

    # A Bit subscript is a mask, which selects where it is true whatever its
    # shape, and already wrote through a view.
    test "a Bit mask of more than one dimension selects where it is true" do
      a = Cumo::DFloat.new(2, 3).seq
      a[Cumo::Bit[[1, 0, 1], [0, 1, 0]]] = 99
      assert_equal([[99, 1, 99], [3, 99, 5]], a.to_a)
    end
  end

  sub_test_case "a flat Array of indices as the only subscript" do
    operations = {
      "[]" => ->(a, index) { a[index].to_a },
      "slice" => ->(a, index) { a.slice(index).to_a },
      "at" => ->(a, index) { a.at(index).to_a },
      "[]=" => ->(a, index) { a[index] = 1; a.to_a },
      "add_at" => ->(a, index) { a.add_at(index, 1).to_a },
    }

    conversions = lambda do |&block|
      count = 0
      trace = TracePoint.new(:c_call) do |tp|
        count += 1 if tp.method_id == :[] && tp.self.equal?(Cumo::NArray)
      end
      trace.enable(&block)
      count
    end

    operations.each do |name, operation|
      test "#{name} does not make an NArray of it" do
        indices = [[3, 1, 1], [-1], [], [0.5, 2], [Cumo::Int32[3].sum, 1], [true, false] * 2]
        types = name == "add_at" ? [Cumo::DFloat] : [Cumo::DFloat, Cumo::Bit]
        types.product(indices) do |type, index|
          a = type.zeros(4)
          assert_equal(0, conversions.call { operation.call(a, index) }, "#{type} #{index.inspect}")
        end
        next if name == "at"

        types.product([[[3, 1]], [Cumo::Int32[3, 1]]]) do |type, index|
          a = type.zeros(4)
          assert_equal(1, conversions.call { operation.call(a, index) }, "#{type} #{index.inspect}")
        end
      end

      test "#{name} raises what an axis raises for an element that is not an index" do
        [[nil], [nil, nil], [0..], ["1"], [Object.new]].each do |index|
          assert_raise(TypeError, index.inspect) { operation.call(Cumo::DFloat.new(4).seq, index) }
          assert_raise(TypeError, index.inspect) { Cumo::DFloat.new(1, 4).seq[0, index] }
        end
        assert_raise(IndexError) { operation.call(Cumo::DFloat.new(4).seq, [4, nil]) }
      end
    end

    test "takes a 0-dimensional array among its elements as an index" do
      three = Cumo::Int32[3].sum
      a = Cumo::DFloat.new(4).seq
      assert_equal([3, 1], a[[three, 1]].to_a)
      a[[three, 1]] = [30, 10]
      assert_equal([0, 10, 2, 30], a.to_a)
      a.add_at([three, 1, three], 1)
      assert_equal([0, 11, 2, 32], a.to_a)
      b = Cumo::Bit.zeros(4)
      b[[three, 1]] = 1
      assert_equal([0, 1, 0, 1], b.to_a)
    end
  end

  # These all run a host loop over managed memory, so they read whatever the
  # last kernel has written so far unless they synchronize first. The arrays
  # are large enough that the kernel filling them is still in flight.
  # A host memcpy into managed memory does not wait for the stream, and the pool
  # hands back chunks a still-running kernel may be writing.
  sub_test_case "host writes synchronize before touching device memory" do
    n = 1 << 18
    rounds = 30

    test "from_binary over a recycled chunk" do
      zeros = ("\0" * (n * 8)).freeze
      rounds.times do
        a = Cumo::DFloat.new(n).seq(1)
        a.free
        b = Cumo::DFloat.from_binary(zeros)
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        assert_equal(0, b.ne(0.0).count_true.to_i)
      end
    end

    test "store_binary over memory a kernel is still writing" do
      rounds.times do
        a = Cumo::DFloat.new(n).seq(1)
        a.store_binary(+("\0" * (n * 8)))
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        assert_equal(0, a.ne(0.0).count_true.to_i)
      end
    end

    # Each destination is written by the elements that are being stored into it,
    # and what the store does not reach keeps what they wrote.
    test "storing RObject whose elements write the destination" do
      slow = Cumo::SFloat.new(3000, 3000).seq
      slow.dot(slow).free
      views = { whole: nil, slice: [1..2, [0, 3]], step: [(0..-1) % 2, [1, 3]], index: [[3, 1], [0, 2]] }
      { Cumo::DFloat => 9, Cumo::Int32 => 9, Cumo::HFloat => 9, Cumo::DComplex => 9, Cumo::Bit => 1 }.each do |dtype, other|
        views.each do |name, (at, rest)|
          a = dtype.zeros(at ? 4 : 2)
          writer = Object.new
          write = lambda do
            slow.dot(slow).free
            a.fill(other)
            1
          end
          writer.define_singleton_method(:to_int) { write.call }
          writer.define_singleton_method(:to_f) { write.call.to_f }
          writer.define_singleton_method(:real) { write.call }
          writer.define_singleton_method(:imag) { 0 }
          writer.define_singleton_method(:==) { |x| write.call == x }
          dst = at ? a[at] : a
          dst.store(Cumo::RObject[writer, 0])
          assert_equal([1, 0], dst.to_a, "#{dtype} #{name}")
          assert_equal([other] * 2, a.to_a.values_at(*rest), "#{dtype} #{name}") if at
        end
      end
    end

    test "storing RObject that cannot be converted leaves the destination" do
      bad = Object.new
      %i[to_int to_f real ==].each { |m| bad.define_singleton_method(m) { |*| raise IndexError } }
      [Cumo::Int32, Cumo::SFloat, Cumo::DComplex, Cumo::Bit].each do |dtype|
        a = dtype.zeros(8)
        [a[0..3], a[(0..-1) % 2], a[[7, 5, 3, 1]]].each do |view|
          assert_raise(IndexError) { view.store(Cumo::RObject[1, 1, bad, 1]) }
        end
        assert_raise(IndexError) { a.store(Cumo::RObject.cast([1] * 7 + [bad])) }
        assert_equal([0] * 8, a.to_a, dtype.name)
      end
    end

    # The error comes before any element is asked to convert itself.
    test "storing RObject into a destination that cannot take it" do
      asked = 0
      element = Object.new
      element.define_singleton_method(:to_int) { asked += 1 }
      element.define_singleton_method(:==) { |_| (asked += 1).zero? }
      source = Cumo::RObject[element, 1]
      [Cumo::Int32, Cumo::Bit].each do |dtype|
        a = dtype.zeros(6)
        [dtype.zeros(3), a[0..2], a[[0, 2, 4]]].each do |dst|
          assert_raise(Cumo::NArray::ShapeError) { dst.store(source) }
        end
        [dtype.zeros(2), a[0..1], a[[0, 2]]].each do |dst|
          assert_raise(RuntimeError) { dst.freeze.store(source) }
        end
      end
      assert_equal(0, asked)
    end

    test "storing RObject holds the destination until it is stored" do
      [Cumo::Int32, Cumo::DFloat, Cumo::Bit].each do |dtype|
        [->(a) { a }, ->(a) { a[0..1] }, ->(a) { a[(0..-1) % 1] }, ->(a) { a[[1, 0]] }].each_with_index do |view, i|
          a = dtype.zeros(2)
          freed = nil
          element = Object.new
          free = lambda do
            freed = a.free
            1
          end
          element.define_singleton_method(:to_int) { free.call }
          element.define_singleton_method(:to_f) { free.call.to_f }
          element.define_singleton_method(:==) { |x| free.call == x }
          dst = view.call(a)
          dst.store(Cumo::RObject[element, 0])
          assert_equal([false, [1, 0]], [freed, dst.to_a], "#{dtype} #{i}")
        end
      end
    end

    test "storing RObject into an array its elements freeze" do
      [Cumo::Int32, Cumo::Bit].each do |dtype|
        [nil, 0..1, [1, 0]].each do |at|
          a = dtype.zeros(2)
          element = Object.new
          freeze = lambda do
            a.freeze
            1
          end
          element.define_singleton_method(:to_int) { freeze.call }
          element.define_singleton_method(:==) { |x| freeze.call == x }
          dst = at ? a[at] : a
          assert_raise(RuntimeError, "#{dtype} #{at}") { dst.store(Cumo::RObject[element, 1]) }
          assert_equal([0, 0], a.to_a, "#{dtype} #{at}")
        end
      end
    end

    # The result is allocated on one stream and copied on another, which does
    # not wait for the kernels that still write a recycled chunk.
    test "results of RObject whose elements switch the stream" do
      null = Cumo::CUDA::Stream.null
      other = Cumo::CUDA::Stream.new(non_blocking: true)
      slow = Cumo::SFloat.new(3000, 3000).seq
      slow.dot(slow).free
      element = Object.new
      switch = lambda do
        other.use
        7
      end
      element.define_singleton_method(:to_int) { switch.call }
      element.define_singleton_method(:nan?) { switch.call == 7 }
      a = Cumo::RObject.cast([element] * 32)
      { Cumo::Bit => [:isnan, 1], Cumo::Int32 => [:itself, 7] }.each do |dtype, (name, expected)|
        3.times do
          stale = dtype.zeros(32)
          Cumo::CUDA::Runtime.cudaDeviceSynchronize
          8.times { slow.dot(slow).free }
          stale.fill(0).free
          result = dtype.cast(a.public_send(name))
          Cumo::CUDA::Runtime.cudaDeviceSynchronize
          assert_equal([expected] * 32, result.to_a, dtype.name)
          null.use
        end
      end
    ensure
      null.use
      other&.destroy
    end

    test "storing RObject in a Fiber left behind does not leak" do
      omit "needs /proc/self/status" unless File.readable?("/proc/self/status")
      n = 1 << 20
      pause = Object.new
      pause.define_singleton_method(:to_f) { Fiber.yield.to_f }
      source = Cumo::RObject.new(n).fill(1.0)
      source[-1] = pause
      dst = Cumo::DFloat.zeros(n)
      rss = -> { File.read("/proc/self/status")[/VmRSS:\s+(\d+)/, 1].to_i }
      leave = lambda do |times|
        times.times do
          Fiber.new { dst.store(source) }.resume
          GC.start
        end
      end
      leave.call(3)
      before = rss.call
      leave.call(10)
      assert_operator(rss.call - before, :<, 40_000)
    end

    # A value is asked for at every place it goes to, whatever the destination.
    test "storing RObject that is broadcast converts at every place" do
      whole = ->(dtype, shape) { dtype.zeros(*shape) }
      sliced = ->(dtype, shape) { dtype.zeros(*shape.map { |size| size + 2 })[*shape.map { |size| 1..size }] }
      indexed = ->(dtype, shape) { dtype.zeros(*shape)[*shape.map { |size| (0...size).to_a.reverse }] }
      { whole: whole, sliced: sliced, indexed: indexed }.each do |name, make|
        calls = 0
        counter = Object.new
        counter.define_singleton_method(:to_int) { calls += 1 }
        counter.define_singleton_method(:==) { |_| (calls += 1).even? }
        assert_equal([1, 2, 3, 4], make.call(Cumo::Int32, [4]).store(Cumo::RObject[counter]).to_a, name.to_s)
        calls = 0
        dst = make.call(Cumo::Int32, [2, 2])
        dst.store(Cumo::RObject[counter, 0])
        assert_equal([[1, 0], [2, 0]], dst.to_a, name.to_s)
        calls = 0
        assert_equal([1, 0, 1, 0], make.call(Cumo::Bit, [4]).store(Cumo::RObject[counter]).to_a, name.to_s)
      end
    end

    test "storing RObject where an index repeats leaves the last value" do
      rows = [2, 0, 2, 1, 0]
      cols = [1, 1, 0, 3, 1, 3]
      [Cumo::Int32, Cumo::DFloat, Cumo::SComplex, Cumo::Bit].each do |dtype|
        value = dtype == Cumo::Bit ? ->(x) { x % 3 % 2 } : ->(x) { x }
        n = 4096
        dst = dtype.zeros(2)
        dst[Array.new(n) { |i| i % 2 }] = Cumo::RObject.cast(Array.new(n) { |i| value.call(i) })
        assert_equal([value.call(n - 2), value.call(n - 1)], dst.to_a, dtype.name)

        source = Array.new(rows.size) { |i| Array.new(cols.size) { |j| value.call(1 + i * cols.size + j) } }
        [[rows, cols], [rows, true], [true, cols], [rows, 0..3]].each do |at|
          size = [at[0] == true ? 5 : 3, cols.max + 1]
          size[1] = 6 if at[1] == true
          i_at = at[0] == true ? (0...5).to_a : rows
          j_at = at[1] == true ? (0...6).to_a : at[1].to_a
          expected = Array.new(size[0]) { [0] * size[1] }
          i_at.each_with_index { |i, k| j_at.each_with_index { |j, l| expected[i][j] = source[k][l] } }
          a = dtype.zeros(*size)
          a[*at] = Cumo::RObject.cast(source)[true, 0...j_at.size]
          assert_equal(expected, a.to_a, "#{dtype} #{at}")
        end
      end
    end

    test "storing RObject where nothing is stored" do
      [Cumo::Int32, Cumo::DFloat, Cumo::Bit].each do |dtype|
        empty = Cumo::RObject.new(0, 3)
        assert_equal([[1, 1, 1]], dtype.ones(1, 3).store(empty).to_a)
        assert_equal([[1, 1, 1]], dtype.ones(2, 3)[0..0, true].store(empty).to_a)
        assert_equal(1, dtype.cast(1).store(Cumo::RObject.new(0)).to_i)
        a = dtype.ones(2, 3)
        a[[], true] = Cumo::RObject[Object.new, 1, 1]
        assert_equal([[1, 1, 1]] * 2, a.to_a)
      end
    end

    test "RObject elements that launch kernels while a result is made" do
      element = Class.new do
        include Comparable

        attr_reader :value

        def initialize(value)
          @value = value
        end

        def launch
          Cumo::Int32[1] + 1
          @value
        end

        def <=>(other) = launch <=> other.value
        def ==(other) = launch == (other.is_a?(Integer) ? other : other.value)
        def to_int = launch
      end
      float = Class.new(element) do
        def nan? = launch > 3
        define_method(:infinite?) { launch > 3 ? 1 : nil }
        def finite? = launch < 3
      end
      values = [[3, 1, 4], [1, 5, 9]]
      a = Cumo::RObject.cast(values.map { |row| row.map { |x| element.new(x) } })
      f = Cumo::RObject.cast(values.map { |row| row.map { |x| float.new(x) } })
      b = Cumo::RObject.cast([element.new(3), element.new(1), element.new(5)])
      flat = values.flatten
      other = [3, 1, 5] * 2
      { eq: :==, ne: :!=, gt: :>, ge: :>=, lt: :<, le: :<= }.each do |name, op|
        expected = flat.zip(other).map { |x, y| x.public_send(op, y) ? 1 : 0 }
        assert_equal(expected, a.public_send(name, b).to_a.flatten, name.to_s)
      end
      assert_equal([[0, 0, 1], [0, 1, 1]], f.isnan.to_a)
      assert_equal([[0, 0, 1], [0, 1, 1]], f.isinf.to_a)
      assert_equal([[0, 1, 0], [1, 0, 0]], f.isfinite.to_a)
      assert_equal([2, 2], a.argmax(axis: 1).to_a)
      assert_equal([1, 0, 0], a.argmin(axis: 0).to_a)
      assert_equal([2, 5], a.max_index(axis: 1).to_a)
      assert_equal([3, 1, 2], a.min_index(axis: 0).to_a)
      assert_equal(5, a.max_index.to_i)
      assert_equal([[1, 3], [5, 1], [9, 4]], Cumo::Int32.cast(a[[1, 0], true].transpose).to_a)
      assert_equal([[1, 1, 1], [1, 1, 1]], Cumo::Bit.cast(a).to_a)
    end

    test "comparison of RObject over a recycled chunk" do
      len = 4096
      x = Array.new(len) { |i| i }
      y = Array.new(len) { |i| i + i % 3 - 1 }
      a = Cumo::RObject.cast(x)
      b = Cumo::RObject.cast(y)
      slow = Cumo::SFloat.new(3000, 3000).seq
      slow.dot(slow).free
      ops = { eq: :==, ne: :!=, gt: :>, ge: :>=, lt: :<, le: :<=, nearly_eq: :== }
      ops.each do |name, op|
        expected = x.zip(y).map { |l, r| l.public_send(op, r) ? 1 : 0 }
        [0, -1].each do |stale|
          slow.dot(slow)
          Cumo::Int8.new(len / 8).fill(stale).free
          assert_equal(expected, a.public_send(name, b).to_a, "#{name} over #{stale}")
        end
      end
    end

    test "tests and positions of RObject over a recycled chunk" do
      len = 1024
      slow = Cumo::SFloat.new(3000, 3000).seq
      slow.dot(slow).free
      rows = Cumo::RObject.cast(Array.new(len) { [3, 1, 4] })
      odd = [Float::NAN, Float::INFINITY, -Float::INFINITY, 1.0]
      floats = Cumo::RObject.cast(odd * (len * 8))
      tests = { isnan: [1, 0, 0, 0], isinf: [0, 1, 1, 0], isposinf: [0, 1, 0, 0], isneginf: [0, 0, 1, 0], isfinite: [0, 0, 0, 1] }
      flat = (0...len).map { |i| i * 3 }
      positions = {
        argmin: [1] * len, argmax: [2] * len,
        min_index: flat.map { |i| i + 1 }, max_index: flat.map { |i| i + 2 },
      }
      [0, -1].each do |stale|
        tests.each do |name, expected|
          slow.dot(slow).free
          Cumo::Int32.new(len).fill(stale).free
          assert_equal(expected * (len * 8), floats.public_send(name).to_a, "#{name} over #{stale}")
        end
        positions.each do |name, expected|
          slow.dot(slow).free
          Cumo::Int32.new(len).fill(stale).free
          assert_equal(expected, rows.public_send(name, axis: 1).to_a, "#{name} over #{stale}")
        end
      end
    end

    test "a string can be written as soon as its bytes were taken" do
      [8, 1 << 16, 1 << 25].each do |bytes|
        source = "\x01".b * bytes
        a = Cumo::UInt8.from_binary(source)
        source.setbyte(bytes - 1, 9)
        source.replace("\x02".b * bytes)
        b = Cumo::UInt8.new(bytes)
        b.store_binary(source)
        source.setbyte(bytes - 1, 9)
        source.clear
        assert_equal(bytes, a.eq(1).count_true.to_i)
        assert_equal(bytes, b.eq(2).count_true.to_i)
      end
    end

    # A frozen string is pointed at rather than copied, so nothing is written.
    test "store_binary of a frozen string" do
      a = Cumo::DFloat.new(n).seq(1)
      a.store_binary(("\0" * (n * 8)).freeze)
      assert_equal(0, a.ne(0.0).count_true.to_i)
    end
  end

  sub_test_case "host loops synchronize before reading device memory" do
    n = 1 << 20
    last = n.to_f
    total = n * (n + 1) / 2.0

    test "minmax" do
      assert_equal([1.0, last], Cumo::DFloat.new(n).seq(1).minmax)
      assert_equal([1, n], Cumo::Int32.new(n).seq(1).minmax)
      assert_equal([1, 3], Cumo::Int32[1, 2, 3].minmax)
    end

    test "nan-aware reductions" do
      a = Cumo::DFloat.new(n).seq(1)
      assert_equal([total], a.sum(nan: true).to_a)
      assert_equal([last], a.max(nan: true).to_a)
      assert_equal([1.0], a.min(nan: true).to_a)
      assert_equal([(1.0 + last) / 2], a.mean(nan: true).to_a)
    end

    test "kahan_sum" do
      assert_equal([total], Cumo::DFloat.new(n).seq(1).kahan_sum.to_a)
    end

    test "median" do
      assert_equal([(last + 1) / 2], Cumo::DFloat.new(n).seq(1).median.to_a)
    end

    test "modf" do
      frac, int = (Cumo::DFloat.new(n).seq(1) / 4).modf
      assert_equal([0.25, 0.5], frac.to_a.first(2))
      assert_equal([0.0, 0.0], int.to_a.first(2))
    end

    test "frexp" do
      frac, exp = Cumo::NMath.frexp(Cumo::DFloat.new(n).seq(1))
      assert_equal([0.5, 0.5], frac.to_a.first(2))
      assert_equal([1, 2], exp.to_a.first(2))
    end

    test "set_real and set_imag" do
      a = Cumo::DComplex.new(n).seq(1)
      a.imag = Cumo::DFloat.new(n).seq(100)
      assert_equal([Complex(1, 100), Complex(2, 101)], a.to_a.first(2))

      b = Cumo::DComplex.new(n).seq(1)
      b.real = Cumo::DFloat.new(n).seq(100)
      assert_equal([Complex(100, 0), Complex(101, 0)], b.to_a.first(2))
    end

    # A chunk of zeros comes back for the index array, so a loop that runs
    # before the kernel filling it writes every element of a row to the first.
    test "rows with nothing to store into an index view of RObject" do
      len = 64
      slow = Cumo::SFloat.new(3000, 3000).seq
      slow.dot(slow).free
      {
        [2, len] => [[], [nil, nil], [nil, [0]], [Cumo::RObject.new(0)]],
        [2, 2, len] => [[], [nil, nil], [Cumo::RObject.new(0, len)]],
      }.each do |shape, sources|
        sources.each do |source|
          a = Cumo::RObject.new(*shape).fill(9)
          rest = [true] * (shape.size - 1)
          view = a[*rest, (0...len).to_a]
          Cumo::Int64.zeros(len).free
          slow.dot(slow)
          view.reverse(-1).store(source)
          assert_equal([0], a.to_a.flatten.uniq, "#{shape} from #{source.inspect}")
        end
      end
    end
  end

  # A chunk of zeros comes back for the index array, so a loop that reads it
  # before the kernel filling it has run finds the first element everywhere.
  # What an operation takes is made up front, since making it can wait.
  sub_test_case "a host loop over an index view waits for its index array" do
    len = 64
    order = (0...len).to_a
    numbers = Array.new(len) { |i| (i * 5) + 1 }
    bits = Array.new(len) { |i| (i * 5) % 7 < 3 ? 1 : 0 }
    elements = { Cumo::RObject => numbers, Cumo::Int32 => numbers, Cumo::Bit => bits }
    operations = lambda do |type, shape|
      like = ->(t, list) { t.cast(list * (shape.inject(:*) / len)).reshape(*shape) }
      into = ->(t) { ->(v) { t.zeros(*shape).store(v) } }
      from = ->(source) { ->(v) { v.store(source) } }
      list = elements[type].reverse
      ops = {
        "copy" => :copy.to_proc,
        "to_a" => :to_a.to_proc,
        "inspect" => :inspect.to_proc,
        "each" => ->(v) { v.enum_for(:each).to_a },
        "each_with_index" => ->(v) { v.enum_for(:each_with_index).to_a },
        "stored into Int32" => into[Cumo::Int32],
        "stored into RObject" => into[Cumo::RObject],
        "stored into Bit" => into[Cumo::Bit],
        "stored as rows" => ->(v) { type.zeros(2, *shape).store([v, v]) },
        "stored as rows of RObject" => ->(v) { Cumo::RObject.zeros(2, *shape).store([v, v]) },
        "store of numbers" => from[like[Cumo::Int32, list]],
        "store of RObject" => from[like[Cumo::RObject, list]],
        "store of an Array" => from[like[Cumo::Int32, list].to_a],
      }
      if type == Cumo::Bit
        ops["where"] = :where.to_proc
        ops["where2"] = :where2.to_proc
        ops["count_true_cpu"] = :count_true_cpu.to_proc
        [Cumo::Int32, Cumo::RObject].each do |t|
          values = like[t, numbers]
          ops["mask of #{t}"] = ->(v) { values[v] }
        end
        return ops
      end
      ops["map"] = ->(v) { v.map { |x| x + 1 } }
      ops["map_with_index"] = ->(v) { v.map_with_index { |x, i| x + i } }
      ops["inplace map"] = ->(v) { v.inplace.map { |x| x + 1 } }
      ops["inplace map_with_index"] = ->(v) { v.inplace.map_with_index { |x, i| x + i } }
      ops["inplace +"] = ->(v) { v.inplace + 1 }
      ops["fill"] = ->(v) { v.fill(7) }
      ops["seq"] = ->(v) { v.seq(3, 2) }
      ops["rand"] = ->(v) { v.rand(-2, -1).store(v.lt(0)) }
      ops["store of Bit"] = from[like[Cumo::Bit, bits]]
      return ops unless type == Cumo::RObject

      ops["logseq"] = ->(v) { v.logseq(0, 1, 2) }
      ops["-@"] = :-@.to_proc
      ops["+"] = ->(v) { v + v }
      ops["eq"] = ->(v) { v.eq(numbers.last) }
      ops["sum"] = :sum.to_proc
      ops["isnan"] = :isnan.to_proc
      ops["abs"] = :abs.to_proc
      ops
    end
    elements.each do |type, list|
      [[len], [len, 2], [2, len]].each do |shape|
        test "#{type} #{shape}" do
          slow = Cumo::SFloat.new(3000, 3000).seq
          slow.dot(slow).free
          axis = shape.index(len)
          pick = shape.map { |n| n == len ? order : true }
          plain = ->(x) { x.respond_to?(:to_a) ? x.to_a : x }
          answer = lambda do |op, settle|
            base = type.cast(list * (shape.inject(:*) / len)).reshape(*shape)
            view = base[*pick]
            Cumo::Int64.zeros(len).free
            slow.dot(slow).free
            turned = view.reverse(axis)
            Cumo::CUDA::Runtime.cudaDeviceSynchronize if settle
            [Array(op.call(turned)).map(&plain), base.to_a]
          end
          operations.call(type, shape).each do |name, op|
            assert_equal(answer.call(op, true), answer.call(op, false), name)
          end
        end
      end
    end

    test "one row or element of a view another stream made" do
      slow = Cumo::SFloat.new(3000, 3000).seq
      slow.dot(slow).free
      a = Cumo::Int32.new(len).seq
      stream = Cumo::CUDA::Stream.new(non_blocking: true)
      make = lambda do
        view = a[order]
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        stream.use
        Cumo::Int64.zeros(len).free
        slow.dot(slow).free
        view.reverse
      ensure
        Cumo::CUDA::Stream.null.use
      end
      assert_equal(len - 1, make.call[0].to_i)
      assert_equal(order.reverse, make.call.to_a)
    ensure
      stream&.destroy
    end
  end

  test "a shape whose element count overflows raises" do
    assert_raise(RangeError) { Cumo::Int8.new((2**62) + 1, 4) }
    assert_raise(RangeError) { Cumo::Bit.new((2**62) + 1, 4) }
    assert_raise(RangeError) { Cumo::DFloat.new(2**32, 2**32) }
    assert_raise(RangeError) { Cumo::DFloat.zeros(2**40, 2**40, 2**40) }

    assert_equal(0, Cumo::DFloat.new(0, 2**62).size)
    assert_equal([3, 4], Cumo::DFloat.zeros(3, 4).shape)
  end

  test "a one-dimensional size whose byte count overflows raises" do
    # A one-dimensional shape is not a product, so it reaches the allocator
    # untouched by the check above.
    assert_raise(RangeError) { Cumo::DFloat.new((2**61) + 4).allocate }
    assert_raise(RangeError) { Cumo::DComplex.new((2**60) + 1).allocate }
    assert_raise(RangeError) { Cumo::RObject.new((2**61) + 4).allocate }

    assert_equal(4, Cumo::DFloat.new(4).allocate.size)
  end

  test "from_binary rejects a size whose byte count overflows" do
    assert_raise(ArgumentError) { Cumo::DFloat.from_binary(+"12345678", 2**61) }
    assert_raise(ArgumentError) { Cumo::DFloat.from_binary("12345678", [2**61]) }
    assert_raise(ArgumentError) { Cumo::DFloat.from_binary("12345678", [2**60, 4]) }
    assert_raise(ArgumentError) { Cumo::Int16.from_binary("12345678", [(2**63) + 1]) }
  end

  test "store_binary rejects a size whose byte count overflows" do
    assert_raise(ArgumentError) { Cumo::DFloat.new(2**61).store_binary(("A" * 4096).freeze) }
    assert_raise(ArgumentError) { Cumo::DComplex.new(2**60).store_binary(("A" * 4096).freeze) }
  end

  # Taking a pointer runs allocate, which is a Ruby method. These check the
  # three ways that can leave the copy that follows pointing somewhere else.
  test "store_binary refuses an array its own allocate reshaped" do
    assert_child_raises("NArray or string changed while storing binary data", <<~RUBY)
      klass = Class.new(Cumo::DFloat) { prepend Reshaping }
      klass.new(1 << 22).store_binary("A" * (1 << 25))
    RUBY
  end

  test "from_binary refuses an array its own allocate reshaped" do
    assert_child_raises("NArray or string changed while reading binary data", <<~RUBY)
      klass = Class.new(Cumo::DFloat) { prepend Reshaping }
      klass.from_binary("A" * (1 << 25), [1 << 22])
    RUBY
  end

  # marshal_load reaches its RObject branch by exact class, so the reshaping
  # allocate has to be a singleton method rather than a subclass.
  test "marshal_load refuses an RObject its own allocate reshaped" do
    assert_child_raises("RObject content size mismatch", <<~RUBY)
      g = Cumo::RObject.new(4)
      g.store([1, 2, 3, 4])
      def g.allocate
        send(:initialize, 1 << 20) unless @done
        @done = true
        super
      end
      g.marshal_load([1, [4], 0, [1, 2, 3, 4]])
    RUBY
  end

  # An allocate that never takes a buffer leaves the pointer NULL, and every
  # caller goes on to read or write through what it hands back.
  test "taking a pointer refuses an allocate that took no buffer" do
    ["klass.new(8).store_binary('A' * 64)",
     "klass.from_binary('A' * 64, [8])",
     "klass.new(8).seq.to_a"].each do |body|
      assert_child_raises("allocate left the NArray without data", <<~RUBY)
        klass = Class.new(Cumo::DFloat) { def allocate; self; end }
        #{body}
      RUBY
    end
  end

  # to_binary asked the class how wide an element is, so a subclass claiming
  # more than the type allocates read past the end and returned the bytes.
  test "a lying ELEMENT_BYTE_SIZE cannot stretch to_binary past the allocation" do
    liar = Class.new do
      def to_f = 4096.0
      def to_int = 4096
      def to_i = 4096
    end.new
    klass = Class.new(Cumo::DFloat) { const_set(:ELEMENT_BYTE_SIZE, liar) }
    assert_equal 32, klass.new(4).seq.to_binary.bytesize
  end

  # A size whose byte count wraps used to leave to_binary reporting an empty
  # string rather than refusing.
  test "a byte count that overflows is refused rather than wrapped" do
    klass = Class.new(Cumo::DFloat) { const_set(:ELEMENT_BYTE_SIZE, 2**61) }
    a = klass.new(8).seq
    assert_raise(RangeError) { a.byte_size }
    assert_equal 64, a.to_binary.bytesize
  end

  # The pointer is taken after the length used to be measured, and taking one
  # runs allocate.
  test "to_binary refuses an array its own allocate left without data" do
    assert_child_raises("allocate left the NArray without data", <<~RUBY)
      # A number cast lazily is what reaches allocate on a read at all: an
      # array with neither a buffer nor a number to put in one is refused
      # before that. Read through a view, which is the other way in.
      x = Cumo::DFloat.cast(1.0)
      v = x.view
      def x.allocate; self; end
      v.to_a
    RUBY
  end

  # The reach check measures a view against its base in element units, and took
  # that unit from the class. Claiming less than the type made it under-measure.
  test "a view is measured against its base in the element the type gives" do
    assert_child_raises("this view was made when its base was larger and no longer fits in it", <<~RUBY)
      klass = Class.new(Cumo::Int8) { const_set(:ELEMENT_BYTE_SIZE, 0) }
      base = klass.new(4).seq
      v = base[0..3]
      base.send(:initialize, 3)
      v.to_a
    RUBY
  end

  # Flattening a reversed axis stores indices that lie before the view's
  # offset. Taken as unsigned they wrapped, and the check let the view through.
  test "a flattened reversed view is refused when its base shrinks under it" do
    assert_child_raises("this view was made when its base was larger and no longer fits in it", <<~RUBY)
      b = Cumo::DFloat.new(2, 4).seq
      w = b.reverse(0).flatten
      b.marshal_load([1, [7], 0, ([0.0] * 7).pack("d*")])
      w.sum
    RUBY
    assert_child_raises("this view was made when its base was larger and no longer fits in it", <<~RUBY)
      b = Cumo::DFloat.new(2, 4).seq
      w = b.reverse(0).flatten
      b.marshal_load([1, [7], 0, ([0.0] * 7).pack("d*")])
      w.fill(1.0)
    RUBY
    assert_child_raises("this view was made when its base was larger and no longer fits in it", <<~RUBY)
      b = Cumo::Bit.new(2, 4).fill(1)
      w = b.reverse(0).flatten
      b.marshal_load([1, [7], 0, [0].pack("C")])
      w.to_a
    RUBY
    # every index before the offset, one element short
    assert_child_raises("this view was made when its base was larger and no longer fits in it", <<~RUBY)
      c = Cumo::DFloat.new(2, 10).seq
      v = c.reverse(0).flatten[10..13]
      c.marshal_load([1, [3], 0, ([0.0] * 3).pack("d*")])
      v.to_a
    RUBY
    # a bit view off a byte boundary, one bit short
    assert_child_raises("this view was made when its base was larger and no longer fits in it", <<~RUBY)
      b = Cumo::Bit.new(2, 5).fill(1)
      w = b.reverse(0).flatten
      b.marshal_load([1, [9], 0, [0, 0].pack("C*")])
      w.to_a
    RUBY
    # an index list whose largest entry comes first
    assert_child_raises("this view was made when its base was larger and no longer fits in it", <<~RUBY)
      a = Cumo::DFloat.new(1024).seq
      v = a[Cumo::Int32[1023, 0]]
      a.marshal_load([1, [1023], 0, ([0.0] * 1023).pack("d*")])
      v.to_a
    RUBY
    # a view that starts before its base
    assert_child_raises("this view was made when its base was larger and no longer fits in it", <<~RUBY)
      b = Cumo::DFloat.new(2, (1 << 60) - 1)
      u = b[0..1, 0..1].flatten[2..2]
      b.marshal_load([1, [1], 0, [1.0].pack("d")])
      u.to_a
    RUBY
    # an offset past SSIZE_MAX, which a signed cast turns negative
    assert_child_raises("this view was made when its base was larger and no longer fits in it", <<~RUBY)
      b = Cumo::DFloat.new(2, (1 << 61) - 1)
      v = b[1, [1, 2]]
      b.send(:initialize_copy, Cumo::DFloat[10.0, 20.0])
      v.to_a
    RUBY
    # (n - 1) * stride is exactly 2**64 here, so only the multiplication's own
    # overflow check refuses it: the wrapped product is 0, not negative
    assert_child_raises("this view was made when its base was larger and no longer fits in it", <<~RUBY)
      b = Cumo::Int32.new(2**31 + 1, 2**31)
      v = b[true, 0..0]
      b.send(:initialize_copy, Cumo::Int32[7])
      v.to_a
    RUBY
    # a stride too large for its field
    assert_child_raises("this view was made when its base was larger and no longer fits in it", <<~RUBY)
      b = Cumo::Int8.new(2, 1 << 62)
      v = b[0..1, 0..0]
      b.marshal_load([1, [1], 0, [1].pack("c")])
      v.to_a
    RUBY
  end

  test "a flattened reversed view still reads a base shrunk to what it reaches" do
    # the base starts larger, so shrinking it is what makes the view be measured
    b = Cumo::DFloat.new(3, 4).seq
    w = b[0..1, true].reverse(0).flatten
    b.marshal_load([1, [8], 0, (1..8).map(&:to_f).pack("d*")])
    assert_equal [5.0, 6.0, 7.0, 8.0, 1.0, 2.0, 3.0, 4.0], w.to_a

    # every index of this view lies before its offset
    c = Cumo::DFloat.new(2, 10).seq
    v = c.reverse(0).flatten[10..13]
    c.marshal_load([1, [4], 0, [5.0, 6.0, 7.0, 8.0].pack("d*")])
    assert_equal [5.0, 6.0, 7.0, 8.0], v.to_a

    bits = Cumo::Bit.new(3, 5).fill(1)
    w = bits[0..1, true].reverse(0).flatten
    bits.marshal_load([1, [10], 0, [0xff, 0x03].pack("C*")])
    assert_equal [1] * 10, w.to_a

    # an empty view keeps its offset, and reaches nothing
    a = Cumo::DFloat.new(10).seq
    e = a[5..7][[]]
    a.marshal_load([1, [0], 0, ""])
    assert_equal [], e.to_a
  end

  # Cumo::Bit packs its elements, so its byte_size is smaller than the digits
  # holding them. The guard above must not take that for a lie.
  test "to_binary keeps the packed length for a bit array" do
    assert_equal [1, 2, 5, 8], [8, 16, 33, 64].map { |n| Cumo::Bit.new(n).fill(1).to_binary.bytesize }
    a = Cumo::Bit.new(16).fill(1)
    assert_equal 16, Integer(Cumo::Bit.from_binary(a.to_binary, [16]).count_true)
  end

  # byte_size comes from the class's ELEMENT_BYTE_SIZE, which a subclass can
  # define as an object returning whatever it likes. The allocation goes by the
  # type, so a larger claim used to run the copy past it.
  test "a lying ELEMENT_BYTE_SIZE cannot stretch the copy past the allocation" do
    ["klass.from_binary('A' * (4 * 1_000_000 + 16), [4])",
     "klass.new(4).seq.store_binary('A' * (4 * 1_000_000 + 16))"].each do |body|
      assert_child_raises("string is too long to store", <<~RUBY)
        liar = Class.new do
          def to_f = 1_000_000.0
          def to_int = 1_000_000
          def to_i = 1_000_000
        end.new
        klass = Class.new(Cumo::DFloat) { const_set(:ELEMENT_BYTE_SIZE, liar) }
        #{body}
      RUBY
    end
  end

  # Taking a shape only rewrites the size, so an array that already holds data
  # would keep a buffer laid out for the shape it had.
  test "from_binary refuses an allocate that returns an array holding data" do
    assert_child_raises("allocate did not return a new NArray", <<~RUBY)
      held = Cumo::DFloat.new(2).fill(9.0)
      klass = Class.new(Cumo::DFloat) { define_singleton_method(:allocate) { held } }
      klass.from_binary("A" * (8 << 23), [1 << 23])
    RUBY
  end

  # The result is written by the width of the class asked for, so an array of
  # narrower elements used to take the write past its end.
  test "an allocate that returns an array of another dtype is refused" do
    assert_child_raises("TypeError: allocate did not return a Cumo::SFloat", <<~RUBY)
      x = Cumo::SFloat.ones(4096, 8)
      Cumo::SFloat.define_singleton_method(:allocate) { Cumo::Int8.allocate }
      begin
        x + 1
      rescue TypeError => e
        raise "TypeError: \#{e.message}"
      end
    RUBY
  end

  # allocate leaves an array with no shape until initialize runs, and a subclass
  # can skip that. No dimensions read as a single element, which it does not
  # hold. Run in a child, as reading it takes the CUDA context down.
  {
    "allocate" => "t.allocate",
    "a subclass whose initialize skips super" => "Class.new(t) { def initialize(*); end }.new(4)",
    "a view of what allocate answers" => "t.allocate.view",
    "a new axis on what allocate answers" => "t.allocate[:new]",
    "a view whose base is then initialized to be empty" =>
      "t.allocate.then { |a| a.view.tap { a.send(:initialize, 0) } }"
  }.each do |what, make|
    test "#{what} is refused where its elements are read or written" do
      assert_child_raises("no error", <<~RUBY)
        ops = {
          "read" => ->(x, y) { y + x },
          "read as the receiver" => ->(x, y) { x + y },
          "read into" => ->(x, y) { y.store(x) },
          "copied" => ->(x, _) { x.copy },
          "duplicated" => ->(x, _) { x.dup },
          "read on the host" => ->(x, _) { x.to_a },
          "dumped" => ->(x, _) { x.marshal_dump },
          "written" => ->(x, _) { x.fill(1) },
          "written in place" => ->(x, _) { x.inplace! + 1 }
        }
        bit = ops.slice("read into", "copied", "duplicated", "read on the host", "dumped", "written")
          .merge("read" => ->(x, y) { y & x }, "read as the receiver" => ->(x, y) { x & y })
        [Cumo::DFloat, Cumo::Int8, Cumo::SComplex, Cumo::RObject, Cumo::Bit].each do |t|
          (t == Cumo::Bit ? bit : ops).each do |name, op|
            x = #{make}
            got = begin
              op.call(x, t.cast([1, 0, 1, 1]))
              "no error"
            rescue StandardError => e
              "\#{e.class}: \#{e.message}"
            end
            next if got.match?(%r{\\ARuntimeError: cannot (read/write uninitialized|read unallocated) NArray\\z})
            raise "\#{t} \#{name} gave \#{got}"
          end
        end
      RUBY
    end
  end

  test "a view made before its base is initialized reads it afterwards" do
    x = Cumo::DFloat.allocate
    v = x.view
    x.send(:initialize, 3)
    x.store([5, 6, 7])
    assert_equal([6], (v + 1).to_a)
  end

  test "copying an array that was only allocated leaves the receiver as it was" do
    assert_child_raises("cannot read unallocated NArray, and the shape is [3]", <<~RUBY)
      x = Cumo::DFloat.new(3)
      begin
        x.send(:initialize_copy, Cumo::DFloat.allocate)
      rescue RuntimeError => e
        raise "\#{e.message}, and the shape is \#{x.shape}"
      end
    RUBY
  end

  # What cast answers is read as elements of the dtype asked for. An array of
  # narrower elements used to be read, or written, past its end, and one of
  # the same width was read as another dtype.
  {
    "an operation" => ["a = Cumo::DFloat.zeros(256)\nb = Cumo::SFloat.ones(256)", "a + b"],
    "a store of rows" => ["a = Cumo::DFloat.zeros(2, 256)\nb = Cumo::SFloat.ones(256)", "a.store([b, b])"],
    "the b of gemm" => ["a = Cumo::DFloat.ones(16, 16)\nb = Cumo::SFloat.ones(16, 16)", "a.gemm(b)"],
    "the c of gemm" => ["a = Cumo::DFloat.ones(16, 16)\nb = Cumo::SFloat.ones(16, 16)", "a.gemm(a, b, beta: 1)"],
    "the weight of bincount" => ["a = Cumo::Int32[0, 1, 1, 2]\nb = Cumo::Int32.new(4).fill(1)", "a.bincount(b)"]
  }.each do |what, (setup, call)|
    test "#{what} refuses a cast that returns an array of another dtype" do
      assert_child_raises("no error", <<~RUBY)
        #{setup}
        answers = [Cumo::Int8.new(*b.shape).seq, Cumo::Int64.new(*b.shape).seq,
                   Cumo::SFloat.new(*b.shape).seq, nil, Object.new]
        answer = nil
        Cumo::DFloat.define_singleton_method(:cast) { |*| answer }
        answers.each do |given|
          answer = given
          got = begin
            #{call}
            "no error"
          rescue StandardError => e
            "\#{e.class}: \#{e.message}"
          end
          raise "\#{given.class} gave \#{got}" unless got == "TypeError: cast did not return a Cumo::DFloat"
        end
      RUBY
    end
  end

  # The elements of an RObject are read as Ruby objects.
  test "an operation on an RObject refuses a cast that returns numbers" do
    assert_child_raises("TypeError: cast did not return a Cumo::RObject", <<~RUBY)
      a = Cumo::RObject.cast([1, 2, 3, 4])
      b = Cumo::DFloat[1, 2, 3, 4]
      numbers = Cumo::DFloat.new(4).seq(1)
      Cumo::RObject.define_singleton_method(:cast) { |*| numbers }
      begin
        a + b
      rescue StandardError => e
        raise "\#{e.class}: \#{e.message}"
      end
    RUBY
  end

  # The cast of a subclass answers the class the dtype is named by, and any
  # class of the same dtype passes.
  test "a store of rows into a subclass takes an array of its dtype that cast answers" do
    [Cumo::DFloat, Cumo::SComplex, Cumo::RObject, Cumo::Bit].each do |t|
      x = Class.new(t).new(1, 2)
      x.store([Cumo::Int32[1, 0]])
      assert_equal([[1, 0]], x.to_a, t.name)
    end
    k = Class.new(Cumo::DFloat)
    x = k.zeros(2, 3)
    sibling = Class.new(Cumo::DFloat).new(3).seq(7)
    k.define_singleton_method(:cast) { |*| sibling }
    x.store([Cumo::SFloat[0, 0, 0], Cumo::SFloat[0, 0, 0]])
    assert_equal([[7, 8, 9], [7, 8, 9]], x.to_a)
  end

  test "refusing what cast answers leaves the class's to_s alone" do
    k = Class.new(Cumo::DFloat)
    k.define_singleton_method(:cast) { |*| nil }
    k.define_singleton_method(:to_s) { raise ArgumentError, "to_s ran" }
    error = assert_raise(TypeError) { k.zeros(1, 2).store([Cumo::SFloat.ones(2)]) }
    assert_match(/\Acast did not return a #<Class:0x\h+>\z/, error.message)
  end

  test "an allocate may return an array of the same dtype in another class" do
    assert_child_raises("no error", <<~RUBY)
      x = Cumo::SFloat[1, 2]
      k = Class.new(Cumo::SFloat)
      y = k.new(2).seq
      Cumo::SFloat.define_singleton_method(:allocate) { Class.instance_method(:allocate).bind_call(k) }
      r = x + 1
      raise "got \#{r.class} \#{r.to_a}" unless r.class == k && r.to_a == [2, 3]
      k.define_singleton_method(:allocate) { Class.instance_method(:allocate).bind_call(Cumo::SFloat) }
      r = y.copy
      raise "got \#{r.class} \#{r.to_a}" unless r.class == Cumo::SFloat && r.to_a == [0, 1]
    RUBY
  end

  # The shape given is often the one another array holds, and reshaping that
  # array in allocate frees it. The new array used to take its shape from there.
  test "a new array takes the shape it was given before allocate reshapes its owner" do
    assert_child_raises("no error", <<~RUBY)
      x = Cumo::SFloat.new(3, 4).seq
      made = nil
      Cumo::DFloat.define_singleton_method(:allocate) do
        obj = super()
        unless made
          made = obj
          x.reshape!(12)
        end
        obj
      end
      begin
        Cumo::DFloat.cast(x)
      rescue Cumo::NArray::ShapeError
        nil
      end
      raise "got \#{made.shape}" unless made.shape == [3, 4]
    RUBY
  end

  # The bytes used to be borrowed from the marshalled string rather than
  # copied, and nothing pinned it, so a compaction moved it out from under the
  # array. Four elements on purpose: past about 512 bytes a String keeps its
  # bytes in an allocation of their own, which a compaction does not move, so a
  # larger array would pass whether or not it is copied. Runs in a child
  # process because reading the moved buffer can take the process down.
  test "a marshalled array survives a compaction that moves every object" do
    script = <<~RUBY
      require "cumo/narray"
      a = Cumo::Int32[1, 2, 3, 4]
      b = Marshal.load(Marshal.dump(a))
      3.times do
        begin
          GC.verify_compaction_references(expand_heap: true, toward: :empty)
        rescue ArgumentError
          GC.verify_compaction_references(double_heap: true, toward: :empty)
        end
      end
      print(b.to_a == a.to_a)
    RUBY
    lib = File.expand_path("../lib", __dir__)
    out = err = nil
    IO.popen([RbConfig.ruby, "-I#{lib}", "-e", script], err: [:child, :out]) { |io| out = io.read }
    assert(Process.last_status.success?, "child failed: #{out}")
    assert_equal "true", out
  end

  test "marshal_load rejects a non-array shape" do
    [42, "AAAAAAAAAAAAAAAA", nil, {}, 1.5, :abc, true, Object.new].each do |bad|
      assert_raise(ArgumentError) { Cumo::DFloat.allocate.marshal_load([1, bad, 0, +""]) }
      assert_raise(ArgumentError) { Cumo::RObject.allocate.marshal_load([1, bad, 0, []]) }
    end
  end

  test "marshal_load rejects non-string content" do
    [[1, 2], {}, Object.new, 12_345, nil, :abc].each do |bad|
      assert_raise(TypeError) { Cumo::DFloat.allocate.marshal_load([1, [2], 0, bad]) }
    end
  end

  test "marshal_load rejects a malformed stream" do
    # A user-class stream whose payload Marshal.load hands straight to marshal_load.
    body = Marshal.dump([1, 42, 0, ""]).byteslice(2..)
    name = "Cumo::DFloat"
    stream = "\x04\x08U:#{(name.bytesize + 5).chr}#{name}#{body}".b
    assert_raise(ArgumentError) { Marshal.load(stream) }

    a = Cumo::DFloat[1.5, 2.5]
    assert { Marshal.load(Marshal.dump(a)) == a }

    b = Cumo::RObject[1, :x, nil]
    assert { Marshal.load(Marshal.dump(b)) == b }
  end

  test "indexing by an array does not leak host memory" do
    # The index list was staged in pinned host memory released from a CUDA
    # stream callback, but a callback may not call the CUDA API: cudaFreeHost
    # returned cudaErrorNotPermitted and the buffer was never freed, leaking
    # 8 bytes of page-locked memory per element on every indexing.
    omit "needs /proc/self/status" unless File.readable?("/proc/self/status")
    rss = -> { File.read("/proc/self/status")[/VmRSS:\s+(\d+)/, 1].to_i }

    a = Cumo::DFloat.new(1000).seq
    idx = (0...500).to_a
    assert { a[idx].to_a == (0...500).map(&:to_f) }
    GC.start

    before_rss = rss.call
    before_pool = Cumo::CUDA::MemoryPool.total_bytes
    20_000.times { a[idx] }
    GC.start
    # Device memory the pool holds on to also counts towards RSS, and how much
    # it keeps depends on what ran before, so discount it: the pinned host
    # buffers were never in the pool.
    grew = (rss.call - before_rss) - (Cumo::CUDA::MemoryPool.total_bytes - before_pool) / 1024
    # the leak alone was 20_000 * 500 * 8 bytes = 78 MB
    assert { grew < 40_000 }
  end

  test "a store which raises does not leak its staging buffer" do
    # Storing a Ruby Array stages the values in a host buffer as wide as the
    # destination. m_num_to_data raises for a value which is not a number, and
    # the buffer used to be a plain malloc ndloop knew nothing about, so every
    # failed store leaked all of it.
    omit "needs /proc/self/status" unless File.readable?("/proc/self/status")
    # Address space rather than RSS: the buffer is not zero filled, so a store
    # which fails on the second element only ever touches its first page.
    vm_size = -> { File.read("/proc/self/status")[/VmSize:\s+(\d+)/, 1].to_i }

    n = 1 << 19 # 4 MiB of DFloat
    a = Cumo::DFloat.new(n)
    a.store(0)
    bad = [1, "x"]
    assert_raise(TypeError) { a.store(bad) }
    GC.start

    before = vm_size.call
    100.times do
      a.store(bad)
    rescue TypeError
      nil
    end
    GC.start
    # the leak alone was 100 * 4 MiB = 400 MiB
    assert { vm_size.call - before < 100 * 1024 }
  end

  test "abs over a view" do
    # A complex abs writes half as wide as it reads, so the contiguous kernel
    # is only reachable when the output stride matches the real type.
    z = Cumo::DComplex[[3 + 4i, -8 - 6i, 0 + 0i], [0 - 4i, -5 + 12i, 1 + 0i]]
    assert_equal(Cumo::DFloat[[5, 10, 0], [4, 13, 1]], z.abs)
    assert_equal(Cumo::DFloat[5, 4], z[true, 0].abs)
    assert_equal(Cumo::DFloat[[0, 5, 10], [1, 4, 13]], z[true, [2, 0, 1]].abs)

    a = Cumo::DFloat[[3.5, -2.1, 0.0], [-0.7, -0.9, 1.25]]
    assert_equal(Cumo::DFloat[3.5, 0.7], a[true, 0].abs)
    assert_equal(Cumo::DFloat[[0.0, 3.5, 2.1], [1.25, 0.7, 0.9]], a[true, [2, 0, 1]].abs)

    i = Cumo::Int32[[3, -2, 0], [-7, -9, 4]]
    assert_equal(Cumo::Int32[3, 7], i[true, 0].abs)
    assert_equal(Cumo::Int32[[0, 3, 2], [4, 7, 9]], i[true, [2, 0, 1]].abs)
  end

  test "abs of the minimum integer raises" do
    {
      Cumo::Int8 => -128,
      Cumo::Int16 => -32_768,
      Cumo::Int32 => -2_147_483_648,
      Cumo::Int64 => -9_223_372_036_854_775_808
    }.each do |dtype, min|
      assert_raise(Cumo::NArray::ValueError) { dtype[min, 1].abs }
      # the flag the kernel reports through is shared, so it has to be clear
      # again for the next call
      assert_equal(dtype[1, 2], dtype[-1, 2].abs)
    end
  end

  def cond_unary_expect(meth, val)
    case meth
    when :isnan then val.nan?
    when :isinf then val.infinite?
    when :isposinf then val.infinite? == 1
    when :isneginf then val.infinite? == -1
    when :isfinite then val.finite?
    end
  end

  test "cond_unary over long arrays and views" do
    inf = Float::INFINITY
    n = 200
    specials = { 0 => Float::NAN, 1 => inf, 2 => -inf }
    values = Array.new(n) { |i| specials.fetch(i % 7, i - 100.0) }
    a = Cumo::DFloat.cast(values)
    stepped = (0...n).step(3).to_a
    picked = [5, 0, 199, 64, 63, 32, 31, 100]
    # a strided 2-d view runs the loop once per row, so the result starts at a
    # bit offset which is not a multiple of the bit-digit width
    cols = (0...25).step(2).to_a
    grid = (0...8).flat_map { |r| cols.map { |c| (r * 25) + c } }

    [:isnan, :isinf, :isposinf, :isneginf, :isfinite].each do |meth|
      bits = ->(idxs) { Cumo::Bit.cast(idxs.map { |i| cond_unary_expect(meth, values[i]) ? 1 : 0 }) }
      assert_equal(bits.call((0...n).to_a), a.public_send(meth), meth)
      assert_equal(bits.call(stepped), a[(0...n).step(3)].public_send(meth), meth)
      assert_equal(bits.call(picked), a[picked].public_send(meth), meth)
      actual = a.reshape(8, 25)[true, (0...25).step(2)].public_send(meth)
      assert_equal(bits.call(grid).reshape(8, cols.size), actual, meth)
    end
  end

  test "signbit over a view" do
    values = [1.0, -2.0, 0.0, -0.0, 3.5, -0.25] * 20
    a = Cumo::SFloat.cast(values)
    expected = values.map { |x| x.negative? || (x.zero? && (1 / x).negative?) ? 1 : 0 }
    assert_equal(Cumo::Bit.cast(expected), a.signbit)
    every_other = Cumo::Bit.cast(expected.each_slice(2).map(&:first))
    assert_equal(every_other, a[(0...values.size).step(2)].signbit)
  end

  # NaN never equals itself and -0.0 equals 0.0, so map both to a tag before
  # comparing: the sign of a zero is exactly what modf and frexp have to keep
  def float_tags(ary)
    ary.map do |x|
      if x.nan?
        :nan
      elsif x.zero?
        (1 / x).negative? ? :negative_zero : :zero
      else
        x
      end
    end
  end

  def modf_expect(val)
    return [val, val] if val.nan? || val.zero?

    # modf keeps the sign of the argument in the fraction, zero included
    signed_zero = val.negative? ? -(0.0) : 0.0
    return [signed_zero, val] if val.infinite?

    whole = val.abs.floor.to_f
    whole = -whole if val.negative?
    frac = val - whole
    frac = signed_zero if frac.zero?
    [frac, whole]
  end

  test "modf and frexp over long arrays and views" do
    inf = Float::INFINITY
    specials = { 0 => Float::NAN, 1 => inf, 2 => -inf, 3 => -0.0 }
    values = Array.new(200) { |i| specials.fetch(i % 9, (i - 100) / 8.0) }
    stepped = (0...200).step(3).to_a
    reversed = (0...200).to_a.reverse

    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      a = dtype.cast(values)
      # SFloat rounds on the way in, so the expectation has to start from the
      # stored value rather than the literal
      stored = a.to_a
      cases = [
        [:flat, a, (0...200).to_a],
        [:stepped, a[(0...200).step(3)], stepped],
        [:reversed, a[reversed], reversed]
      ]
      cases.each do |what, view, idxs|
        src = idxs.map { |i| stored[i] }
        expected = src.map { |x| modf_expect(x) }

        frac, whole = view.modf
        assert_equal(float_tags(expected.map(&:first)), float_tags(frac.to_a), "#{dtype} #{what} frac")
        assert_equal(float_tags(expected.map(&:last)), float_tags(whole.to_a), "#{dtype} #{what} whole")

        # C leaves the exponent of the others open, and the C library picks it
        split = src.map { |x| x.finite? ? Math.frexp(x) : [x, 0] }
        mantissa, exponent = dtype::Math.frexp(view)
        assert_kind_of(Cumo::Int32, exponent)
        assert_equal(float_tags(split.map(&:first)), float_tags(mantissa.to_a), "#{dtype} #{what} mantissa")
        assert_equal(split.map(&:last), exponent.to_a, "#{dtype} #{what} exponent")
      end
    end
  end

  def reduction_to_a(val)
    val.is_a?(Numeric) ? [val] : val.to_a
  end

  test "minmax answers the same as min and max" do
    # the kernel fuses the two reductions into one pass over the input, so the
    # pair has to stay identical to running min and max separately
    reductions = [{}, { axis: 0 }, { axis: 1 }, { axis: 1, keepdims: true }]
    dtypes = [Cumo::DFloat, Cumo::SFloat, Cumo::Int32, Cumo::Int64, Cumo::Int8, Cumo::UInt8]
    dtypes.each do |dtype|
      # 3000 elements so the reduction spans more than one block
      a = ((dtype.new(3000).seq * 37) % 251).reshape(30, 100)
      { whole: a, strided: a[true, (0...100).step(7)] }.each do |what, view|
        reductions.each do |opts|
          min, max = view.minmax(**opts)
          assert_equal(reduction_to_a(view.min(**opts)), reduction_to_a(min), "#{dtype} #{what} #{opts}")
          assert_equal(reduction_to_a(view.max(**opts)), reduction_to_a(max), "#{dtype} #{what} #{opts}")
        end
      end
    end

    # the nan-aware pair keeps its own identity, which is the side #372 broke
    tags = ->(val) { float_tags(reduction_to_a(val).flatten) }
    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      a = ((dtype.new(3000).seq * 37) % 251).reshape(30, 100)
      a[5, true] = Float::NAN
      a[true, 11] = Float::INFINITY
      a[17, 3] = -Float::INFINITY
      a[23, true] = Float::INFINITY
      { whole: a, strided: a[true, (0...100).step(7)] }.each do |what, view|
        (reductions + reductions.map { |opts| opts.merge(nan: true) }).each do |opts|
          min, max = view.minmax(**opts)
          assert_equal(tags.(view.min(**opts)), tags.(min), "#{dtype} #{what} #{opts}")
          assert_equal(tags.(view.max(**opts)), tags.(max), "#{dtype} #{what} #{opts}")
        end
      end
    end
  end

  test "minmax over several axes" do
    a = ((Cumo::Int32.new(2 * 3 * 4 * 5).seq * 17) % 61).reshape(2, 3, 4, 5)
    [[0, 2], [1, 3], [0, 1, 2, 3], [3]].each do |axis|
      min, max = a.minmax(axis: axis)
      assert_equal(reduction_to_a(a.min(axis: axis)), reduction_to_a(min), axis.inspect)
      assert_equal(reduction_to_a(a.max(axis: axis)), reduction_to_a(max), axis.inspect)
    end
  end

  test "minmax of an all-NaN reduction is NaN on both sides" do
    # numo answers 0.0 for the max here, which disagrees with its own max.
    # cumo's max returns NaN (PR #219), and minmax now says the same.
    nan = Float::NAN
    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      a = dtype[[1.0, nan, -3.0, 2.0], [nan, nan, nan, nan]]
      min, max = a.minmax(axis: 1)
      assert_equal([-3.0, :nan], float_tags(min.to_a), dtype.to_s)
      assert_equal([2.0, :nan], float_tags(max.to_a), dtype.to_s)
      assert_equal(float_tags(a.max(axis: 1).to_a), float_tags(max.to_a), dtype.to_s)

      # nan: true is still the host loop, and keeps numo's rule of answering
      # NaN as soon as one element is NaN
      min, max = a.minmax(axis: 1, nan: true)
      assert_equal([:nan, :nan], float_tags(min.to_a), dtype.to_s)
      assert_equal([:nan, :nan], float_tags(max.to_a), dtype.to_s)
    end
  end

  test "nan:true reductions answer what the host rules say" do
    # every nan variant is a host loop reading lp->args[0].iter[0], which the
    # indexer path leaves unset, so the flag has to come off once one is chosen
    nan = Float::NAN
    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      a = dtype[[1.0, nan, -3.0], [4.0, -5.0, 2.0]]
      assert_equal([-2.0, 1.0], a.sum(axis: 1, nan: true).to_a, dtype.to_s)
      assert_equal([-3.0, -40.0], a.prod(axis: 1, nan: true).to_a, dtype.to_s)
      assert_equal([:nan, -5.0], float_tags(a.min(axis: 1, nan: true).to_a), dtype.to_s)
      assert_equal([:nan, 4.0], float_tags(a.max(axis: 1, nan: true).to_a), dtype.to_s)
      assert_equal([:nan, 9.0], float_tags(a.ptp(axis: 1, nan: true).to_a), dtype.to_s)
      assert_equal([1, 1], a.argmin(axis: 1, nan: true).to_a, dtype.to_s)
      assert_equal([1, 0], a.argmax(axis: 1, nan: true).to_a, dtype.to_s)
      assert_equal([1, 4], a.min_index(axis: 1, nan: true).to_a, dtype.to_s)
      assert_equal([1, 3], a.max_index(axis: 1, nan: true).to_a, dtype.to_s)

      # a reduction over every axis takes the same path with one output
      assert_equal([-1.0], reduction_to_a(a.sum(nan: true)), dtype.to_s)
      assert_equal([120.0], reduction_to_a(a.prod(nan: true)), dtype.to_s)
      assert_equal([:nan], float_tags(reduction_to_a(a.min(nan: true))), dtype.to_s)
      assert_equal([:nan], float_tags(reduction_to_a(a.max(nan: true))), dtype.to_s)
      assert_equal([1], reduction_to_a(a.argmin(nan: true)), dtype.to_s)

      # and the kernel path is untouched: without nan:true a NaN propagates
      # through sum, while min and max skip it
      assert_equal([:nan, 1.0], float_tags(a.sum(axis: 1).to_a), dtype.to_s)
      assert_equal([-3.0, -5.0], float_tags(a.min(axis: 1).to_a), dtype.to_s)
      assert_equal([1.0, 4.0], float_tags(a.max(axis: 1).to_a), dtype.to_s)
    end
  end

  test "a reduction wide enough to be split across blocks" do
    # a reduction gets one block per output, so a single output is split across
    # a second launch; the answer has to be what one block would have said
    n = (1 << 20) + 7 # not a multiple of the split count, so the tail counts
    a = Cumo::DFloat.new(n).seq
    assert_equal([549_762_629_653.0], reduction_to_a(a.sum))
    assert_equal([0.0], reduction_to_a(a.min))
    assert_equal([n - 1.0], reduction_to_a(a.max))
    assert_equal([n - 1.0], reduction_to_a(a.ptp))
    min, max = a.minmax
    assert_equal([0.0], reduction_to_a(min))
    assert_equal([n - 1.0], reduction_to_a(max))

    # a handful of outputs leaves the grid nearly empty too
    rows = 8
    cols = 300_000
    b = Cumo::Int32.new(rows * cols).seq.reshape(rows, cols)
    assert_equal((0...rows).map { |r| r * cols }, b.min(axis: 1).to_a)
    assert_equal((0...rows).map { |r| ((r + 1) * cols) - 1 }, b.max(axis: 1).to_a)
  end

  test "a split reduction keeps the NaN rules" do
    n = 1 << 20
    a = Cumo::DFloat.new(n).seq
    a[n / 2] = Float::NAN
    assert_equal([:nan], float_tags(reduction_to_a(a.sum)))
    # min and max skip a NaN unless every element is one
    assert_equal([0.0], reduction_to_a(a.min))
    assert_equal([n - 1.0], reduction_to_a(a.max))

    all_nan = Cumo::DFloat.new(n).fill(Float::NAN)
    assert_equal([:nan], float_tags(reduction_to_a(all_nan.min)))
    assert_equal([:nan], float_tags(reduction_to_a(all_nan.max)))
    assert_equal([:nan], float_tags(reduction_to_a(all_nan.ptp)))
    min, max = all_nan.minmax
    assert_equal([:nan], float_tags(reduction_to_a(min)))
    assert_equal([:nan], float_tags(reduction_to_a(max)))
  end

  test "an index reduction takes the earlier of two equal elements" do
    # the reduction folds blocks in an order unrelated to the input, so without
    # a tie-break the answer is whichever thread happened to hold the extremum
    [Cumo::DFloat, Cumo::Int32].each do |dtype|
      a = dtype[1, 0, 0, 2, 2]
      assert_equal([1], reduction_to_a(a.min_index), dtype.to_s)
      assert_equal([3], reduction_to_a(a.max_index), dtype.to_s)
      assert_equal([1], reduction_to_a(a.argmin), dtype.to_s)
      assert_equal([3], reduction_to_a(a.argmax), dtype.to_s)

      # more elements than one block can hold at once, so the tie lands in
      # different threads
      long = dtype.cast(Array.new(2000) { |i| i % 3 })
      assert_equal([0], reduction_to_a(long.min_index), dtype.to_s)
      assert_equal([2], reduction_to_a(long.max_index), dtype.to_s)
      assert_equal([0], reduction_to_a(long.argmin), dtype.to_s)
      assert_equal([2], reduction_to_a(long.argmax), dtype.to_s)

      # min_index counts through the whole array, argmin along the axis
      grid = dtype.cast(Array.new(2048) { |i| i % 3 }).reshape(4, 512)
      assert_equal([0, 513, 1026, 1536], grid.min_index(axis: 1).to_a, dtype.to_s)
      assert_equal([2, 512, 1025, 1538], grid.max_index(axis: 1).to_a, dtype.to_s)
      assert_equal([0, 1, 2, 0], grid.argmin(axis: 1).to_a, dtype.to_s)
      assert_equal([2, 0, 1, 2], grid.argmax(axis: 1).to_a, dtype.to_s)
    end
  end

  test "bit operators over long arrays and views" do
    n = 200
    xs = Array.new(n) { |i| (i % 3).zero? ? 1 : 0 }
    ys = Array.new(n) { |i| (i % 5) < 2 ? 1 : 0 }
    a = Cumo::Bit.cast(xs)
    b = Cumo::Bit.cast(ys)
    picked = Array.new(n) { |i| ((i * 7) + 3) % n }
    # an offset that is not a multiple of the bit-digit width has to shift every
    # word into place, and a strided or indexed view drops to a bit at a time
    views = [
      ["flat", (0...n).to_a, ->(v) { v }],
      ["offset 13", (13...n).to_a, ->(v) { v[13...n] }],
      ["offset 33", (33...n).to_a, ->(v) { v[33...n] }],
      ["step 2", (0...n).step(2).to_a, ->(v) { v[(0...n).step(2)] }],
      ["indexed", picked, ->(v) { v[picked] }],
    ]

    views.each do |label, idxs, slice|
      va = slice.call(a)
      vb = slice.call(b)
      assert_equal(Cumo::Bit.cast(idxs.map { |i| 1 - xs[i] }), ~va, label)
      [:&, :|, :^].each do |op|
        want = Cumo::Bit.cast(idxs.map { |i| xs[i].public_send(op, ys[i]) })
        assert_equal(want, va.public_send(op, vb), "#{label} #{op}")
      end
    end

    # a strided 2-d view runs the loop once per row, so each row starts at a
    # different bit offset
    cols = (0...25).step(2).to_a
    grid = (0...8).flat_map { |r| cols.map { |c| (r * 25) + c } }
    ga = a.reshape(8, 25)[true, (0...25).step(2)]
    gb = b.reshape(8, 25)[true, (0...25).step(2)]
    assert_equal(Cumo::Bit.cast(grid.map { |i| 1 - xs[i] }).reshape(8, cols.size), ~ga)
    [:&, :|, :^].each do |op|
      want = Cumo::Bit.cast(grid.map { |i| xs[i].public_send(op, ys[i]) }).reshape(8, cols.size)
      assert_equal(want, ga.public_send(op, gb), op.to_s)
    end
  end

  test "a bit operator in place leaves the bits outside the view alone" do
    n = 200
    xs = Array.new(n) { |i| (i % 3).zero? ? 1 : 0 }
    ys = Array.new(n) { |i| (i % 5) < 2 ? 1 : 0 }
    # the view starts and ends inside a word it shares with elements it must not
    # touch
    view = (10...100)

    a = Cumo::Bit.cast(xs)
    a[view].inplace & Cumo::Bit.cast(ys[view])
    want = xs.each_with_index.map { |x, i| view.cover?(i) ? (x & ys[i]) : x }
    assert_equal(Cumo::Bit.cast(want), a)

    a = Cumo::Bit.cast(xs)
    a[view].inplace.~
    want = xs.each_with_index.map { |x, i| view.cover?(i) ? (1 - x) : x }
    assert_equal(Cumo::Bit.cast(want), a)
  end
  test "a bit view with a negative step reads the elements below its first one" do
    # the view starts at the last element, so every element after it sits in a
    # lower word than the one the loop starts in
    [8, 32, 33, 64, 65, 200].each do |n|
      xs = Array.new(n) { |i| (i % 3).zero? ? 1 : 0 }
      a = Cumo::Bit.cast(xs)
      rev = a[(n - 1).step(0, -1)]
      assert_equal(xs.reverse, rev.to_a, "n=#{n}")
      assert_equal(Cumo::Bit.cast(xs.reverse.map { |x| 1 - x }), ~rev, "n=#{n}")
      ones = xs.reverse.each_index.select { |i| xs.reverse[i] == 1 }
      assert_equal(ones, rev.where.to_a, "n=#{n}")
      assert_equal(false, rev.all?, "n=#{n}")
      assert_equal(true, rev.any?, "n=#{n}")
      assert_equal(xs.count(1), rev.count_true.to_i, "n=#{n}")

      # and as the destination of a store
      dst = Cumo::Bit.zeros(n)
      dst[(n - 1).step(0, -1)].store(a)
      assert_equal(Cumo::Bit.cast(xs.reverse), dst, "n=#{n}")
    end
  end

  test "a bit reduction along an axis of a reversed 2-d view" do
    rows = 7
    cols = 33
    xs = Array.new(rows * cols) { |i| (i % 3).zero? ? 1 : 0 }
    a = Cumo::Bit.cast(xs).reshape(rows, cols)
    rev = a[true, (cols - 1).step(0, -1)]
    grid = (0...rows).map { |r| (0...cols).map { |c| xs[(r * cols) + (cols - 1 - c)] } }
    assert_equal(grid, rev.to_a)
    assert_equal(Cumo::Bit.cast(grid.map { |row| row.all? { |x| x == 1 } ? 1 : 0 }),
                 rev.all?(axis: 1))
    assert_equal(Cumo::Bit.cast(grid.transpose.map { |col| col.any? { |x| x == 1 } ? 1 : 0 }),
                 rev.any?(axis: 0))
  end

  test "bit reductions over long arrays and views" do
    # long enough that the reduction runs on the device, and not a multiple of
    # the bit-digit width so the words at either end are only partly in the view
    n = 20_000
    base = Array.new(n) { 1 }
    picked = Array.new(n) { |i| ((i * 7) + 3) % n }
    views = [
      ["flat", (0...n).to_a, ->(v) { v }],
      ["offset 13", (13...n).to_a, ->(v) { v[13...n] }],
      ["offset 32", (32...n).to_a, ->(v) { v[32...n] }],
      ["step 2", (0...n).step(2).to_a, ->(v) { v[(0...n).step(2)] }],
      ["indexed", picked, ->(v) { v[picked] }],
    ]

    # the deciding element at the start, in the middle, at the end, and nowhere
    [nil, 0, n / 2, n - 1].each do |zero_at|
      xs = base.dup
      xs[zero_at] = 0 if zero_at
      a = Cumo::Bit.cast(xs)
      b = ~a
      views.each do |label, idxs, slice|
        want_all = idxs.all? { |i| xs[i] == 1 }
        lbl = "#{label} zero_at=#{zero_at.inspect}"
        assert_equal(want_all, slice.call(a).all?, lbl)
        assert_equal(!want_all, slice.call(b).any?, lbl)
        assert_equal(want_all, slice.call(b).none?, lbl)
      end
    end
  end

  test "bit reductions along an axis" do
    rows = 6
    cols = 20_000
    xs = Array.new(rows * cols) { |i| (i % 20_001).zero? ? 0 : 1 }
    a = Cumo::Bit.cast(xs).reshape(rows, cols)
    grid = (0...rows).map { |r| xs[r * cols, cols] }

    assert_equal(Cumo::Bit.cast(grid.map { |row| row.all? { |x| x == 1 } ? 1 : 0 }),
                 a.all?(axis: 1))
    assert_equal(Cumo::Bit.cast(grid.map { |row| row.any? { |x| x == 1 } ? 1 : 0 }),
                 a.any?(axis: 1))
    assert_equal(Cumo::Bit.cast(grid.transpose.map { |col| col.all? { |x| x == 1 } ? 1 : 0 }),
                 a.all?(axis: 0))
    assert_equal(Cumo::Bit.cast(grid.map { |row| row.all? { |x| x == 1 } ? 1 : 0 }).reshape(rows, 1),
                 a.all?(axis: 1, keepdims: true))

    # a strided view starts each row at a different bit offset
    sel = (0...cols).step(2).to_a
    v = a[true, (0...cols).step(2)]
    want = grid.map { |row| sel.map { |c| row[c] } }
    assert_equal(Cumo::Bit.cast(want.map { |row| row.all? { |x| x == 1 } ? 1 : 0 }),
                 v.all?(axis: 1))
    assert_equal(Cumo::Bit.cast(want.map { |row| row.none? { |x| x == 1 } ? 1 : 0 }),
                 (~v).all?(axis: 1))
  end

  test "bit where and where2 over long arrays and views" do
    n = 20_000
    xs = Array.new(n) { |i| ((i * 2_654_435_761) >> 11) & 1 }
    picked = Array.new(n) { |i| ((i * 7) + 3) % n }
    views = [
      ["flat", (0...n).to_a, ->(v) { v }],
      ["offset 13", (13...n).to_a, ->(v) { v[13...n] }],
      ["step 2", (0...n).step(2).to_a, ->(v) { v[(0...n).step(2)] }],
      ["reversed", (n - 1).downto(0).to_a, ->(v) { v[(n - 1).step(0, -1)] }],
      ["indexed", picked, ->(v) { v[picked] }],
    ]

    a = Cumo::Bit.cast(xs)
    views.each do |label, idxs, slice|
      seq = idxs.map { |i| xs[i] }
      want_one = seq.each_index.select { |i| seq[i] == 1 }
      want_zero = seq.each_index.select { |i| seq[i] == 0 }
      v = slice.call(a)
      assert_equal(want_one, v.where.to_a, label)
      w1, w0 = v.where2
      assert_equal(want_one, w1.to_a, label)
      assert_equal(want_zero, w0.to_a, label)
    end
  end

  test "bit where along the rows of a 2-d view" do
    rows = 4
    cols = 20_000
    xs = Array.new(rows * cols) { |i| ((i * 40_503) >> 7) & 1 }
    a = Cumo::Bit.cast(xs).reshape(rows, cols)

    # each row is long enough to run on the device, and the view drops a
    # column at either end so the rows stay separate calls
    v = a[true, 1..-2]
    seq = (0...rows).flat_map { |r| xs[r * cols + 1, cols - 2] }
    assert_equal(seq.each_index.select { |i| seq[i] == 1 }, v.where.to_a)
    w1, w0 = v.where2
    assert_equal(seq.each_index.select { |i| seq[i] == 1 }, w1.to_a)
    assert_equal(seq.each_index.select { |i| seq[i] == 0 }, w0.to_a)
  end

  test "a bit count over more than 2**32 bits" do
    # in the window where a grid-stride step of blockDim * gridDim wraps past
    # an unsigned int, an uncapped grid loops forever
    omit_unless_room(2)
    n = 1 << 32
    a = Cumo::Bit.new(n).fill(0)
    ones = [0, n / 2, n - 1]
    ones.each { |i| a[i] = 1 }
    assert_equal(ones.size, a.count_true.to_i)
  end

  test "bincount counts in UInt64 once a row holds more than 2**32 - 1 elements" do
    # it chose the count width by the number of bins alone, so one bin that
    # held every element of a long row wrapped around in UInt32
    omit_unless_room(14)
    a = Cumo::UInt8.zeros((2**32) + 1)
    [[a[0...((2**32) - 1)], Cumo::UInt32, (2**32) - 1], [a, Cumo::UInt64, (2**32) + 1]].each do |x, klass, count|
      r = x.bincount
      assert_equal(klass, r.class, "#{x.size} elements")
      assert_equal([count], r.to_a, "#{x.size} elements")
    end

    # the width follows a row, not the whole array
    rows = a[0...(2**32)].reshape(2, 2**31).bincount
    assert_equal(Cumo::UInt32, rows.class)
    assert_equal([[2**31], [2**31]], rows.to_a)

    # a signed class sizes the output from minmax instead of max
    s = Cumo::Int8.zeros((2**32) + 1)
    assert_equal(Cumo::UInt64, s.bincount.class)
    assert_equal([(2**32) + 1], s.bincount.to_a)
  end

  test "max_index and argmax switch to Int64 once a position no longer fits an Int32" do
    # they answered in Int32 up to 2**32 elements, where a position past 2**31
    # came back negative
    omit_unless_room(5)
    [[2**31, Cumo::Int32], [2**31 + 1, Cumo::Int64]].each do |n, klass|
      a = Cumo::Int8.zeros(n)
      a[n - 1] = 1
      %i[max_index argmax].each do |m|
        assert_equal(klass, a.send(m).class, "#{m} over #{n}")
        assert_equal(n - 1, a.send(m).to_a[0], "#{m} over #{n}")
      end
      a[n - 1] = -1
      %i[min_index argmin].each do |m|
        assert_equal(klass, a.send(m).class, "#{m} over #{n}")
        assert_equal(n - 1, a.send(m).to_a[0], "#{m} over #{n}")
      end
    end
  end

  test "a non-contiguous view of more than 2**32 elements" do
    # below 2**32 elements the flat index is split into per-dimension indices
    # in 32 bits, and this shape is the first one past that. The transpose is
    # what keeps the kernel from walking the array as one contiguous run.
    omit_unless_room(6)
    cols = (1 << 31) + 512
    a = Cumo::UInt8.new(2, cols).fill(0)
    a[1, true] = 2
    a.transpose.inplace + 1
    assert_equal(4 * cols, a.sum.to_i)
    assert_equal([1, 3], [a[0, 0].to_i, a[1, 0].to_i])
    assert_equal([1, 3], [a[0, cols - 1].to_i, a[1, cols - 1].to_i])
    assert_equal([1, 3], [a[0, cols / 2 + 1].to_i, a[1, cols / 2].to_i])
  end

  test "a range subscript longer than 2**31" do
    omit_unless_room(4)
    cols = (1 << 31) + 512
    a = Cumo::UInt8.new(1, cols).fill(0)
    a[0, 0] = 7
    a[0, (1 << 31) - 1] = 9
    a[0, cols - 1] = 5

    v = a[true, 0...(1 << 31)]
    assert_equal([1, 1 << 31], v.shape)
    assert_equal([7, 9], [v[0, 0].to_i, v[0, (1 << 31) - 1].to_i])
    assert_equal(16, v.sum.to_i)
    assert_equal([1, (1 << 31) - 1], a[true, 0...((1 << 31) - 1)].shape)
    assert_equal([[1, 512], 5], [a[true, (1 << 31)...cols].shape, a[true, (1 << 31)...cols].sum.to_i])
    # a range that runs backwards still names nothing
    assert_equal([1, 0], a[true, ((1 << 31) + 1)..(1 << 31)].shape)
  end

  test "a copy of a reversed view keeps every element for each element size" do
    even = ->(a) { a.values_at(*(0...a.size).step(2)) }
    [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::DFloat, Cumo::DComplex].each do |t|
      x3 = t.new(4, 6, 5).seq
      x4 = t.new(4, 4, 4, 5).seq
      if t == Cumo::DComplex
        x3 += x3 * Complex(0, 1)
        x4 += x4 * Complex(0, 1)
      end
      v3 = x3[(0..).step(2), (0..).step(2), true].reverse(2)
      v4 = x4[(0..).step(2), (0..).step(2), (0..).step(2), true].reverse(3)
      assert_equal(even.(x3.to_a).map { |a| even.(a).map(&:reverse) }, v3.copy.to_a, t.name)
      assert_equal(even.(x4.to_a).map { |a| even.(a).map { |b| even.(b).map(&:reverse) } }, v4.copy.to_a, t.name)
      assert_equal([x3.to_a[1][2][3]], x3[1, 2, 3].copy.to_a, t.name)
    end
  end

  test "a view of a few elements whose far end sits at or past 2**31 bytes" do
    omit_unless_room(5)
    s = (1 << 31) - 4
    a = Cumo::UInt8.new(2, s).fill(0)
    a[true, 0...4].inplace + 1
    a[true, 0...5].inplace + 1
    assert_equal([[2, 2, 2, 2, 1]] * 2, a[true, 0...5].to_a)
    b = Cumo::UInt8.zeros(2, 5)
    b.inplace + a[true, 0...5]
    assert_equal([[2, 2, 2, 2, 1]] * 2, b.to_a)
    a[true, 0...5].reverse(0).store(Cumo::Int32[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    assert_equal([[6, 7, 8, 9, 10], [1, 2, 3, 4, 5]], a[true, 0...5].to_a)
    assert_equal([[6, 7, 8, 9, 10], [1, 2, 3, 4, 5]], a[true, 0...5].copy.to_a)
    assert_equal([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], a[true, 0...5].reverse(0).copy.to_a)
    assert_equal(55, a.sum.to_i)
  end

  # cumsum and cumprod had no tests at all before the scan was moved to the device
  def running(values)
    acc = nil
    values.map { |x| acc = acc.nil? ? x : yield(acc, x) }
  end

  # nan: true takes a nan as the number that changes nothing, as sum and prod do
  def running_skip_nan(values, identity, &)
    running(values.map { |x| x.nan? ? identity : x }, &)
  end

  def nan_eq(got, want)
    got.size == want.size &&
      got.each_index.all? { |i| (got[i].nan? && want[i].nan?) || got[i] == want[i] }
  end

  test "cumsum and cumprod over long arrays and views" do
    # long enough that the scan runs on the device, with values that keep every
    # partial result exactly representable, so the answer cannot depend on the
    # order a parallel scan associates in
    n = 20_000
    adds = Array.new(n) { |i| (i % 3) + 1 }
    muls = Array.new(n) { |i| i % 4 < 2 ? 2 : 0.5 }
    views = [
      ["flat", (0...n).to_a, ->(v) { v }],
      ["offset 13", (13...n).to_a, ->(v) { v[13...n] }],
      ["step 2", (0...n).step(2).to_a, ->(v) { v[(0...n).step(2)] }],
      ["reversed", (n - 1).downto(0).to_a, ->(v) { v[(n - 1).step(0, -1)] }],
    ]

    [Cumo::Int32, Cumo::DFloat, Cumo::SFloat].each do |klass|
      a = klass.cast(adds)
      views.each do |label, idxs, slice|
        want = running(idxs.map { |i| adds[i] }) { |x, y| x + y }
        assert_equal(want, slice.call(a).cumsum.to_a, "#{klass} cumsum #{label}")
      end
    end

    [Cumo::DFloat, Cumo::SFloat].each do |klass|
      a = klass.cast(muls)
      views.each do |label, idxs, slice|
        want = running(idxs.map { |i| muls[i] }) { |x, y| x * y }
        assert_equal(want, slice.call(a).cumprod.to_a, "#{klass} cumprod #{label}")
      end
    end
  end

  test "inplace cumsum and cumprod write into the array and the views of it" do
    views = {
      "whole" => ->(a) { a },
      "step 2" => ->(a) { a[true, (0..).step(2)] },
      "reversed" => ->(a) { a[true, (-1..0).step(-1)] },
      "transposed" => ->(a) { a.transpose },
      "index" => ->(a) { a[Cumo::Int32[2, 0, 1], true] }
    }
    [Cumo::Int32, Cumo::SFloat, Cumo::DFloat, Cumo::DComplex, Cumo::HFloat, Cumo::BFloat].each do |klass|
      views.each do |label, view|
        %i[cumsum cumprod].each do |m|
          [{}, { axis: 0 }, { axis: 1 }].each do |kw|
            a = klass.cast((Cumo::Int32.new(3, 6).seq % 3) + 1)
            assert_inplace_scan(a, view, m, kw, "#{klass} #{label}")
          end
        end
      end
    end
    nan = Cumo::DFloat[[1, Float::NAN, 2, 2, 1, Float::NAN], [3, 2, Float::NAN, 1, 2, 1], [Float::NAN, 1, 2, 3, 1, 2]]
    views.each do |label, view|
      %i[cumsum cumprod].each do |m|
        [{ nan: true }, { axis: 0, nan: true }, { axis: 1, nan: true }].each do |kw|
          assert_inplace_scan(nan.dup, view, m, kw, "DFloat with NaN #{label}")
        end
      end
    end
  end

  test "inplace cumsum and cumprod write into views of a 3-dimensional array" do
    views = {
      "transposed (0, 2, 1)" => ->(a) { a.transpose(0, 2, 1) },
      "transposed (2, 0, 1)" => ->(a) { a.transpose(2, 0, 1) },
      "middle step 2" => ->(a) { a[true, (0..).step(2), true] },
      "index" => ->(a) { a[Cumo::Int32[1, 0], true, true] }
    }
    views.each do |label, view|
      %i[cumsum cumprod].each do |m|
        [{}, { axis: 1 }, { axis: [0, 1] }, { axis: [1, 2] }].each do |kw|
          a = Cumo::DFloat.cast((Cumo::Int32.new(2, 4, 3).seq % 3) + 1)
          assert_inplace_scan(a, view, m, kw, label)
        end
      end
    end
  end

  def assert_inplace_scan(a, view, method, kw, label)
    want = a.dup
    view.call(want)[] = view.call(a).dup.public_send(method, **kw)
    view.call(a).inplace.public_send(method, **kw)
    nan = ->(x) { x.respond_to?(:nan?) && x.nan? ? :nan : x }
    assert_equal(want.to_a.flatten.map(&nan), a.to_a.flatten.map(&nan), "#{label} #{method} #{kw}")
  end

  # cuBLAS reads gemm's alpha and beta in the compute type, so for the complex
  # types they are complex. A real-valued Complex(3) cannot tell that apart
  # from a scalar read as a float; an imaginary part can.
  test "gemm takes a complex alpha and beta for the complex types" do
    [Cumo::SComplex, Cumo::DComplex].each do |dtype|
      a = dtype[[1, 2], [3, 4]] + dtype[[1, 0], [0, 1]] * Complex(0, 1)
      b = dtype[[2, 0], [1, 1]]
      c0 = dtype[[1, 1], [1, 1]]
      alpha = Complex(2, 1)
      beta = Complex(0, 3)
      aa = a.to_a.map { |row| row.map { |x| Complex(x) } }
      bb = b.to_a
      cc = c0.to_a
      want = (0..1).map { |i| (0..1).map { |j| alpha * (0..1).sum { |k| aa[i][k] * bb[k][j] } + beta * Complex(cc[i][j]) } }
      got = a.gemm(b, c0, alpha: alpha, beta: beta).to_a
      assert_equal(want, got, dtype.to_s)
    end
  end

  # A TF32 answer is about 1e-4 from the truth where a single precision one
  # is within 1e-6. The reference does not go through cuBLAS.
  GEMM_TF32_ERROR = <<~'RUBY'
    require "cumo/narray"
    n = 512
    a = Cumo::DFloat.new(n, n).rand(-1, 1)
    b = Cumo::DFloat.new(n, n).rand(-1, 1)
    ref = Cumo::DComplex.cast(a[true, true, :new].mulsum(b[:new, true, true], axis: 1))
    puts [Cumo::SFloat, Cumo::SComplex, Cumo::DFloat].map { |dt|
      c = Cumo::DComplex.cast(dt.cast(a).gemm(dt.cast(b)))
      "#{dt.name.split('::').last}=#{(c - ref).abs.max.to_f / ref.abs.max.to_f}"
    }.join(" ")
  RUBY

  # NVIDIA_TF32_OVERRIDE=0 in the developer's shell would keep cuBLAS off the
  # tensor cores whatever the flag says.
  def gemm_errors(allow_tf32)
    env = { "CUMO_ALLOW_TF32" => (allow_tf32 ? "1" : nil), "NVIDIA_TF32_OVERRIDE" => nil }
    out = run_child(GEMM_TF32_ERROR, env: env)
    out.scan(/(\w+)=(\S+)/).to_h { |k, v| [k, Float(v)] }
  end

  test "gemm keeps single precision unless CUMO_ALLOW_TF32 puts it on the tensor cores" do
    off = gemm_errors(false)
    assert_operator off["SFloat"], :<, 1e-5
    assert_operator off["SComplex"], :<, 1e-5
    assert_operator off["DFloat"], :<, 1e-12

    omit("tensor cores with TF32 start at compute capability 8.0") if Cumo::CUDA::Device.new.compute_capability.to_i < 80
    on = gemm_errors(true)
    assert_operator on["SFloat"], :>, 1e-4
    assert_operator on["SFloat"], :<, 1e-2
    assert_operator on["SComplex"], :>, 1e-4
    assert_operator on["SComplex"], :<, 1e-2
    assert_operator on["DFloat"], :<, 1e-12
  end

  # ndloop zeroed every dimension of an empty loop, so (0, 3) came back (0, 0)
  # from anything that went through it, while a view kept the shape.
  test "an empty array keeps its shape through ndloop" do
    [Cumo::Int32, Cumo::DFloat, Cumo::Bit].each do |dtype|
      [[0, 3], [3, 0], [2, 0, 3], [0, 0], [0, 3, 4]].each do |shape|
        a = dtype.new(*shape)
        label = "#{dtype} #{shape.inspect}"
        assert_equal(shape, a.copy.shape, "#{label} copy")
        assert_equal(shape, a.eq(a).shape, "#{label} eq")
        assert_equal(shape.reverse, a.transpose.copy.shape, "#{label} transpose copy")
        assert_equal(shape, Cumo::DFloat.cast(a).shape, "#{label} cast")
        assert_equal(shape, (a + 1).shape, "#{label} plus") unless dtype == Cumo::Bit
      end
    end
  end

  test "an empty array can be reversed along any axis" do
    [Cumo::Int32, Cumo::DFloat, Cumo::Bit].each do |dtype|
      [[0], [0, 3], [3, 0], [2, 0, 3]].each do |shape|
        a = dtype.new(*shape)
        label = "#{dtype} #{shape.inspect}"
        [[], *(0...shape.size).map { |i| [i] }].each do |axes|
          r = a.reverse(*axes)
          assert_equal(shape, r.shape, "#{label} reverse(#{axes.join(',')})")
          assert_equal(shape, r.reverse(*axes).shape, "#{label} reverse twice")
          assert_equal(shape, r.copy.shape, "#{label} reverse copy")
        end
        assert_raise(Cumo::NArray::DimensionError, label) { a.reverse(shape.size) }
      end
    end
    w = Cumo::DFloat.new(3, 4).seq[[2, 0, 1], true][true, 2...2]
    assert_equal([3, 0], w.reverse(0).shape)
    assert_equal([3, 0], w.reverse(1).shape)
    assert_equal([3, 0], w.reverse.copy.shape)
  end

  test "reverse takes axis: and no other keyword" do
    a = Cumo::DFloat.new(2, 3).seq
    assert_equal([[2, 1, 0], [5, 4, 3]], a.reverse(axis: 1).to_a)
    assert_equal([[5, 4, 3], [2, 1, 0]], a.reverse(axis: [0, 1]).to_a)
    assert_raise(ArgumentError) { a.reverse(0, axis: 1) }
    %i[keepdims nan].each do |kw|
      assert_raise(ArgumentError, kw.to_s) { a.reverse(1, kw => true) }
      assert_raise(ArgumentError, kw.to_s) { a.reverse(kw => false) }
    end
  end

  test "sort, sort_index, cumsum and cumprod take no keepdims:" do
    [Cumo::DFloat, Cumo::Int32].each do |dtype|
      a = dtype[[3, 1, 2], [6, 5, 4]]
      %i[sort sort_index cumsum cumprod].each do |m|
        label = "#{dtype} #{m}"
        assert_raise(ArgumentError, label) { a.send(m, keepdims: true) }
        assert_raise(ArgumentError, label) { a.send(m, axis: 1, keepdims: false) }
        assert_equal(a.send(m, axis: 1).to_a, a.send(m, axis: [1]).to_a, label)
        assert_equal(a.send(m, axis: 1).to_a, a.send(m, axis: 1, nan: true).to_a, "#{label} nan:")
      end
    end
    z = Cumo::DFloat[1, 2, 3].sum
    assert_raise(ArgumentError) { z.sort_index(keepdims: true) }
    assert_raise(ArgumentError) { z.sort(keepdims: true) }
  end

  test "an empty array can be sorted and scanned along any axis" do
    [Cumo::DFloat, Cumo::Int32].each do |dtype|
      [[0], [0, 3], [3, 0], [2, 0, 3]].each do |shape|
        a = dtype.new(*shape)
        label = "#{dtype} #{shape.inspect}"
        [nil, *(0...shape.size)].each do |axis|
          kw = axis.nil? ? {} : {axis: axis}
          %i[sort sort_index cumsum cumprod].each do |m|
            assert_equal(shape, a.send(m, **kw).shape, "#{label} #{m} #{kw}")
          end
        end
        assert_equal(shape, a.inplace.sort.shape, "#{label} inplace sort")
        assert_equal(Cumo::Int32, a.sort_index.class, "#{label} sort_index")
        %i[sort sort_index cumsum cumprod].each do |m|
          assert_raise(Cumo::NArray::DimensionError, "#{label} #{m}") { a.send(m, axis: shape.size) }
        end
      end
    end
    idx_view = Cumo::DFloat.new(3, 4).seq[[2, 0, 1], true][true, 2...2]
    [idx_view, Cumo::DFloat.new(0, 3).reverse(1)].each do |v|
      [nil, 0, 1].each do |axis|
        kw = axis.nil? ? {} : {axis: axis}
        %i[sort sort_index cumsum cumprod].each do |m|
          assert_equal(v.shape, v.send(m, **kw).shape, "#{v.shape} view #{m} #{kw}")
        end
      end
    end
    assert_equal([0, 3], Cumo::DFloat.new(0, 3).sort(nan: true).shape)
    assert_equal([0, 3], Cumo::DFloat.new(0, 3).cumsum(nan: true).shape)
    assert_equal([0, 3], Cumo::RObject.new(0, 3).cumsum(axis: 1).shape)
    assert_raise(Cumo::NArray::DimensionError) { Cumo::RObject.new(0, 3).cumsum(axis: 2) }
    e = assert_raise(Cumo::NArray::ShapeError) { Cumo::DFloat.zeros(3, 0).percentile(50) }
    assert_equal("cannot reduce empty NArray", e.message)
  end

  test "reversing an empty array leaves the view at its base" do
    out = run_child(<<~RUBY)
      require "cumo/narray"
      [Cumo::DFloat.new(0, 3).reverse(1), Cumo::DFloat.new(3, 0).reverse(0),
       Cumo::DFloat.new(0, 3).reverse(0).reverse(1)].each(&:debug_info)
    RUBY
    assert_equal([0, 0, 0], out.scan(/offset = (\d+)/).flatten.map(&:to_i))
  end

  test "an empty array can be indexed" do
    [Cumo::DFloat, Cumo::Int32, Cumo::Bit].each do |dtype|
      a = dtype.zeros(0, 3)
      {
        [true, true] => [0, 3], [true] => [0], [0...0, true] => [0, 3], [0..-1, true] => [0, 3],
        [true, 1] => [0], [true, -1] => [0], [true, 0...2] => [0, 2], [[], true] => [0, 3],
        [true, [0, 2]] => [0, 2], [Cumo::Int32[], true] => [0, 3], [:new, true, true] => [1, 0, 3],
        [false, 1] => [0], [(0..).step(2), true] => [0, 3], [:reverse, true] => [0, 3]
      }.each do |idx, shape|
        assert_equal(shape, a[*idx].shape, "#{dtype} #{idx.inspect}")
      end
      assert_equal([0, 1], a.slice(true, 1).shape, dtype.to_s)
      assert_equal([0], a.at([], []).shape, dtype.to_s)
      assert_equal([0], a[true, [0, 2]][true, 1].shape, dtype.to_s)
      a[true, true] = 1
      a[true, 1] = dtype.zeros(0)
      a[[], true] = 1
      assert_equal([0, 3], a.shape, dtype.to_s)
      assert_raise(IndexError, dtype.to_s) { a[0] }
      assert_raise(RangeError, dtype.to_s) { a[0, true] }
      assert_raise(RangeError, dtype.to_s) { a[1..2, true] }
      assert_raise(Cumo::NArray::ShapeError, dtype.to_s) { a.at([], [0]) }

      b = dtype.zeros(3, 0)
      assert_equal([0], b[1, true].shape, dtype.to_s)
      assert_equal([2, 0], b[[0, 2], true].shape, dtype.to_s)
      assert_equal([2, 0], b[1..2, true].shape, dtype.to_s)
      c = dtype.zeros(2, 0, 3)
      assert_equal([0, 3], c[0, true, true].shape, dtype.to_s)
      assert_equal([2, 0], c[true, true, 1].shape, dtype.to_s)
      assert_equal([0, 2], c[1, true, 0...2].shape, dtype.to_s)
    end
    x = Cumo::DFloat.zeros(0, 3)
    assert_equal([0], x[x > 0].shape)
    x[x > 0] = 1
    assert_equal([0, 2], x.reverse(1)[true, [0, 2]].shape)
    assert_equal([0], Cumo::DFloat.new(2, 3).seq.at([], []).shape)
    w = Cumo::DFloat.new(3, 4).seq[[2, 0], true]
    assert_equal([0], w.at([], []).shape)
    assert_equal([10.0, 0.0], w.at([0, 1], [2, 0]).to_a)
    assert_raise(Cumo::NArray::ShapeError) { w.at([], [0]) }
  end

  test "an empty range selects nothing wherever it may start" do
    a = Cumo::DFloat.new(2, 3).seq
    [0...0, 1...1, 2...2, 2.., 2..1, -1...-1].each do |r|
      assert_equal([0, 3], a[r, true].shape, r.inspect)
    end
    [3...3, 3.., -3..-1].each do |r|
      assert_raise(RangeError, r.inspect) { a[r, true] }
    end
    a[2...2, true] = 9
    assert_equal([[0, 1, 2], [3, 4, 5]], a.to_a)
    v = Cumo::DFloat.new(5).seq
    assert_equal([], v[(1..0).step(2)].to_a)
    assert_equal([], v[(3...3).step(2)].to_a)
    assert_equal([0, 2, 4], v[(0..).step(2)].to_a)
    assert_equal([1, 3], v[(1..3).step(2)].to_a)
    assert_equal([], v[(3...3).step(-1)].to_a)
    assert_equal([], v[(0...0).step(-1)].to_a)
    assert_equal([4, 3, 2], v[(4...1).step(-1)].to_a)
    assert_equal([3, 2, 1, 0], v[(3..).step(-1)].to_a)
    assert_equal([4, 3, 2, 1, 0], v[(-1..).step(-1)].to_a)
    assert_equal([], v[0...-6].to_a)
    assert_equal([], v[(4...5).step(-1)].to_a)
    e = assert_raise(RangeError) { v[(5...5).step(-1)] }
    assert_match(/step\(-1\)/, e.message)
    assert_raise(RangeError) { v[0..-100] }
    assert_equal([0], Cumo::DFloat.zeros(0)[(-1..).step(-1)].shape)
    assert_raise(RangeError) { Cumo::DFloat.zeros(0)[(0..).step(-1)] }
  end

  test "an Enumerator subscript takes its step" do
    v = Cumo::DFloat.new(5).seq
    assert_equal([0, 2, 4], v[(0..4).enum_for(:step, 2)].to_a)
    assert_equal([4, 3, 2, 1, 0], v[(4..0).enum_for(:step, -1)].to_a)
    assert_equal([4, 2, 0], v[(4..).enum_for(:step, -2)].to_a)
    assert_equal([1, 3], v.at((1..4).enum_for(:step, 2)).to_a)
    assert_equal([[1, 3], [5, 7]], Cumo::DFloat.new(2, 4).seq[true, (1..).enum_for(:step, 2)].to_a)
    assert_equal([1, 2, 3], v[(1..3).each].to_a)
    assert_raise(ArgumentError) { v[(0..4).enum_for(:step, 0)] }
    assert_raise(ArgumentError) { v[(0..4).enum_for(:step, 2.0)] }
  end

  test "a beginless range starts at the end the step leaves from" do
    v = Cumo::DFloat.new(5).seq
    assert_equal([0, 1, 2, 3], v[..3].to_a)
    assert_equal([0, 1, 2], v[...3].to_a)
    assert_equal([0, 2], v[(..3).step(2)].to_a)
    assert_equal([4, 3], v[(..3) % -1].to_a)
    assert_equal([4], v[(...3) % -1].to_a)
    assert_equal([0, 1], v.at(..1).to_a)
    assert_equal([[0, 1], [2, 3]], Cumo::DFloat.new(3, 2).seq[..1, true].to_a)
    w = v.dup
    w[..1] = 9
    assert_equal([9, 9, 2, 3, 4], w.to_a)
    assert_equal([0], Cumo::DFloat.zeros(0)[..-1].shape)
  end

  test "an empty view sits at its base" do
    out = run_child(<<~RUBY)
      require "cumo/narray"
      a = Cumo::DFloat.new(3, 4).seq
      e = Cumo::DFloat.new(0, 3)
      [a[true, 4...4], a[3.., true], a[true, 4..], e[:reverse, true], e[true, :reverse], e[true, 2],
       e.slice(true, 2), e[true, 1..2], Cumo::DFloat.new(2, 0, 3)[1, true, 2],
       e.reverse(1)[true, [0, 2]], e.reverse(1)[true, 1]].each(&:debug_info)
    RUBY
    assert_equal([0] * 11, out.scan(/offset = (\d+)/).flatten.map(&:to_i))
  end

  test "debug_info prints an index view of no rows" do
    out = run_child(<<~RUBY)
      require "cumo/narray"
      v = Cumo::Int32.new(4, 3).seq[[2, 0, 1], true]
      [v, v[1...1, true], v[[], true], v[[], true].reverse(0), v[[], true].transpose].each(&:debug_info)
    RUBY
    want = ["index[0]=[ 24 0 12 ]", *["index[0]=[ ]"] * 3, "index[1]=[ ]"]
    assert_equal(want, out.scan(/index\[\d\]=\[.*?\]/))
  end

  # The zeroing also kept every host loop off an empty buffer. What reads one
  # now is a segmentation fault, so a child takes these; to_a nests the way
  # numpy's tolist does.
  test "an empty array is left alone by every host loop" do
    script = <<~'RUBY'
      require "cumo/narray"
      out = []
      [[0, 3], [2, 0, 3], [3, 0], [0], [0, 3, 4], [2, 0, 3, 4]].each do |shape|
        a = Cumo::Int32.new(*shape)
        out << a.to_a
        out << a.inspect.include?("(empty)")
        out << Cumo::Int32.new(*shape).store(a.to_a).shape
        out << a.map_with_index { |x, *| x }.shape
        out << (Cumo::RObject.new(*shape) + 1).shape
        out << a.each_with_index { }.class
      end
      print out.inspect
    RUBY
    want = [
      [[],           true, [0, 3],       [0, 3],       [0, 3],       Cumo::Int32],
      [[[], []],     true, [2, 0, 3],    [2, 0, 3],    [2, 0, 3],    Cumo::Int32],
      [[[], [], []], true, [3, 0],       [3, 0],       [3, 0],       Cumo::Int32],
      [[],           true, [0],          [0],          [0],          Cumo::Int32],
      [[],           true, [0, 3, 4],    [0, 3, 4],    [0, 3, 4],    Cumo::Int32],
      [[[], []],     true, [2, 0, 3, 4], [2, 0, 3, 4], [2, 0, 3, 4], Cumo::Int32],
    ].flatten(1)
    assert_equal(want.inspect, run_child(script))
  end

  # The answer is the same whichever path the scan takes, so what it reserves is
  # the only thing that says which one it took. A view that walks one stride is
  # scanned where it lies; gathering it into a buffer first cost a second array
  # and three times the time, and no answer moved.
  test "a scan over a strided view reserves nothing beyond its answer" do
    omit("needs the memory pool to count with") unless Cumo::CUDA::MemoryPool.enabled?
    omit_unless_total_bytes_counts_arrays
    n = 20_000
    a = Cumo::SFloat.new(n).seq(1, 1)
    grew = lambda do |work|
      GC.start
      Cumo::CUDA::MemoryPool.free_all_blocks
      before = Cumo::CUDA::MemoryPool.total_bytes
      work.call
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      Cumo::CUDA::MemoryPool.total_bytes - before
    end
    {
      "reversed" => a.reverse,
      "step 2" => a[(0...n).step(2)],
      "step 2 reversed" => a[(0...n).step(2)].reverse,
    }.each do |label, v|
      answer = v.size * Cumo::SFloat::ELEMENT_BYTE_SIZE
      assert_operator(grew.call(-> { v.cumsum }), :<, answer * 3 / 2, label)
    end
  end

  # store dispatches on the class of what it is given, and a subclass of a dtype
  # matched no branch. It fell through to coerce_cast, which every dtype answers
  # nil to, so an array of the same class as the receiver raised rather than
  # being stored, and with it everything that casts an operand: arithmetic, the
  # reductions and cast itself.
  test "a subclass of a dtype is that dtype everywhere a dtype is read" do
    [Cumo::Int32, Cumo::DFloat, Cumo::SComplex, Cumo::Bit].each do |dtype|
      sub = Class.new(dtype)
      src = sub.new(4)
      src.store(dtype.cast([1, 0, 1, 0]))

      dst = sub.new(4)
      assert_equal([1, 0, 1, 0], dst.store(src).to_a, "#{dtype} store")
      assert_equal([1, 0, 1, 0], sub.cast(src).to_a, "#{dtype} cast")
      assert_equal([1, 0, 1, 0], dtype.cast(src).to_a, "#{dtype} cast to the base")

      next if dtype == Cumo::Bit
      assert_equal([2, 0, 2, 0], (src + src).to_a, "#{dtype} plus")
      assert_equal([2, 0, 2, 0], (src + dtype.cast([1, 0, 1, 0])).to_a, "#{dtype} plus the base")
      assert_equal(2, src.sum.to_a.first || src.sum, "#{dtype} sum") if dtype == Cumo::Int32
    end
  end

  # RObject took the same branch, so a subclass of any dtype went in as one
  # object repeated rather than element by element.
  test "an RObject array takes the elements of a dtype subclass, not the array" do
    sub = Class.new(Cumo::DFloat)
    src = sub.new(3)
    src.store(Cumo::DFloat.cast([1.5, 2.5, 3.5]))
    assert_equal([1.5, 2.5, 3.5], Cumo::RObject.new(3).store(src).to_a)
    assert_equal([Float, Float, Float], Cumo::RObject.new(3).store(src).to_a.map(&:class))
  end

  # A view no single stride reaches is gathered into a buffer, and the gather
  # takes its address with the accessor for the rank at hand, one apiece up to
  # eight. The values stay small enough to be exact in single precision, so the
  # order a parallel scan associates in cannot show here.
  test "a scan over a gathered view answers the same at every rank" do
    [[6, 5], [4, 3, 5], [2, 3, 2, 5], [2, 2, 3, 2, 5], [2, 2, 2, 2, 2, 5]].each do |shape|
      a = Cumo::SFloat.new(*shape).seq(1, 1)
      {
        "transposed" => a.transpose,
        "last axis reversed" => a.reverse(shape.size - 1),
        "reversed" => a.reverse,
      }.each do |label, v|
        total = 0.0
        want = v.to_a.flatten.map { |x| total += x }
        assert_equal(want, v.cumsum.to_a.flatten, "#{shape.inspect} #{label}")
      end
    end
  end

  test "cumsum and cumprod over short arrays and views" do
    [1, 2, 3, 7, 8, 32, 255, 256, 257, 1023, 1024, 8191, 8192, 8193].each do |n|
      adds = Array.new(n) { |i| (i % 3) + 1 }
      slices = [
        ["flat", (0...n).to_a, ->(v) { v }],
        ["step 2", (0...n).step(2).to_a, ->(v) { v[(0...n).step(2)] }],
        ["reversed", (n - 1).downto(0).to_a, ->(v) { v[(n - 1).step(0, -1)] }],
      ]

      [Cumo::Int32, Cumo::Int64, Cumo::DFloat, Cumo::SFloat, Cumo::DComplex].each do |klass|
        a = klass.cast(adds)
        slices.each do |label, idxs, slice|
          want = running(idxs.map { |i| adds[i] }) { |x, y| x + y }
          assert_equal(want, slice.call(a).cumsum.to_a, "#{klass} cumsum #{label} n=#{n}")
        end
      end
    end

    # cumprod needs values whose product stays exact, so it gets its own sizes
    [1, 2, 3, 8, 17, 32].each do |n|
      muls = Array.new(n) { |i| i.even? ? 2 : 0.5 }
      want = running(muls) { |x, y| x * y }
      [Cumo::DFloat, Cumo::SFloat].each do |klass|
        assert_equal(want, klass.cast(muls).cumprod.to_a, "#{klass} cumprod n=#{n}")
      end
    end
  end

  test "cumsum and cumprod along an axis" do
    rows = 6
    cols = 20_000
    adds = Array.new(rows * cols) { |i| (i % 3) + 1 }
    muls = Array.new(rows * cols) { |i| i % 4 < 2 ? 2 : 0.5 }

    a = Cumo::DFloat.cast(adds).reshape(rows, cols)
    rowwise = (0...rows).map { |r| running(adds[r * cols, cols]) { |x, y| x + y } }
    assert_equal(rowwise, a.cumsum(axis: 1).to_a)

    down = (0...cols).map { |c| running((0...rows).map { |r| adds[r * cols + c] }) { |x, y| x + y } }
    assert_equal((0...rows).map { |r| (0...cols).map { |c| down[c][r] } },
                 a.cumsum(axis: 0).to_a)

    b = Cumo::DFloat.cast(muls).reshape(rows, cols)
    assert_equal((0...rows).map { |r| running(muls[r * cols, cols]) { |x, y| x * y } },
                 b.cumprod(axis: 1).to_a)
  end

  test "a short cumsum and cumprod do not synchronize" do
    script = <<~'RUBY'
      require "cumo/narray"
      $stderr.sync = true
      x = Cumo::SFloat.new(64).seq(1)
      x.cumsum
      x.cumprod
      Cumo::DFloat.new(64).seq.cumsum(nan: true)
      Cumo::Int32.new(64).seq.cumsum
      print "done"
    RUBY
    out = run_child(script, env: { "RUBYOPT" => nil, "CUMO_SHOW_WARNING" => "1" })
    assert_equal("done", out.lines.last)
    assert_not_include(out, "synchronizes with CPU")
  end

  test "cumsum and cumprod carry a nan" do
    [64, 20_000].each do |n|
      [0, 1, n / 2, n - 1].each do |at|
        adds = Array.new(n) { |i| (i % 3) + 1.0 }
        muls = Array.new(n) { |i| i % 4 < 2 ? 2.0 : 0.5 }
        adds[at] = Float::NAN
        muls[at] = Float::NAN
        lbl = "n=#{n} at=#{at}"

        a = Cumo::DFloat.cast(adds)
        assert(nan_eq(a.cumsum.to_a, running(adds) { |x, y| x + y }), "cumsum #{lbl}")
        assert(nan_eq(a.cumsum(nan: true).to_a, running_skip_nan(adds, 0.0) { |x, y| x + y }),
               "cumsum nan:true #{lbl}")

        b = Cumo::DFloat.cast(muls)
        assert(nan_eq(b.cumprod.to_a, running(muls) { |x, y| x * y }), "cumprod #{lbl}")
        assert(nan_eq(b.cumprod(nan: true).to_a, running_skip_nan(muls, 1.0) { |x, y| x * y }),
               "cumprod nan:true #{lbl}")
      end
    end
  end

  test "cumsum and cumprod with nan: true start from 0 and 1 where the first elements are nan" do
    nan = Float::NAN
    [Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex].each do |dtype|
      a = dtype[nan, nan, 2, nan, 3]
      assert_equal([0, 0, 2, 2, 5], a.cumsum(nan: true).to_a, dtype)
      assert_equal([1, 1, 2, 2, 6], a.cumprod(nan: true).to_a, dtype)
      b = a.dup
      a.inplace.cumsum(nan: true)
      b.inplace.cumprod(nan: true)
      assert_equal([[0, 0, 2, 2, 5], [1, 1, 2, 2, 6]], [a.to_a, b.to_a], "#{dtype} inplace")
      step = dtype[nan, 9, 2, 9, 3][(0..4) % 2]
      assert_equal([[0, 2, 5], [1, 2, 6]], [step.cumsum(nan: true).to_a, step.cumprod(nan: true).to_a], "#{dtype} step 2")
      back = dtype[3, 9, nan, 9, 2, 9, nan]
      back[(6..0) % -2].inplace.cumprod(nan: true)
      assert_equal([6, 9, 2, 9, 2, 9, 1], back.to_a, "#{dtype} step -2 inplace")

      gone = dtype[nan, nan]
      assert_equal([0, 0], gone.cumsum(nan: true).to_a, "#{dtype} all nan")
      assert_equal([1, 1], gone.cumprod(nan: true).to_a, "#{dtype} all nan")
      assert_equal([0], dtype.cast(nan).cumsum(nan: true).to_a, "#{dtype} 0-dimensional")
      assert_equal([1], dtype.cast(nan).cumprod(nan: true).to_a, "#{dtype} 0-dimensional")
    end
    [Cumo::SComplex, Cumo::DComplex].each do |dtype|
      a = dtype[Complex(nan, 1), 2, Complex(3, nan)]
      assert_equal([[0, 2, 2], [1, 2, 2]], [a.cumsum(nan: true).to_a, a.cumprod(nan: true).to_a], dtype)
    end
  end

  # 513 and 4097 need more digits than the element type has
  test "cumsum with nan: true adds the 16 bit types in single precision" do
    { Cumo::BFloat => 512, Cumo::HFloat => 4096 }.each do |dtype, big|
      row = [Float::NAN, big, Float::NAN, 1, -big]
      want = [0, big, big, big, 1]
      assert_equal(want, dtype.cast(row).cumsum(nan: true).to_a, dtype)
      assert_equal([want, want], dtype.cast([row, row]).cumsum(axis: 1, nan: true).to_a, dtype)
    end
  end

  test "cumsum and cumprod with nan: true start each row over along any axis of any view" do
    [Cumo::HFloat, Cumo::DFloat, Cumo::DComplex].each do |dtype|
      a = dtype.new(6, 7).fill(2)
      a[true, 0] = Float::NAN
      a[0, true] = Float::NAN
      a[3, 4..5] = Float::NAN
      a[-1, -1] = Float::NAN
      views = {
        "whole" => a, "transposed" => a.transpose, "reversed" => a.reverse, "stepped" => a[(0..5) % 2, (0..6) % 3],
        "indexed" => a[[0, 3, 1], [4, 0, 6, 2]]
      }
      views.each do |label, v|
        zeros = v.dup
        zeros[v.isnan] = 0
        ones = v.dup
        ones[v.isnan] = 1
        [{}, { axis: 0 }, { axis: 1 }].each do |opts|
          assert_equal(zeros.cumsum(**opts).to_a, v.cumsum(nan: true, **opts).to_a, "cumsum #{dtype} #{label} #{opts}")
          assert_equal(ones.cumprod(**opts).to_a, v.cumprod(nan: true, **opts).to_a, "cumprod #{dtype} #{label} #{opts}")
        end
      end
    end
  end

  # Inf - Inf and Inf * 0 are nan without one in the input, so there is nothing
  # to skip. The next row starts over.
  test "cumsum and cumprod with nan: true keep a result that became nan on its own" do
    inf = Float::INFINITY
    [Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat].each do |dtype|
      sums = dtype[[inf, -inf, 1, Float::NAN], [1, 2, 3, 4]].cumsum(axis: 1, nan: true).to_a
      assert(nan_eq(sums[0], [inf, Float::NAN, Float::NAN, Float::NAN]), "#{dtype}: #{sums}")
      assert_equal([1, 3, 6, 10], sums[1], dtype)
      products = dtype[[inf, 0, 2, Float::NAN], [1, 2, 3, 4]].cumprod(axis: 1, nan: true).to_a
      assert(nan_eq(products[0], [inf, Float::NAN, Float::NAN, Float::NAN]), "#{dtype}: #{products}")
      assert_equal([1, 2, 6, 24], products[1], dtype)
    end
    [Cumo::SComplex, Cumo::DComplex].each do |dtype|
      sums = dtype[Complex(inf, 1), Complex(-inf, 2), Complex(4, 4)].cumsum(nan: true).to_a
      assert(nan_eq(sums.map(&:real), [inf, Float::NAN, Float::NAN]), "#{dtype}: #{sums}")
      assert_equal([1, 3, 7], sums.map(&:imaginary), dtype)
      products = dtype[inf, 0, 2].cumprod(nan: true).to_a
      assert(nan_eq(products.map(&:real), [inf, Float::NAN, Float::NAN]), "#{dtype}: #{products}")
    end
  end

  # (Inf + 0i) * (1 + 0i) is Inf + NaN i, so a nan cannot be taken as a 1 here
  test "cumprod with nan: true leaves an infinite complex number as it is at a nan" do
    inf = Float::INFINITY
    nan = Float::NAN
    [Cumo::SComplex, Cumo::DComplex].each do |dtype|
      x = Complex(inf, 3)
      rows = [[x, nan, nan], [nan, x, nan], [nan, nan, x]]
      want = [[x, x, x], [1, x, x], [1, 1, x]]
      assert_equal(want, dtype.cast(rows).cumprod(axis: 1, nan: true).to_a, dtype)
      assert_equal(want, dtype.cast(rows.transpose).cumprod(axis: 0, nan: true).to_a.transpose, dtype)
      assert_equal(want, rows.map { |row| dtype.cast(row).cumprod(nan: true).to_a }, dtype)
      rows = [[nan] * 40 + [x] + [nan] * 40, [x] + [nan] * 80] * 20
      a = dtype.cast(rows.transpose)
      a.inplace.cumprod(axis: 0, nan: true)
      assert_equal([[1] * 40 + [x] * 41, [x] * 81] * 20, a.to_a.transpose, "#{dtype} transposed inplace")
    end
  end

  # 2 * 0.5 is a 1 that is not in the input, wherever the scan happens to split
  test "cumprod with nan: true multiplies by a 1 that is not in place of a nan" do
    inf = Float::INFINITY
    nan = Float::NAN
    [Cumo::SComplex, Cumo::DComplex].each do |dtype|
      [[1, inf], [inf, 1], [inf, 2, 0.5]].each do |values|
        rows = Array.new(300) { |i| [nan] * i + values + [nan] * (300 - i) }
        out = dtype.cast(rows).cumprod(axis: 1, nan: true).to_a
        kept = out.each_index.select { |i| !out[i][i + 1].imaginary.nan? || !out[i].last.imaginary.nan? }
        assert_equal([], kept, "#{dtype} #{values}")
      end
    end
  end

  # the two-pass variance numo computes, in exact arithmetic
  def exact_var(values)
    mean = values.sum(0r, &:to_r) / values.size
    (values.sum(0r) { |x| (x.to_r - mean)**2 } / (values.size - 1)).to_f
  end

  test "var and stddev over an axis long enough to split the reduction" do
    # one output over a long axis is the shape cumo_reduce_split exists for, and
    # the shifted data is where a one-pass accumulator loses digits if the
    # running mean is not carried along with the deviations
    rows = 5
    cols = 40_000
    xs = Array.new(rows * cols) { |i| 1000.0 + ((i * 7919) % 2003) / 1000.0 }

    flat = Cumo::DFloat.cast(xs)
    assert_in_delta(exact_var(xs), flat.var.to_f, exact_var(xs) * 1e-9)
    assert_in_delta(Math.sqrt(exact_var(xs)), flat.stddev.to_f, Math.sqrt(exact_var(xs)) * 1e-9)

    a = Cumo::DFloat.cast(xs).reshape(rows, cols)
    (0...rows).each do |r|
      want = exact_var(xs[r * cols, cols])
      assert_in_delta(want, a.var(axis: 1).to_a[r], want * 1e-9, "row #{r}")
    end
    assert_equal([rows, 1], a.var(axis: 1, keepdims: true).shape)

    # a column reduction is the many-outputs shape, and a strided view starts
    # each row at a different offset
    down = (0...cols).map { |c| exact_var((0...rows).map { |r| xs[r * cols + c] }) }
    got = a.var(axis: 0).to_a
    [0, 1, cols / 2, cols - 1].each do |c|
      assert_in_delta(down[c], got[c], down[c] * 1e-9, "col #{c}")
    end

    sel = (0...cols).step(3).to_a
    want = exact_var(sel.map { |c| xs[c] })
    assert_in_delta(want, a[true, (0...cols).step(3)].var(axis: 1).to_a[0], want * 1e-9)
  end

  test "mean and rms over an axis long enough to split the reduction" do
    rows = 5
    cols = 40_000
    xs = Array.new(rows * cols) { |i| ((i * 7919) % 2003) / 100.0 - 10.0 }

    flat = Cumo::DFloat.cast(xs)
    want_mean = (xs.sum(0r, &:to_r) / xs.size).to_f
    want_rms = Math.sqrt((xs.sum(0r) { |x| x.to_r**2 } / xs.size).to_f)
    assert_in_delta(want_mean, flat.mean.to_f, want_mean.abs * 1e-9)
    assert_in_delta(want_rms, flat.rms.to_f, want_rms * 1e-9)

    a = Cumo::DFloat.cast(xs).reshape(rows, cols)
    got = a.mean(axis: 1).to_a
    (0...rows).each do |r|
      row = xs[r * cols, cols]
      want = (row.sum(0r, &:to_r) / cols).to_f
      assert_in_delta(want, got[r], want.abs * 1e-9, "row #{r}")
    end

    # the many-outputs shape, and a strided view starting each row elsewhere
    down = (0...cols).map { |c| ((0...rows).sum(0r) { |r| xs[r * cols + c].to_r } / rows).to_f }
    got = a.mean(axis: 0).to_a
    [0, 1, cols / 2, cols - 1].each { |c| assert_in_delta(down[c], got[c], down[c].abs * 1e-9, "col #{c}") }

    sel = (0...cols).step(3).to_a
    want = (sel.sum(0r) { |c| xs[c].to_r } / sel.size).to_f
    assert_in_delta(want, a[true, (0...cols).step(3)].mean(axis: 1).to_a[0], want.abs * 1e-9)
  end

  test "mean of nearly cancelling values stays close to the exact answer" do
    # the mean is tiny next to the elements, so it carries whatever error the
    # sum accumulated and a mis-combined accumulator shows up immediately
    n = 100_000
    xs = Array.new(n) { |i| Math.sin(i * 1.7) * 10 }
    exact = (xs.sum(0r, &:to_r) / n).to_f
    assert_in_delta(exact, Cumo::DFloat.cast(xs).mean.to_f, 1e-12)
    assert_in_delta(exact, Cumo::SFloat.cast(xs).mean.to_f, 1e-4)

    want_rms = Math.sqrt((xs.sum(0r) { |x| x.to_r**2 } / n).to_f)
    assert_in_delta(want_rms, Cumo::DFloat.cast(xs).rms.to_f, want_rms * 1e-12)
  end

  test "var and stddev keep their corner answers" do
    # a single element has no degrees of freedom left, and nan:true drops the
    # nan rather than spreading it
    assert(Cumo::DFloat[3.5].var.to_f.nan?)
    assert(Cumo::DFloat[3.5].stddev.to_f.nan?)
    assert_equal(0.0, Cumo::DFloat[3.5, 3.5].var.to_f)

    n = 20_000
    xs = Array.new(n) { |i| (i % 17) + 1.0 }
    [0, n / 2, n - 1].each do |at|
      ys = xs.dup
      ys[at] = Float::NAN
      a = Cumo::DFloat.cast(ys)
      assert(a.var.to_f.nan?, "nan spreads at=#{at}")
      assert(a.stddev.to_f.nan?, "nan spreads at=#{at}")

      kept = xs.each_with_index.reject { |_, i| i == at }
      want = exact_var(kept.map(&:first))
      assert_in_delta(want, a.var(nan: true).to_f, want * 1e-9, "nan:true at=#{at}")
    end
  end

  # An infinity has no deviation from a mean that is itself infinite, so the
  # variance of a row holding one is NaN. Which answer the fold reached used to
  # depend on where the infinity sat and how long the row was.
  test "var and stddev of a row holding an infinity are NaN" do
    inf = Float::INFINITY
    rows = [[1.0, 2.0, inf], [inf, 1.0, 2.0], [1.0, inf, 2.0],
            [1.0, 2.0, -inf], [inf, -inf], [inf, inf], [inf]]
    [Cumo::DFloat, Cumo::SFloat, Cumo::HFloat].each do |dtype|
      rows.each do |xs|
        a = dtype.cast(xs)
        assert(a.var.to_f.nan?, "#{dtype} #{xs.inspect} var")
        assert(a.stddev.to_f.nan?, "#{dtype} #{xs.inspect} stddev")
      end
    end
    assert(Cumo::DComplex[1.0, 2.0, inf].var.to_f.nan?)
    assert(Cumo::DFloat[1.0, Float::NAN, inf].var(nan: true).to_f.nan?)

    # The short rows are the ones that answered Infinity before; the long ones
    # already answered NaN and are here so that they keep doing so.
    [3, 4, 7, 100, 100_000].each do |n|
      xs = Array.new(n) { |i| i == n / 2 ? inf : (i + 1).to_f }
      assert(Cumo::DFloat.cast(xs).var.to_f.nan?, "n=#{n}")
    end

    # One row's infinity is its own: the split path lays a partial out per
    # output, and leaking across them is what would go wrong here.
    got = Cumo::DFloat[[1.0, 2.0, 3.0], [1.0, 2.0, inf], [4.0, 5.0, 6.0]].var(axis: 1).to_a
    assert_equal(1.0, got[0])
    assert(got[1].nan?)
    assert_equal(1.0, got[2])

    # Large values are not an infinity: their mean does not overflow.
    assert_equal(0.0, Cumo::DFloat[1e308, 1e308].var.to_f)
  end

  test "var and stddev of large values are infinite only when the sum of squares is" do
    units = ->(dtype) { dtype.to_s.end_with?("Complex") ? [1, 1i, Complex(0.6, 0.8)] : [1] }

    [[Cumo::SFloat, 1e19, 1e-6], [Cumo::BFloat, 1e19, 1e-2], [Cumo::DFloat, 9e153, 1e-14],
     [Cumo::SComplex, 1e19, 1e-6], [Cumo::DComplex, 9e153, 1e-14]].each do |dtype, x, tol|
      ordinary = [1, 2, 4, 9, 5]
      assert_in_delta(exact_var(ordinary), dtype[ordinary].var(axis: 1).to_a[0], 0.05, dtype.to_s)

      units.call(dtype).each do |u|
        a = dtype[[-x * u, x * u], [x * u, -x * u]]
        [{}, { nan: true }].each do |opts|
          a.var(axis: 1, **opts).to_a.each { |v| assert_in_delta(1, v / (2 * x * x), tol, dtype.to_s) }
          a.stddev(axis: 1, **opts).to_a.each { |v| assert_in_delta(1, v / (Math.sqrt(2) * x), tol, dtype.to_s) }
        end
      end
    end

    # A row this long is reduced in parts, and these parts keep different numbers of elements.
    x = 2.0**506
    [[Cumo::DFloat, x, 1], [Cumo::DComplex, Complex(x, x / 2), 1.25]].each do |dtype, z, scale|
      a = dtype.cast(([-z] * 1024) + ([z] * 512) + ([Float::NAN] * 512))
      want = 4 * x * x * scale * (1024.0 / 3) / 1535
      assert_in_delta(1, a.var(nan: true).to_f / want, 1e-12, dtype.to_s)
      assert_in_delta(1, a.stddev(nan: true).to_f / Math.sqrt(want), 1e-12, dtype.to_s)
    end

    # The means overflow here, in an order that the shape of the tree decides.
    inf = Float::INFINITY
    [[Cumo::SFloat, 3e38], [Cumo::BFloat, 3e38], [Cumo::DFloat, Float::MAX],
     [Cumo::SComplex, 3e38], [Cumo::DComplex, Float::MAX]].each do |dtype, m|
      units.call(dtype).each do |u|
        short = [m, m, -m, -m, 0, 0].permutation(4).to_a.uniq
        long = [m, -m, m, -m].flat_map { |v| [v] * 1024 }
        [short, [long]].each do |rows|
          a = dtype.cast(rows.map { |row| row.map { |v| v * u } })
          [{}, { nan: true }].each do |opts|
            assert_equal([inf], a.var(axis: 1, **opts).to_a.uniq, dtype.to_s)
            assert_equal([inf], a.stddev(axis: 1, **opts).to_a.uniq, dtype.to_s)
          end
        end
      end
    end
    assert(Cumo::DFloat[Float::MAX, -Float::MAX, inf, -Float::MAX].var.to_f.nan?)
  end

  # A view whose dimensions do not collapse into one stride cannot be flattened
  # by adjusting the strides, so flatten builds an index array for it. That path
  # is the one worth pinning down; the ladder path is a metadata change.
  test "flatten lists a non-contiguous view in row-major order" do
    [[6], [6, 5], [4, 3, 2], [3, 2, 2, 2], [2, 2, 2, 2, 2]].each do |shape|
      n = shape.reduce(:*)
      wide = Cumo::Int32.new(*shape.each_with_index.map { |s, i| i.zero? ? s : s * 2 }).seq(1)
      rotate = shape.each_with_index.map { |s, i| i.zero? ? (0...s).to_a.rotate(1) : true }
      views = {
        contig: Cumo::Int32.new(*shape).seq(1),
        slice: wide[*shape.each_with_index.map { |s, i| i.zero? ? true : (0...s) }],
        step2: wide[*shape.each_with_index.map { |s, i| i.zero? ? true : (0...(s * 2)).step(2) }],
        reverse: Cumo::Int32.new(*shape).seq(1).reverse(0),
        index: Cumo::Int32.new(*shape).seq(1)[*rotate]
      }
      views[:transpose] = Cumo::Int32.new(*shape.reverse).seq(1).transpose if shape.size > 1
      views.each do |name, v|
        want = v.to_a
        want = want.flatten while want.first.is_a?(Array)
        at = "#{shape.inspect} #{name}"
        assert_equal([n], v.flatten.shape, at)
        assert_equal(want, v.flatten.to_a, at)
        assert_equal(want, v.flatten.copy.to_a, "#{at} copy")
        assert_equal(want, v[(0...n).to_a].to_a, "#{at} flat aref")
      end
    end
  end

  # A store into a view with an index array is buffered by ndloop, which copies
  # the operand one element per thread. Contracting the trailing contiguous
  # dimensions into a single element left a whole row to one thread.
  test "index assignment writes every element for any rank" do
    order = [2, 0, 1]
    (1..8).each do |rank|
      shape = [3] * rank
      sub = [Cumo::Int64[*order]] * rank
      a = Cumo::Int32.new(*shape).seq(1)
      b = Cumo::Int32.new(*shape).seq(1000)
      want = a.to_a
      apply = lambda do |dst, src, depth|
        order.each_with_index do |d, k|
          depth == rank - 1 ? dst[d] = src[k] : apply.call(dst[d], src[k], depth + 1)
        end
      end
      apply.call(want, b.to_a, 0)
      a[*sub] = b
      assert_equal(want, a.to_a, "rank #{rank}")
    end
  end

  test "index assignment fills a wide row" do
    a = Cumo::Int32.new(5, 300).seq(1)
    b = Cumo::Int32.new(3, 300).seq(1000)
    want = a.to_a
    [4, 1, 2].each_with_index { |dst, k| want[dst] = b.to_a[k] }
    a[Cumo::Int64[4, 1, 2], true] = b
    assert_equal(want, a.to_a)
  end

  # A store between two dtypes staged an indexed operand through a contiguous
  # buffer, so only the same-type store ever addressed an index itself. Each
  # pair of dtypes now has a kernel of its own to do it.
  test "a cast store writes every element through an index" do
    order = [4, 0, 2]
    idx = Cumo::Int64[*order]
    [[Cumo::SFloat, Cumo::DFloat], [Cumo::DFloat, Cumo::SFloat],
     [Cumo::Int32, Cumo::Int64], [Cumo::Int64, Cumo::UInt8],
     [Cumo::UInt8, Cumo::Int32], [Cumo::DComplex, Cumo::DFloat],
     [Cumo::SFloat, Cumo::Int32]].each do |dst_type, src_type|
      at = "#{dst_type} <- #{src_type}"

      src = src_type.new(order.size, 5).seq(1)
      want = dst_type.new(6, 5).fill(0)
      order.each_with_index { |row, k| want[row, true] = src[k, true] }
      dst = dst_type.new(6, 5).fill(0)
      dst[idx, true] = src
      assert_equal(want.to_a, dst.to_a, "#{at} indexed destination")

      wide = src_type.new(6, 5).seq(1)
      want = dst_type.new(order.size, 5).fill(0)
      order.each_with_index { |row, k| want[k, true] = wide[row, true] }
      dst = dst_type.new(order.size, 5).fill(0)
      dst.store(wide[idx, true])
      assert_equal(want.to_a, dst.to_a, "#{at} indexed source")
    end
  end

  test "flatten of a view writes through to its source" do
    a = Cumo::Int32.new(4, 6).seq(1)
    f = a[true, 0...3].flatten
    f[0] = 999
    f[7] = 888
    assert_equal(999, a.to_a[0][0])
    assert_equal(888, a.to_a[2][1])
  end

  test "mulsum over long axes, views and broadcasts" do
    rows = 5
    cols = 40_000
    xs = Array.new(rows * cols) { |i| ((i % 13) - 6).to_f }
    ys = Array.new(rows * cols) { |i| ((i % 7) - 3).to_f }
    a = Cumo::DFloat.cast(xs)
    b = Cumo::DFloat.cast(ys)

    assert_equal(xs.each_index.sum { |i| xs[i] * ys[i] }, a.mulsum(b).to_f)
    assert_equal(xs.each_index.sum { |i| xs[i] * ys[i] }, a.dot(b).to_f)

    sel = (0...xs.size).step(3).to_a
    assert_equal(sel.sum { |i| xs[i] * ys[i] },
                 a[(0...xs.size).step(3)].mulsum(b[(0...xs.size).step(3)]).to_f)
    rev = (xs.size - 1).downto(0).to_a
    want_rev = rev.each_index.sum { |i| xs[rev[i]] * ys[i] }
    assert_equal(want_rev,
                 a[(xs.size - 1).step(0, -1)].mulsum(b).to_f)

    g = a.reshape(rows, cols)
    h = b.reshape(rows, cols)
    assert_equal((0...rows).map { |r| (0...cols).sum { |c| xs[r * cols + c] * ys[r * cols + c] } },
                 g.mulsum(h, axis: 1).to_a)

    # a broadcast operand walks the same element for every row
    v = Array.new(cols) { |i| ((i % 5) - 2).to_f }
    assert_equal((0...rows).map { |r| (0...cols).sum { |c| xs[r * cols + c] * v[c] } },
                 g.mulsum(Cumo::DFloat.cast(v), axis: 1).to_a)

    # transposed, the reduce axis is the outer one and neither operand walks by
    # a single stride
    want = (0...rows).map { |r| (0...cols).sum { |c| xs[r * cols + c] * ys[r * cols + c] } }
    assert_equal(want, g.transpose.mulsum(h.transpose, axis: 0).to_a)
    assert_equal(want, g.transpose.mulsum(h.transpose.copy, axis: 0).to_a)
  end

  # the multi-dimensional index of the i-th element of a C-contiguous shape
  def unravel(shape, flat)
    idx = []
    rest = flat
    shape.reverse_each do |d|
      idx.unshift(rest % d)
      rest /= d
    end
    idx
  end

  test "mulsum accumulates over reduce axes that cannot be flattened" do
    # non-adjacent axes leave ndloop no single run to hand the kernel, so it
    # calls it once per piece and each call has to add to what it finds
    shape = [2, 3, 4, 5]
    n = shape.reduce(:*)
    xs = Array.new(n) { |i| ((i % 13) - 6).to_f }
    ys = Array.new(n) { |i| ((i % 7) - 3).to_f }
    a = Cumo::DFloat.cast(xs).reshape(*shape)
    b = Cumo::DFloat.cast(ys).reshape(*shape)

    [[0, 2], [1, 3], [0, 2, 3]].each do |axes|
      kept = (0...shape.size).reject { |d| axes.include?(d) }
      exp = Hash.new(0.0)
      (0...n).each do |i|
        idx = unravel(shape, i)
        exp[kept.map { |d| idx[d] }] += xs[i] * ys[i]
      end
      got = a.mulsum(b, axis: axes).to_a.flatten
      assert_equal(exp.keys.sort.map { |k| exp[k] }, got, "axis=#{axes.inspect}")
    end
  end

  test "mulsum with nan: true drops the pair rather than spreading it" do
    n = 20_000
    xs = Array.new(n) { |i| ((i % 13) - 6).to_f }
    ys = Array.new(n) { |i| ((i % 7) - 3).to_f }
    [0, n / 2, n - 1].each do |at|
      [:x, :y].each do |which|
        a = xs.dup
        b = ys.dup
        (which == :x ? a : b)[at] = Float::NAN
        ca = Cumo::DFloat.cast(a)
        cb = Cumo::DFloat.cast(b)
        assert(ca.mulsum(cb).to_f.nan?, "#{which} at=#{at} spreads")
        pairs = (0...n).reject { |i| i == at }
        want = pairs.sum { |i| a[i] * b[i] }
        assert_equal(want, ca.mulsum(cb, nan: true).to_f, "#{which} at=#{at} nan:true")
      end
    end
  end

  test "store into and out of views that ndloop cannot flatten" do
    # a column slice, a transpose and an index view each leave more than one
    # dimension for the kernel to walk; before the indexer loop the kernel ran
    # once per row of them
    rows = 40
    cols = 12
    xs = Array.new(rows * cols) { |i| (i % 11) + 1.0 }
    src = Cumo::DFloat.cast(xs).reshape(rows, cols)
    grid = (0...rows).map { |r| xs[r * cols, cols] }

    want = grid.map { |row| row[2...(cols - 1)] }
    assert_equal(want, Cumo::DFloat.zeros(rows, cols - 3).store(src[true, 2...(cols - 1)]).to_a)

    assert_equal(grid.transpose, Cumo::DFloat.zeros(cols, rows).store(src.transpose).to_a)

    idx = Array.new(rows) { |i| ((i * 7) + 3) % rows }
    assert_equal(idx.map { |i| grid[i] }, Cumo::DFloat.zeros(rows, cols).store(src[idx, true]).to_a)

    # a store into a slice must leave the columns on either side alone
    dst = Cumo::DFloat.zeros(rows, cols)
    dst[true, 2...(cols - 1)] = src[true, 0...(cols - 3)]
    assert_equal(grid.map { |row| [0.0, 0.0] + row[0...(cols - 3)] + [0.0] }, dst.to_a)

    # a 5-d shape runs past the dimension-specialised kernels
    deep = [2, 2, 3, 2, 5]
    n = deep.reduce(:*)
    ys = Array.new(n) { |i| (i % 7) + 1.0 }
    a = Cumo::DFloat.cast(ys).reshape(*deep)
    assert_equal(ys, Cumo::DFloat.zeros(*deep).store(a).to_a.flatten)
    assert_equal(a.transpose.to_a.flatten,
                 Cumo::DFloat.zeros(*deep.reverse).store(a.transpose).to_a.flatten)

    # broadcast and dtype conversion still reach every element
    assert_equal([[1.0, 2.0, 3.0]] * 4, Cumo::DFloat.zeros(4, 3).store(Cumo::Int32[1, 2, 3]).to_a)
    assert_equal(grid.map { |row| row.map(&:to_i) },
                 Cumo::Int32.zeros(rows, cols).store(src).to_a)
  end

  test "unary operations on views that ndloop cannot flatten" do
    # same shape of view the store tests use: before the indexer loop each of
    # these ran one kernel per row of the view
    rows = 40
    cols = 12
    xs = Array.new(rows * cols) { |i| ((i % 9) - 4).to_f }
    a = Cumo::DFloat.cast(xs).reshape(rows, cols)
    grid = (0...rows).map { |r| xs[r * cols, cols] }
    idx = Array.new(rows) { |i| ((i * 7) + 3) % rows }

    views = [
      [:flat, ->(m) { m }, grid],
      [:colslice, ->(m) { m[true, 2...(cols - 1)] }, grid.map { |row| row[2...(cols - 1)] }],
      [:transpose, :transpose.to_proc, grid.transpose],
      [:idxview, ->(m) { m[idx, true] }, idx.map { |i| grid[i] }]
    ]

    views.each do |label, slice, want|
      v = slice.call(a)
      assert_equal(want.map { |row| row.map(&:-@) }, (-v).to_a, "minus #{label}")
      assert_equal(want.map { |row| row.map { |x| x * x } }, v.square.to_a, "square #{label}")
      assert_equal(want.map { |row| row.map(&:abs) }, v.abs.to_a, "abs #{label}")
      got = Cumo::NMath.exp(v).to_a
      want.each_with_index do |row, r|
        row.each_with_index { |x, c| assert_in_delta(Math.exp(x), got[r][c], 1e-6, "exp #{label} #{r},#{c}") }
      end
    end

    # a 5-d shape runs past the dimension-specialised kernels
    deep = [2, 2, 3, 2, 5]
    ys = Array.new(deep.reduce(:*)) { |i| ((i % 7) - 3).to_f }
    b = Cumo::DFloat.cast(ys).reshape(*deep)
    assert_equal(ys.map(&:-@), (-b).to_a.flatten)
    assert_equal(b.transpose.to_a.flatten.map(&:abs), b.transpose.abs.to_a.flatten)
  end

  test "the unary error flags still fire from the indexer kernel" do
    # the flag is read after the launch, so it has to survive the rewrite
    assert_raise(ZeroDivisionError) { Cumo::Int32.cast([[1, 0], [2, 3]])[true, 0..1].reciprocal }
    assert_raise(Cumo::NArray::ValueError) do
      Cumo::Int32.cast([[-2_147_483_648, 1], [2, 3]])[true, 0..1].abs
    end
    assert_equal([[1, 0], [0, 0]], Cumo::Int32.cast([[1, 2], [3, 4]]).reciprocal.to_a)
  end

  test "a reduction answers the same on a flat layout and a strided one" do
    # the flat layout skips the indexer, so the two paths are different kernels
    # and have to be compared against each other, not just against a literal
    rows = 96
    cols = 130
    xs = Array.new(rows * cols) { |i| ((i * 37) % 101) - 50.0 }
    a = Cumo::DFloat.cast(xs).reshape(rows, cols)
    grid = (0...rows).map { |r| xs[r * cols, cols] }

    assert_equal(grid.map(&:sum), a.sum(axis: 1).to_a)
    assert_equal(grid.transpose.map(&:sum), a.sum(axis: 0).to_a)
    assert_equal(xs.sum, a.sum.to_f)
    assert_equal(grid.map(&:min), a.min(axis: 1).to_a)
    assert_equal(grid.map(&:max), a.max(axis: 1).to_a)
    assert_equal(grid.map { |row| row.max - row.min }, a.ptp(axis: 1).to_a)

    # a transpose leaves the input non-contiguous, which takes the indexer path
    t = a.transpose
    assert_equal(grid.transpose.map(&:sum), t.sum(axis: 1).to_a)
    assert_equal(grid.map(&:sum), t.sum(axis: 0).to_a)
    assert_equal(grid.transpose.map(&:max), t.max(axis: 1).to_a)

    # so does a strided view
    sel = (0...cols).step(3).to_a
    v = a[true, (0...cols).step(3)]
    assert_equal(grid.map { |row| sel.sum { |c| row[c] } }, v.sum(axis: 1).to_a)
    want_min = grid.map { |row| sel.map { |c| row[c] } }
    assert_equal(want_min.map(&:min), v.min(axis: 1).to_a)

    # and a reduction over an axis that is neither first nor last
    deep = [4, 5, 6]
    ys = Array.new(deep.reduce(:*)) { |i| ((i * 13) % 29) - 14.0 }
    b = Cumo::DFloat.cast(ys).reshape(*deep)
    want =
      (0...deep[0]).map do |i|
        (0...deep[2]).map { |k| (0...deep[1]).sum { |j| ys[(i * 30) + (j * 6) + k] } }
      end
    assert_equal(want, b.sum(axis: 1).to_a)
    assert_equal([deep[0], 1, deep[2]], b.sum(axis: 1, keepdims: true).shape)
  end

  test "a split reduction answers the same as an unsplit one" do
    # one output over a long axis is the shape that goes through the two-pass
    # split, and its first pass has a flat variant too
    n = 300_000
    xs = Array.new(n) { |i| ((i * 7) % 13) - 6.0 }
    a = Cumo::DFloat.cast(xs)
    assert_equal(xs.sum, a.sum.to_f)
    assert_equal(xs.min, a.min.to_f)
    assert_equal(xs.max, a.max.to_f)

    # the same values reduced in rows, which is not split
    rows = 300
    b = Cumo::DFloat.cast(xs).reshape(rows, n / rows)
    assert_equal(xs.sum, b.sum(axis: 1).to_a.sum)
    assert_equal(xs.min, b.min(axis: 1).to_a.min)
  end

  # A long index array gives the host its first entry alone and all of them at
  # the next read, and a view that borrows the array reads the same copy.
  [5, 3000].each do |n|
    test "an index view of #{n} rows answers one row or element at a time" do
      order = Array.new(n) { |i| ((i * 7) + 1) % n }
      want = order.map { |i| [i * 2, (i * 2) + 1] }
      make = -> { Cumo::Int32.new(n, 2).seq[order, true] }
      [0, n / 2, -1].permutation do |rows|
        view = make.call
        assert_equal(want.values_at(*rows), rows.map { |i| view[i, true].to_a })
      end
      view = make.call
      turned = view.transpose
      assert_equal([want[1][1], want[2][0], want[3][1]], [turned[1, 1], view[2, 0], turned[1, 3]].map(&:to_i))
      assert_equal(want.reverse.first(3), Array.new(3) { |i| view.reverse(0)[i, true].to_a })
      assert_equal(want.flatten.last(3), Array.new(3) { |i| view[(n * 2) - 3 + i].to_i })
      assert_equal(want.map(&:sum), view.sum(axis: 1).to_a)
    end
  end

  test "an index view holds one host copy of its index array and frees it" do
    n = 100_000
    order = (0...n).to_a
    a = Cumo::Int8.zeros(n, 1)
    view = a[order, true]
    before = ObjectSpace.memsize_of(view)
    turned = view.transpose
    borrower = ObjectSpace.memsize_of(turned)
    view.sum
    assert_equal(before, ObjectSpace.memsize_of(view))
    held = Array.new(3) do |i|
      turned[0, i]
      ObjectSpace.memsize_of(view) - before
    end
    assert_operator(held[0], :<, n)
    assert_include(n * 8..(n * 8) + 64, held[1])
    view.to_a
    assert_equal([held[1], held[1]], [held[2], ObjectSpace.memsize_of(view) - before])
    assert_equal(borrower, ObjectSpace.memsize_of(turned))

    omit "needs /proc/self/status" unless File.readable?("/proc/self/status")
    rss = -> { File.read("/proc/self/status")[/VmRSS:\s+(\d+)/, 1].to_i }
    read = lambda do |times|
      times.times do |i|
        v = view.reverse(0)
        3.times { |k| v[k, 0] }
        GC.start if (i % 50).zero?
      end
      GC.start
    end
    read.call(60)
    start = rss.call
    read.call(300)
    # the copies alone would be 300 * 100_000 * 8 bytes = 240 MB
    assert_operator(rss.call - start, :<, 100_000)
  end

  test "copy of a view built from an index array" do
    # ndloop used to walk the outer dimension itself here, and an index array
    # made it synchronize once per row
    rows = 50
    cols = 9
    xs = Array.new(rows * cols) { |i| ((i * 11) % 23) - 11.0 }
    a = Cumo::DFloat.cast(xs).reshape(rows, cols)
    grid = (0...rows).map { |r| xs[r * cols, cols] }
    idx = Array.new(rows) { |i| ((i * 7) + 3) % rows }

    assert_equal(idx.map { |i| grid[i] }, a[idx, true].copy.to_a)
    assert_equal(idx.map { |i| grid[i][2...(cols - 1)] }, a[idx, 2...(cols - 1)].copy.to_a)
    assert_equal(grid, a.copy.to_a)
    assert_equal(grid.transpose, a.transpose.copy.to_a)

    # a reduction over such a view copies it first, so it must agree
    assert_equal(idx.map { |i| grid[i].sum }, a[idx, true].sum(axis: 1).to_a)
    assert_equal((0...cols).map { |c2| idx.sum { |i| grid[i][c2] } },
                 a[idx, true].sum(axis: 0).to_a)

    # the copy must not alias the source, so writing through the source after
    # it was taken must leave it alone
    mutable = Cumo::DFloat.cast(xs).reshape(rows, cols)
    taken = mutable[idx, true].copy
    mutable[idx[0], 0] = 999.0
    assert_equal(grid[idx[0]][0], taken[0, 0].to_f)

    # 5-d runs past the dimension-specialised kernels
    deep = [2, 2, 3, 2, 5]
    ys = Array.new(deep.reduce(:*)) { |i| ((i * 13) % 29) - 14.0 }
    b = Cumo::DFloat.cast(ys).reshape(*deep)
    assert_equal(ys, b.copy.to_a.flatten)
    assert_equal(b.transpose.to_a.flatten, b.transpose.copy.to_a.flatten)
    assert_equal(b[[1, 0], true, true, true, true].to_a.flatten,
                 b[[1, 0], true, true, true, true].copy.to_a.flatten)
  end

  test "a reduction of an index-backed view answers what a contiguous one does" do
    # A reduction copies such a view first, and that copy has a kernel per rank.
    # dup reaches the same elements by another path, so a wrong accessor cannot
    # agree with it.
    [Cumo::SFloat, Cumo::DFloat, Cumo::Int32, Cumo::Int64,
     Cumo::UInt8, Cumo::HFloat, Cumo::BFloat].each do |dtype|
      a = dtype.new(40, 6).seq
      # out of order, and one row twice, which a stride can never produce
      idx = Cumo::Int32[9, 0, 39, 9, 17]
      view = a[idx, true]
      [0, 1].each do |axis|
        assert_equal(view.dup.sum(axis: axis).to_a, view.sum(axis: axis).to_a, "#{dtype} sum axis #{axis}")
        assert_equal(view.dup.max(axis: axis).to_a, view.max(axis: axis).to_a, "#{dtype} max axis #{axis}")
      end
    end

    # The rank the kernel runs at is the one left after ndloop folds adjacent
    # contiguous axes together, so a shape with trailing `true` axes arrives as
    # rank 2 however many dimensions it was written with. Slicing every axis is
    # what keeps them apart, and these reach ranks 3, 4 and 5.
    c = Cumo::SFloat.new(5, 7, 3).seq
    mid = c[true, Cumo::Int32[6, 0, 3, 3], true]
    assert_equal(mid.dup.sum(axis: 1).to_a, mid.sum(axis: 1).to_a)
    d4 = Cumo::SFloat.new(4, 5, 6, 7).seq
    r4 = d4[Cumo::Int32[3, 0, 3], 1..3, 0...4, 2..5]
    assert_equal(r4.dup.sum(axis: 3).to_a, r4.sum(axis: 3).to_a)
    assert_equal(r4.dup.max(axis: 0).to_a, r4.max(axis: 0).to_a)
    d5 = Cumo::SFloat.new(3, 4, 5, 4, 6).seq
    r5 = d5[Cumo::Int32[2, 0], 1..2, 0...3, 1..2, 2..4]
    assert_equal(r5.dup.sum(axis: 4).to_a, r5.sum(axis: 4).to_a)
  end

  # cumo_na_copy answered self for an inplace receiver, so the view a reduction
  # meant to make contiguous stayed the index-backed one it was handed.
  test "an inplace index-backed view is still made contiguous before it reduces" do
    d = Cumo::SFloat.new(4, 5, 3).seq
    idx = Cumo::Int32[1, 3]
    want = d[idx, true, true].dup
    assert_equal(want.sum(axis: 2).to_a, d[idx, true, true].inplace.sum(axis: 2).to_a)
    assert_equal(want.median(axis: 2).to_a, d[idx, true, true].inplace.median(axis: 2).to_a)
    assert_equal(want.max_index(axis: 2).to_a, d[idx, true, true].inplace.max_index(axis: 2).to_a)
    # inplace survives an operation, so the reduction below it sees it too
    assert_equal((want * 2).sum(axis: 2).to_a, (d[idx, true, true].inplace * 2).sum(axis: 2).to_a)
    # the receiver of a copy is not the copy, whatever flags it carries
    v = d[idx, true, true]
    refute_same(v, v.inplace.copy)
  end

  test "elementwise kernels reach every element of a view they cannot flatten" do
    # pow, clip, divmod, maximum, frexp, modf, fill and seq each ran once per
    # row of a view with more than one dimension left before the indexer loop.
    # Each view is checked against a contiguous copy of the same elements, so
    # only the walk is under test and not the operation's own semantics.
    rows = 9
    cols = 7
    xs = Array.new(rows * cols) { |i| ((i * 3) % 13) + 1.0 }
    src = Cumo::DFloat.cast(xs).reshape(rows, cols)
    idx = [5, 0, 3, 8, 1]

    views = {
      "column slice" => ->(a) { a[true, 1...(cols - 1)] },
      "reversed" => ->(a) { a[true, (cols - 1).step(0, -1)] },
      "row stride" => ->(a) { a[0.step(rows - 1, 2), true] },
      "index view" => ->(a) { a[idx, true] },
      "transpose" => ->(a) { a.transpose },
    }

    ops = {
      "pow" => ->(a) { a**2.0 },
      "pow_int32" => ->(a) { a**3 },
      "clip" => ->(a) { a.clip(4.0, 9.0) },
      "clip min" => ->(a) { a.clip(4.0, nil) },
      "clip max" => ->(a) { a.clip(nil, 9.0) },
      "clip array" => ->(a) { a.clip(a - 1.0, a + 1.0) },
      "maximum" => ->(a) { Cumo::DFloat.maximum(a, 6.0) },
      "minimum" => ->(a) { Cumo::DFloat.minimum(a, 6.0) },
      "divmod" => ->(a) { a.divmod(4.0).map(&:to_a) },
      "frexp" => ->(a) { Cumo::NMath.frexp(a).map(&:to_a) },
      "modf" => ->(a) { a.modf.map(&:to_a) },
    }

    views.each do |what, take|
      view = take.call(src)
      flat = view.copy
      assert_equal(flat.to_a, view.to_a, "#{what} itself")
      ops.each do |op, f|
        want = f.call(flat)
        got = f.call(view)
        assert_equal(want.is_a?(Array) ? want : want.to_a,
                     got.is_a?(Array) ? got : got.to_a, "#{op} of #{what}")
      end
    end

    # fill and seq write through the view, so the elements outside it must be
    # left alone and the ones inside must all be reached
    views.each do |what, take|
      cells = take.call(Cumo::DFloat.cast((0...(rows * cols)).to_a).reshape(rows, cols))
                  .to_a.flatten.map(&:to_i)

      dst = Cumo::DFloat.zeros(rows, cols)
      take.call(dst).fill(5.0)
      want = Array.new(rows * cols) { |i| cells.include?(i) ? 5.0 : 0.0 }
      assert_equal(want, dst.to_a.flatten, "fill #{what}")

      dst = Cumo::DFloat.zeros(rows, cols)
      take.call(dst).seq(2.0, 0.5)
      seen = cells.each_with_index.to_h { |cell, i| [cell, 2.0 + (0.5 * i)] }
      want = Array.new(rows * cols) { |i| seen.fetch(i, 0.0) }
      assert_equal(want, dst.to_a.flatten, "seq #{what}")
    end

    # a 5-d shape runs past the dimension-specialised kernels
    deep = [2, 2, 3, 2, 5]
    n = deep.reduce(:*)
    ys = Array.new(n) { |i| (i % 7) + 1.0 }
    a = Cumo::DFloat.cast(ys).reshape(*deep)
    assert_equal(ys.map { |x| x**2 }, (a**2.0).to_a.flatten)
    assert_equal(ys.map { |x| x.clamp(2.0, 5.0) }, a.clip(2.0, 5.0).to_a.flatten)
    assert_equal(a.transpose.copy.modf.map(&:to_a), a.transpose.modf.map(&:to_a))
    d = Cumo::DFloat.zeros(*deep)
    d.transpose.seq(1.0)
    assert_equal((0...n).map { |i| 1.0 + i }, d.transpose.to_a.flatten)

    # the error paths still fire from the kernel
    assert_raise(Cumo::NArray::OperationError) { src[true, 1..-2].clip(9.0, 1.0) }
    ints = Cumo::Int32.cast(xs.map(&:to_i)).reshape(rows, cols)
    assert_raise(ZeroDivisionError) { ints[true, 1..-2].divmod(0) }
  end

  def ints_of(narray)
    narray.to_a.map { |row| row.map(&:to_i) }
  end

  # Combines two nested arrays element by element, whatever their depth
  def zip_deep(a, b, &blk)
    if a.first.is_a?(Array)
      a.zip(b).map { |x, y| zip_deep(x, y, &blk) }
    else
      a.zip(b).map { |x, y| blk.call(x, y) }
    end
  end

  def map_deep(x, &blk)
    x.is_a?(Array) ? x.map { |y| map_deep(y, &blk) } : blk.call(x)
  end

  # Folds a nested array along one axis, so that a reduction can be checked
  # without asking another kernel for the answer
  def fold_axis(nested, axis, &blk)
    return nested.map { |sub| fold_axis(sub, axis - 1, &blk) } if axis.positive?
    nested.reduce { |a, b| a.is_a?(Array) ? zip_deep(a, b, &blk) : blk.call(a, b) }
  end

  def fold_axes(nested, axes, &blk)
    Array(axes).sort.reverse.inject(nested) { |acc, axis| fold_axis(acc, axis, &blk) }
  end

  # The same nesting with each leaf replaced by its place in the flattened
  # array, which is the index max_index and min_index answer with
  def deep_positions(nested, counter = [0])
    nested.map { |x| x.is_a?(Array) ? deep_positions(x, counter) : (counter[0] += 1) - 1 }
  end

  def flat_list(x)
    x.is_a?(Array) ? x.flatten : [x]
  end

  def assert_reductions(view, what, axes: nil)
    nested = view.to_a
    flat = nested.flatten
    shape = view.shape
    strides = shape.each_index.map { |i| shape[(i + 1)..].inject(1, :*) }
    positions = deep_positions(nested)
    axes ||= (0...view.ndim).map { |i| [i] } + [(0...view.ndim).to_a]

    axes.each do |ax|
      tag = "#{what} axis #{ax.inspect}"
      lo = fold_axes(nested, ax) { |x, y| x < y ? x : y }
      hi = fold_axes(nested, ax) { |x, y| x < y ? y : x }
      ptp = lo.is_a?(Array) ? zip_deep(hi, lo) { |x, y| x - y } : hi - lo

      assert_equal(flat_list(fold_axes(nested, ax) { |x, y| x + y }),
                   view.sum(axis: ax).to_a.flatten, "sum of #{tag}")
      assert_equal(flat_list(lo), view.min(axis: ax).to_a.flatten, "min of #{tag}")
      assert_equal(flat_list(hi), view.max(axis: ax).to_a.flatten, "max of #{tag}")
      assert_equal(flat_list(ptp), view.ptp(axis: ax).to_a.flatten, "ptp of #{tag}")

      got_lo, got_hi = view.minmax(axis: ax)
      assert_equal(flat_list(lo), got_lo.to_a.flatten, "minmax low of #{tag}")
      assert_equal(flat_list(hi), got_hi.to_a.flatten, "minmax high of #{tag}")

      at_hi = fold_axes(positions, ax) { |p, q| flat[p] < flat[q] ? q : p }
      at_lo = fold_axes(positions, ax) { |p, q| flat[q] < flat[p] ? q : p }
      assert_equal(flat_list(at_hi), view.max_index(axis: ax).to_a.flatten, "max_index of #{tag}")
      assert_equal(flat_list(at_lo), view.min_index(axis: ax).to_a.flatten, "min_index of #{tag}")

      next unless ax.size == 1

      along = ->(p) { (p / strides[ax.first]) % shape[ax.first] }
      assert_equal(flat_list(map_deep(at_hi, &along)),
                   view.argmax(axis: ax.first).to_a.flatten, "argmax of #{tag}")
      assert_equal(flat_list(map_deep(at_lo, &along)),
                   view.argmin(axis: ax.first).to_a.flatten, "argmin of #{tag}")
    end
  end

  def bit_list(narray)
    narray.to_a.flatten.map(&:to_i)
  end

  # An array of length total with the named positions set, so a fill can be
  # checked without asking another cumo call what it should be
  def bits_set(total, positions, value = 1)
    a = Array.new(total, value ^ 1)
    positions.each { |i| a[i] = value }
    a
  end

  test "flattening a Bit view that walks an axis backwards" do
    bit = ->(n) { Cumo::Bit.cast(Cumo::Int32.new(n).seq % 3).eq(0) }
    rows = ->(r, c) { (0...r * c).map { |i| (i % 3).zero? ? 1 : 0 }.each_slice(c).to_a }

    cases = {
      "reverse(0)" => [
        bit.(64).reshape(8, 8).reverse(0),
        rows.(8, 8).reverse,
      ],
      "transpose then reverse(1)" => [
        bit.(64).reshape(8, 8).transpose(1, 0).reverse(1),
        rows.(8, 8).transpose.map(&:reverse),
      ],
      "every other row of that" => [
        bit.(64).reshape(8, 8).transpose(1, 0).reverse(1)[(0...8).step(2), true],
        rows.(8, 8).transpose.map(&:reverse).each_slice(2).map(&:first),
      ],
      # long enough that the compaction takes more than one block
      "128x128 transpose then reverse(1)" => [
        bit.(128 * 128).reshape(128, 128).transpose(1, 0).reverse(1),
        rows.(128, 128).transpose.map(&:reverse),
      ],
    }

    cases.each do |what, (v, want)|
      flat = want.flatten
      ones = flat.each_index.select { |i| flat[i] == 1 }
      zeros = flat.each_index.select { |i| flat[i].zero? }

      assert_equal(want, v.to_a, "to_a of #{what}")
      assert_equal(flat, v.flatten.to_a, "flatten of #{what}")
      assert_equal(ones, v.flatten.where.to_a, "where of #{what}")
      idx1, idx0 = v.flatten.where2
      assert_equal(ones, idx1.to_a, "where2 ones of #{what}")
      assert_equal(zeros, idx0.to_a, "where2 zeros of #{what}")
      assert_equal(ones, Cumo::Int32.new(flat.size).seq[v.flatten].to_a, "mask of #{what}")
      each = []
      v.flatten.each { |x| each << x }
      assert_equal(flat, each, "each of #{what}")
    end

    v = bit.(64).reshape(8, 8).transpose(1, 0).reverse(1)
    v.flatten.store(Cumo::Int32.new(64).seq % 2)
    assert_equal((0...64).map { |i| i % 2 }, v.flatten.to_a, "store through the view")
  end

  test "Bit results reach every element of a view they cannot flatten" do
    # A Bit element is one bit, so its position and steps are bit counts and
    # the byte indexer cannot address it. Comparisons, the isnan family and the
    # Bit operators each ran once per row of a view before the bit indexer.
    rows = 9
    cols = 7
    xs = Array.new(rows * cols) { |i| ((i * 3) % 13) - 6.0 }
    src = Cumo::DFloat.cast(xs).reshape(rows, cols)
    other = Cumo::DFloat.cast(xs.rotate(5)).reshape(rows, cols)
    m1 = Cumo::Int32.cast(Array.new(rows * cols) { |i| i % 3 }).reshape(rows, cols).gt(1)
    m2 = Cumo::Int32.cast(Array.new(rows * cols) { |i| i % 4 }).reshape(rows, cols).gt(1)
    idx = [5, 0, 3, 8, 1]

    views = {
      "column slice" => ->(a) { a[true, 1...(cols - 1)] },
      "reversed" => ->(a) { a[true, (cols - 1).step(0, -1)] },
      "row stride" => ->(a) { a[0.step(rows - 1, 2), true] },
      "index view" => ->(a) { a[idx, true] },
      "transpose" => ->(a) { a.transpose },
    }

    views.each do |what, take|
      a = take.call(src)
      b = take.call(other)
      p1 = take.call(m1)
      p2 = take.call(m2)
      fa = a.copy
      fb = b.copy
      f1 = p1.copy
      f2 = p2.copy

      %i[gt ge lt le eq ne].each do |op|
        assert_equal(fa.send(op, fb).to_a, a.send(op, b).to_a, "#{op} of #{what}")
      end
      %i[isnan isinf isfinite signbit].each do |op|
        assert_equal(fa.send(op).to_a, a.send(op).to_a, "#{op} of #{what}")
      end
      # The Bit operators are checked against the elements Ruby sees rather
      # than against a copy: copy is the same template, so a copy taken the
      # wrong way would agree with an operator taken the wrong way
      w1 = p1.to_a
      w2 = p2.to_a
      assert_equal(zip_deep(w1, w2) { |u, v| u & v }, (p1 & p2).to_a, "and of #{what}")
      assert_equal(zip_deep(w1, w2) { |u, v| u | v }, (p1 | p2).to_a, "or of #{what}")
      assert_equal(zip_deep(w1, w2) { |u, v| u ^ v }, (p1 ^ p2).to_a, "xor of #{what}")
      assert_equal(zip_deep(w1, w1) { |u, _| u ^ 1 }, (~p1).to_a, "not of #{what}")
      assert_equal(w1.flatten.count(1), p1.count_true, "count_true of #{what}")
      assert_equal(w1, f1.to_a, "copy of #{what}")

      cells = take.call(Cumo::DFloat.cast((0...(rows * cols)).to_a).reshape(rows, cols))
                  .to_a.flatten.map(&:to_i)
      d = Cumo::Bit.new(rows, cols).fill(0)
      take.call(d).fill(1)
      assert_equal(Array.new(rows * cols) { |i| cells.include?(i) ? 1 : 0 }, d.to_a.flatten,
                   "Bit fill of #{what}")
    end

    # One dimension is addressed through the indexer's raw index rather than
    # its per-dimension indices, a path no two-dimensional view reaches
    len = 40
    ys = Array.new(len) { |i| ((i * 5) % 17) - 8.0 }
    flat = Cumo::DFloat.cast(ys)
    flat2 = Cumo::DFloat.cast(ys.rotate(3))
    bits1 = Cumo::Int32.cast(Array.new(len) { |i| i % 3 }).gt(1)
    bits2 = Cumo::Int32.cast(Array.new(len) { |i| i % 4 }).gt(1)

    one_d = {
      "step 3" => ->(a) { a[0.step(len - 1, 3)] },
      "reversed" => ->(a) { a[(len - 1).step(0, -1)] },
      "reversed by 2" => ->(a) { a[(len - 1).step(0, -2)] },
      "fancy" => ->(a) { a[[7, 2, 39, 0, 15, 15]] },
      "tail" => ->(a) { a[3..-4] },
    }

    one_d.each do |what, take|
      a = take.call(flat)
      b = take.call(flat2)
      p1 = take.call(bits1)
      p2 = take.call(bits2)

      assert_equal(a.copy.gt(b.copy).to_a, a.gt(b).to_a, "1-d gt of #{what}")
      assert_equal(a.copy.signbit.to_a, a.signbit.to_a, "1-d signbit of #{what}")
      w1 = p1.to_a
      w2 = p2.to_a
      assert_equal(w1.zip(w2).map { |u, v| u & v }, (p1 & p2).to_a, "1-d and of #{what}")
      assert_equal(w1.map { |u| u ^ 1 }, (~p1).to_a, "1-d not of #{what}")
      assert_equal(w1.count(1), p1.count_true, "1-d count_true of #{what}")
      assert_equal(w1, p1.copy.to_a, "1-d copy of #{what}")

      cells = take.call(Cumo::DFloat.cast((0...len).to_a)).to_a.map(&:to_i)
      d = Cumo::Bit.new(len).fill(0)
      take.call(d).fill(1)
      assert_equal(Array.new(len) { |i| cells.include?(i) ? 1 : 0 }, d.to_a, "1-d Bit fill of #{what}")
    end

    # a 5-d shape runs past the dimension-specialised kernels
    deep = [2, 2, 3, 2, 5]
    n = deep.reduce(:*)
    zs = Array.new(n) { |i| ((i * 7) % 11) - 5.0 }
    a = Cumo::DFloat.cast(zs).reshape(*deep)
    assert_equal(zs.map { |x| x > 0 ? 1 : 0 }, a.gt(0).to_a.flatten)
    assert_equal(a.transpose.copy.gt(0).to_a.flatten, a.transpose.gt(0).to_a.flatten)
    bd = Cumo::Int32.cast(Array.new(n) { |i| i % 3 }).reshape(*deep).gt(1)
    assert_equal(bd.transpose.to_a.flatten.map { |u| u ^ 1 }, (~bd.transpose).to_a.flatten)
  end

  test "Bit stores a Ruby Array into the bits of a view and no others" do
    # The store walked the bits from the host behind a device synchronization.
    # It also declared the step unsigned, which stopped CUMO_INIT_PTR_BIT_IDX
    # from leaving the position alone for a view that walks backwards, so a
    # reversed view starting past the first word walked below the array.
    [1, 31, 32, 33, 64, 65, 100].each do |n|
      vals = Array.new(n) { |i| (i * 7) % 3 == 0 ? 1 : 0 }
      assert_equal(vals, bit_list(Cumo::Bit.cast(vals)), "cast #{n}")

      a = Cumo::Bit.new(n).fill(1)
      a.store(vals[0, n / 2])
      assert_equal(vals[0, n / 2] + Array.new(n - n / 2, 0), bit_list(a), "source shorter than #{n}")

      a = Cumo::Bit.new(n).fill(0)
      a.store(vals + vals)
      assert_equal(vals, bit_list(a), "source longer than #{n}")
    end

    # a run that starts and ends inside a word
    # the last two are a whole number of words that does not start on one, the
    # shape the word-at-a-time path must not take
    [[3, 40], [31, 33], [32, 64], [0, 99], [63, 65], [3, 34], [33, 96]].each do |b, e|
      vals = Array.new(e - b + 1) { |i| i % 2 }
      a = Cumo::Bit.new(100).fill(0)
      a[b..e].store(vals)
      want = Array.new(100, 0)
      vals.each_with_index { |v, i| want[b + i] = v }
      assert_equal(want, bit_list(a), "#{b}..#{e}")
    end

    a = Cumo::Bit.new(8, 9).fill(0)
    a[true, 0.step(8, 3)].store(Array.new(8) { [1, 0, 1] })
    assert_equal(bits_set(72, (0...8).flat_map { |r| [r * 9, r * 9 + 6] }), bit_list(a), "column slice")

    rows = [3, 0, 5]
    a = Cumo::Bit.new(8, 9).fill(0)
    a[rows, true].store(rows.map { Array.new(9, 1) })
    assert_equal(bits_set(72, rows.flat_map { |r| (0...9).map { |j| r * 9 + j } }), bit_list(a), "index view")

    # a reversed view whose first bit is past the first word
    [10, 33, 70, 200].each do |n|
      vals = Array.new(n) { |i| i % 4 == 0 ? 1 : 0 }
      a = Cumo::Bit.new(n).fill(0)
      a[(n - 1).step(0, -1)].store(vals)
      want = Array.new(n)
      vals.each_with_index { |v, i| want[n - 1 - i] = v }
      assert_equal(want, bit_list(a), "reversed #{n}")
    end

    a = Cumo::Bit.new(70).fill(0)
    a[69.step(0, -3)].store(Array.new(24) { |i| i % 2 })
    want = Array.new(70, 0)
    24.times { |i| want[69 - i * 3] = i % 2 }
    assert_equal(want, bit_list(a), "reversed with a step")

    # a Range element expands, and what is left of the row is zeroed
    a = Cumo::Bit.new(8).fill(1)
    a.store([(0..3)])
    assert_equal([0, 1, 1, 1, 0, 0, 0, 0], bit_list(a), "Range")

    a = Cumo::Bit.new(6).fill(1)
    a.store([1, nil, 1])
    assert_equal([1, 0, 1, 0, 0, 0], bit_list(a), "nil")

    a = Cumo::Bit.new(8).fill(1)
    a.store([])
    assert_equal(Array.new(8, 0), bit_list(a), "empty")

    # an element of the Array that is a narray of its own
    a = Cumo::Bit.new(2, 10).fill(1)
    a.store([Cumo::Bit.cast([1, 0, 1]), Cumo::Bit.cast([0, 1])])
    assert_equal([1, 0, 1] + Array.new(7, 0) + [0, 1] + Array.new(8, 0), bit_list(a), "sub-narray")

    # an index array on the innermost dimension, which the loop hands to the
    # store itself rather than walking outside it
    order = [7, 2, 5, 0, 8]
    a = Cumo::Bit.new(3, 9).fill(0)
    a[true, order].store(Array.new(3) { |r| Array.new(order.size) { |j| (r + j) % 2 } })
    want = Array.new(27, 0)
    3.times { |r| order.each_with_index { |col, j| want[r * 9 + col] = (r + j) % 2 } }
    assert_equal(want, bit_list(a), "index on the innermost axis")

    a = Cumo::Bit.new(3, 9).fill(1)
    a[true, order].store(Array.new(3) { [1, 0] })
    want = Array.new(27, 1)
    3.times { |r| order.each_with_index { |col, j| want[r * 9 + col] = (j < 2 ? [1, 0][j] : 0) } }
    assert_equal(want, bit_list(a), "index on the innermost axis, rows shorter than it")

    # the zero fill of a row shorter than the destination goes through the
    # index array as well
    a = Cumo::Bit.new(8, 9).fill(1)
    a[[3, 0], true].store([[1, 0, 1], [0, 1]])
    want = Array.new(72, 1)
    [1, 0, 1, 0, 0, 0, 0, 0, 0].each_with_index { |v, j| want[3 * 9 + j] = v }
    [0, 1, 0, 0, 0, 0, 0, 0, 0].each_with_index { |v, j| want[j] = v }
    assert_equal(want, bit_list(a), "index view with rows shorter than the destination")
  end

  test "Bit#fill reaches the bits of a view and no others" do
    # fill was the last host loop that a plain Cumo::Bit.new(n).fill(1) ran
    # into. It synchronized with the device and wrote the words from the CPU,
    # which left the pages there for the next kernel to fault back.
    [1, 31, 32, 33, 70, 200].each do |n|
      a = Cumo::Bit.new(n).fill(0)
      a.fill(1)
      assert_equal(Array.new(n, 1), bit_list(a), "whole #{n}")
      a.fill(0)
      assert_equal(Array.new(n, 0), bit_list(a), "whole #{n} back to zero")
    end

    # a run that starts and ends inside a word, so the words at either end are
    # shared with elements the fill must not touch
    [[3, 40], [31, 33], [32, 64], [0, 99], [63, 65]].each do |b, e|
      a = Cumo::Bit.new(100).fill(0)
      a[b..e].fill(1)
      assert_equal(bits_set(100, (b..e).to_a), bit_list(a), "#{b}..#{e}")

      a = Cumo::Bit.new(100).fill(1)
      a[b..e].fill(0)
      assert_equal(bits_set(100, (b..e).to_a, 0), bit_list(a), "#{b}..#{e} to zero")
    end

    a = Cumo::Bit.new(8, 9).fill(0)
    a[true, 0.step(8, 3)].fill(1)
    assert_equal(bits_set(72, (0...8).flat_map { |r| [0, 3, 6].map { |c| r * 9 + c } }),
                 bit_list(a), "column slice")

    # rows of an index view share a word with rows outside it
    rows = [3, 0, 5]
    a = Cumo::Bit.new(8, 9).fill(0)
    a[rows, true].fill(1)
    assert_equal(bits_set(72, rows.flat_map { |r| (0...9).map { |c| r * 9 + c } }),
                 bit_list(a), "index view")

    a = Cumo::Bit.new(70).fill(0)
    a[60.step(10, -1)].fill(1)
    assert_equal(bits_set(70, (10..60).to_a), bit_list(a), "reversed")

    a = Cumo::Bit.new(3, 5, 7).fill(0)
    a[true, 2, true].fill(1)
    assert_equal(bits_set(105, (0...3).flat_map { |p| (0...7).map { |c| p * 35 + 14 + c } }),
                 bit_list(a), "3-d row of every plane")

    assert_raise(ArgumentError) { Cumo::Bit.new(4).fill(2) }
  end

  test "storing an Array of narrays zeroes the rest of each row" do
    # The zero fill was placed one whole sub-narray past where it belonged: the
    # branch that copies the sub-narray advanced the pointer, and the kernel it
    # launches was then handed the same offset a second time. On the last row
    # that runs off the end of the array, which Ruby cannot see; what it can see
    # is that the fill lands in the row after the one it belongs to.
    rows = 3
    cols = 7
    dtypes = [Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::SFloat, Cumo::DFloat, Cumo::RObject]

    dtypes.each do |dtype|
      whole = [dtype.new(cols).seq, dtype[1, 2, 3], dtype[4, 5]]
      want = [[0, 1, 2, 3, 4, 5, 6], [1, 2, 3, 0, 0, 0, 0], [4, 5, 0, 0, 0, 0, 0]]

      dst = dtype.new(rows, cols).fill(9)
      dst.store(whole)
      assert_equal(want, ints_of(dst), "#{dtype} sub-narray rows")

      # the same rows as a Ruby Array take the other branch, which never
      # advanced and so has to keep working unchanged
      dst = dtype.new(rows, cols).fill(9)
      dst.store([[0, 1, 2, 3, 4, 5, 6], [1, 2, 3], [4, 5]])
      assert_equal(want, ints_of(dst), "#{dtype} Array rows")

      dst = dtype.new(rows, cols).fill(9)
      dst[true, (cols - 1).step(0, -1)].store(whole)
      assert_equal([[6, 5, 4, 3, 2, 1, 0], [0, 0, 0, 0, 3, 2, 1], [0, 0, 0, 0, 0, 5, 4]],
                   ints_of(dst), "#{dtype} reversed destination")

      dst = dtype.new(rows, cols).fill(9)
      dst.store([dtype[1, 2, 3], nil, dtype[4, 5]])
      assert_equal([[1, 2, 3, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0], [4, 5, 0, 0, 0, 0, 0]],
                   ints_of(dst), "#{dtype} nil row")

      dst = dtype.new(rows, cols).fill(9)
      dst.store([dtype[1, 2, 3], 5, dtype[4, 5]])
      assert_equal([[1, 2, 3, 0, 0, 0, 0], [5, 0, 0, 0, 0, 0, 0], [4, 5, 0, 0, 0, 0, 0]],
                   ints_of(dst), "#{dtype} scalar row")

      # a sub-narray longer than the row fills it and nothing else
      dst = dtype.new(2, 3).fill(9)
      dst.store([dtype.new(6).seq, dtype.new(5).seq])
      assert_equal([[0, 1, 2], [0, 1, 2]], ints_of(dst), "#{dtype} row shorter than the sub-narray")
    end
  end

  test "median takes the middle of every row, whatever the axis" do
    # The expectations are worked out in Ruby, and the values stay small so that
    # the average of the middle two cannot overflow the narrower integer types.
    rows = 12
    cols = 25
    xs = Array.new(rows * cols) { |i| (i * 37) % 53 }
    middle = lambda do |vals, int|
      sorted = vals.sort
      n = sorted.size
      return sorted[(n - 1) / 2] if n.odd?

      pair = sorted[(n / 2) - 1] + sorted[n / 2]
      int ? pair / 2 : pair / 2.0
    end

    [Cumo::Int8, Cumo::Int32, Cumo::UInt8, Cumo::UInt32, Cumo::SFloat, Cumo::DFloat].each do |dtype|
      int = dtype != Cumo::SFloat && dtype != Cumo::DFloat
      src = dtype.cast(xs).reshape(rows, cols)
      table = src.to_a.map { |r| r.map(&:to_i) }

      assert_equal([middle.call(table.flatten, int)], src.median.to_a, "#{dtype} flat")
      assert_equal(table.map { |r| middle.call(r, int) }, src.median(axis: 1).to_a, "#{dtype} axis 1")
      assert_equal(table.transpose.map { |r| middle.call(r, int) }, src.median(axis: 0).to_a, "#{dtype} axis 0")
      assert_equal(table.map { |r| [middle.call(r, int)] }, src.median(axis: 1, keepdims: true).to_a,
                   "#{dtype} keepdims")

      view = src[true, 0.step(cols - 1, 3)]
      assert_equal(view.to_a.map { |r| middle.call(r.map(&:to_i), int) }, view.median(axis: 1).to_a,
                   "#{dtype} column slice")

      cube = dtype.cast(xs[0, 2 * 5 * 3]).reshape(2, 5, 3)
      want = map_deep(cube.to_a, &:to_i).map { |plane| plane.transpose.map { |r| middle.call(r, int) } }
      assert_equal(want, cube.median(axis: 1).to_a, "#{dtype} 3-d axis 1")

      # an odd row length takes the other branch
      odd = dtype.cast(xs[0, rows * (cols - 2)]).reshape(rows, cols - 2)
      assert_equal(odd.to_a.map { |r| middle.call(r.map(&:to_i), int) }, odd.median(axis: 1).to_a,
                   "#{dtype} odd row length")
    end

    # trailing NaNs are dropped before the middle is taken, which is what numo
    # 0.9 does; numo-narray-alt lost that in a rewrite and answers 3.0 here
    nan = Float::NAN
    [Cumo::SFloat, Cumo::DFloat].each do |dtype|
      assert_equal([2.0], dtype.cast([3.0, nan, 1.0, nan, 2.0]).median.to_a, "#{dtype} NaN dropped")
      assert(dtype.cast([nan, nan]).median.to_a.first.nan?, "#{dtype} all NaN")
      assert_equal([5.0], dtype.cast([5.0]).median.to_a, "#{dtype} one element")
    end
  end

  test "a copy of a transposed view holds every element" do
    [[1, 1], [1, 5], [5, 1], [31, 33], [32, 32], [33, 31], [64, 96], [100, 100]].each do |rows, cols|
      src = Cumo::SFloat.new(cols, rows).seq
      want = src.to_a.transpose

      assert_equal(want, src.transpose.dup.to_a, "dup #{rows}x#{cols}")

      dst = Cumo::SFloat.new(rows, cols).fill(0)
      dst.store(src.transpose)
      assert_equal(want, dst.to_a, "store #{rows}x#{cols}")

      assert_equal(want, Cumo::DFloat.cast(src.transpose).to_a, "cast #{rows}x#{cols}")
    end

    cube = Cumo::SFloat.new(2, 3, 4).seq
    plane = lambda { |c, *axes| c.transpose(*axes).to_a }
    assert_equal(plane.call(cube, 2, 1, 0), cube.transpose.dup.to_a)
    assert_equal(plane.call(cube, 0, 2, 1), cube.transpose(0, 2, 1).dup.to_a)
  end

  test "an elementwise op with one transposed operand holds every element" do
    [[31, 33], [32, 32], [33, 31], [64, 96], [100, 100]].each do |rows, cols|
      lhs = Cumo::SFloat.new(cols, rows).seq
      rhs = Cumo::SFloat.new(rows, cols).seq(100)
      t = lhs.to_a.transpose
      r = rhs.to_a
      shape = "#{rows}x#{cols}"

      want = t.each_with_index.map { |row, i| row.each_with_index.map { |v, j| v + r[i][j] } }
      assert_equal(want, (lhs.transpose + rhs).to_a, "left #{shape}")
      assert_equal(want, (rhs + lhs.transpose).to_a, "right #{shape}")

      assert_equal(t.each_with_index.map { |row, i| row.each_with_index.map { |v, j| v - r[i][j] } },
                   (lhs.transpose - rhs).to_a, "sub #{shape}")
      assert_equal(r.each_with_index.map { |row, i| row.each_with_index.map { |v, j| v - t[i][j] } },
                   (rhs - lhs.transpose).to_a, "rsub #{shape}")

      dst = rhs.dup
      dst.inplace + lhs.transpose
      assert_equal(want, dst.to_a, "inplace #{shape}")
    end

    [Cumo::Int32, Cumo::Int64, Cumo::DFloat, Cumo::DComplex].each do |dtype|
      lhs = dtype.new(40, 40).seq
      rhs = dtype.new(40, 40).seq(7)
      t = lhs.to_a.transpose
      r = rhs.to_a
      assert_equal(t.each_with_index.map { |row, i| row.each_with_index.map { |v, j| v * r[i][j] } },
                   (lhs.transpose * rhs).to_a, "mul #{dtype}")
      assert_equal(r.each_with_index.map { |row, i| row.each_with_index.map { |v, j| v - t[i][j] } },
                   (rhs - lhs.transpose).to_a, "sub #{dtype}")
    end

    # ndloop normalizes the output to row-major, so a transposed output arrives
    # here as a transposed operand instead
    out = Cumo::SFloat.new(64, 64).seq
    view = out.transpose
    view.inplace + Cumo::SFloat.new(64, 64).fill(1)
    assert_equal(Cumo::SFloat.new(64, 64).seq.to_a.transpose.map { |r| r.map { |v| v + 1 } }, view.to_a)

    zeros = Cumo::Int32.new(40, 40).fill(0)
    assert_raise(ZeroDivisionError) { Cumo::Int32.new(40, 40).seq(1) / zeros.transpose }
  end

  test "a copy of a transposed view reaches past one grid of tiles" do
    # gridDim.y stops at 65535, which is 2**21 rows of tiles. Both sides have to
    # reach a tile or the copy takes the plain loop and never gets there. That
    # is 2**26 elements, more than an SFloat tells apart but well inside Int32.
    omit_unless_room(2)
    rows = 2_097_153
    cols = 32
    src = Cumo::Int32.new(cols, rows).seq
    got = src.transpose.dup

    assert_equal([rows, cols], got.shape)
    assert_equal((0...cols).map { |c| c * rows }, got[0, true].to_a)
    assert_equal((0...cols).map { |c| c * rows + rows - 1 }, got[rows - 1, true].to_a)
    assert_equal((0...cols).map { |c| c * rows + 1_048_576 }, got[1_048_576, true].to_a)
  end

  test "free refuses a frozen array" do
    a = Cumo::DFloat.new(3).seq
    a.freeze

    assert_raise(RuntimeError) { a.free }
    assert_equal([0.0, 1.0, 2.0], a.to_a)

    b = Cumo::DFloat.new(3).seq
    assert_true(b.free)
    assert_false(b.free)
    assert_raise(RuntimeError) { b.to_a }
  end

  test "a view waits for the index array its constructor queued" do
    n = 1 << 16
    a = Cumo::DFloat.new(n).seq
    idx = Array.new(n) { |i| n - 1 - i }

    # The copy that fills the index is queued, not finished, so reading one of
    # its elements has to wait for it however many times the device has settled
    # for other reasons since.
    10.times do
      v = a[idx]
      assert_equal([(n - 1).to_f], v[0].to_a)
      assert_equal([0.0], v[n - 1].to_a)
      assert_equal([1.0], v.reverse[1].to_a)
    end
  end

  test "no view holds an index array nobody owns" do
    out = run_child(<<~RUBY)
      require "cumo/narray"
      a = Cumo::DFloat.new(64, 4).seq
      idx = Array.new(64) { |i| 63 - i }
      v = a[idx, true]
      cube = Cumo::DFloat.new(64, 3, 3).seq[idx, true, true]
      col = a[true, 0]
      [v, v.reverse, v.reverse(1), v.transpose, v.view, v.swapaxes(0, 1),
       v.expand_dims(0), v.flatten, cube.diagonal, col[col > 30],
       a[Cumo::Int32.cast(idx), true], a.at([idx, [0] * 64])].each(&:to_a)
      5.times { GC.start }
      puts "done"
    RUBY
    assert_match(/^done$/, out)
    assert_no_match(/neither owns nor borrows/, out)
    assert_no_match(/failed to free device memory/, out)
  end

  test "a view that only passes an index through allocates nothing for it" do
    pool = Cumo::CUDA::MemoryPool
    a = Cumo::DFloat.new(1024, 4).seq
    idx = Array.new(1024) { |i| 1023 - i }
    v = a[idx, true]
    cube = Cumo::DFloat.new(1024, 3, 3).seq[idx, true, true]

    {
      "reverse(1)" => -> { v.reverse(1) },
      "diagonal" => -> { cube.diagonal },
      "transpose" => -> { v.transpose },
      "view" => -> { v.view },
    }.each do |name, op|
      3.times { op.call }
      3.times { GC.start }
      held = []
      before = pool.used_bytes
      20.times { held << op.call }
      assert_equal(0, pool.used_bytes - before, name)
    end

    # a view borrows every index or none, so one that turns a dimension around
    # builds the rest rather than holding the view it came from
    3.times { v.reverse(0) }
    3.times { GC.start }
    held = []
    before = pool.used_bytes
    20.times { held << v.reverse(0) }
    assert_operator(pool.used_bytes - before, :>, 0)
  end

  test "a view frees the index arrays it owns" do
    pool = Cumo::CUDA::MemoryPool
    a = Cumo::DFloat.new(1024, 4).seq
    idx = Array.new(1024) { |i| 1023 - i }
    col = a[true, 0]
    bit = col > 100
    cube = Cumo::DFloat.new(64, 64, 4).seq
    cidx = Array.new(64) { |i| 63 - i }

    {
      "aref" => -> { a[idx, true] },
      "aref by narray" => -> { a[Cumo::Int32.cast(idx), true] },
      "reverse" => -> { a[idx, true].reverse },
      "flatten" => -> { a[idx, true].flatten },
      "diagonal" => -> { cube[cidx, true, true].diagonal },
      "mask" => -> { col[bit] },
      "transpose" => -> { a[idx, true].transpose },
    }.each do |name, op|
      3.times { op.call }
      3.times { GC.start }
      before = pool.used_bytes
      60.times { op.call }
      3.times { GC.start }
      assert_operator(pool.used_bytes - before, :<, 1024 * 8 * 8, name)
    end
  end

  test "a derived view keeps the index arrays it borrows alive" do
    # The pool hands a freed index array straight back, so one that outlived its
    # owner still reads right. Turning the pool off makes the free real.
    out = run_child(<<~RUBY, env: { "CUMO_MEMORY_POOL" => "OFF" })
      require "cumo/narray"
      want = Cumo::DFloat.new(8, 4).seq[[3, 1, 0, 2, 3, 1, 0, 2], true].to_a
      diag = Cumo::DFloat.new(4, 3, 3).seq[[3, 1, 0, 2], true, true].diagonal.to_a
      held = {}
      5.times do
        v = Cumo::DFloat.new(8, 4).seq[[3, 1, 0, 2, 3, 1, 0, 2], true]
        held["view"] = v.view
        held["transpose"] = v.transpose
        held["swapaxes"] = v.swapaxes(0, 1)
        held["expand_dims"] = v.expand_dims(0)
        held["chain"] = v.transpose.view.transpose
        held["reverse"] = v.reverse(1)
        held["diagonal"] = Cumo::DFloat.new(4, 3, 3).seq[[3, 1, 0, 2], true, true].diagonal
        held["mixed"] = Cumo::DFloat.new(4, 3).seq[[3, 1, 0], [2, 0, 1]].reverse(0)
      end
      5.times { GC.start }
      Cumo::DFloat.new(1 << 16).seq
      5.times { GC.start }
      raise "view" unless held["view"].to_a == want
      raise "transpose" unless held["transpose"].to_a == want.transpose
      raise "swapaxes" unless held["swapaxes"].to_a == want.transpose
      raise "expand_dims" unless held["expand_dims"].to_a == [want]
      raise "chain" unless held["chain"].to_a == want
      raise "reverse" unless held["reverse"].to_a == want.map(&:reverse)
      raise "diagonal" unless held["diagonal"].to_a == diag
      raise "mixed" unless held["mixed"].to_a == [[2.0, 0.0, 1.0], [5.0, 3.0, 4.0], [11.0, 9.0, 10.0]]
      puts "ok"
    RUBY
    assert_match(/^ok$/, out)
  end

  test "reverse of a view an index array backs" do
    a = Cumo::DFloat.new(4, 3).seq
    v = a[[3, 1, 0], [2, 0, 1]]
    assert { v == [[11, 9, 10], [5, 3, 4], [2, 0, 1]] }
    assert { v.reverse == [[1, 0, 2], [4, 3, 5], [10, 9, 11]] }
    assert { v.reverse(0) == [[2, 0, 1], [5, 3, 4], [11, 9, 10]] }
    assert { v.reverse(1) == [[10, 9, 11], [4, 3, 5], [1, 0, 2]] }

    w = a[[3, 1, 0], true]
    assert { w.reverse == [[2, 1, 0], [5, 4, 3], [11, 10, 9]] }
    assert { w.reverse(0) == [[0, 1, 2], [3, 4, 5], [9, 10, 11]] }
    assert { w.reverse(1) == [[11, 10, 9], [5, 4, 3], [2, 1, 0]] }

    n = 1 << 16
    idx = Array.new(n) { |i| (i * 7 + 3) % n }
    assert_equal(idx.reverse.map(&:to_f), Cumo::DFloat.new(n).seq[idx].reverse.to_a)
  end

  test "reverse orders after the kernel that fills the index it reads" do
    n = 1 << 16
    idx = Array.new(n) { |i| n - 1 - i }
    r = Cumo::DFloat.new(n).seq[idx].reverse
    assert_equal((0...n).map(&:to_f), r.to_a)
  end

  # A host loop reads its staged copy again only once a write to device memory
  # is counted, and none of these launches a kernel to count it.
  sub_test_case "a block sees what it wrote without launching a kernel" do
    def walk(a, meth, &write)
      seen = []
      visit = lambda do |x|
        if write
          write.call
          write = nil
        end
        seen << x
        x
      end
      case meth
      when :each            then a.each { |x| visit.call(x) }
      when :each_with_index then a.each_with_index { |x, *| visit.call(x) }
      when :map             then a.map { |x| visit.call(x) }
      when :map_with_index  then a.map_with_index { |x, *| visit.call(x) }
      end
      seen
    end

    [Cumo::SFloat, Cumo::Int32].each do |dtype|
      [:each, :each_with_index, :map, :map_with_index].each do |meth|
        test "#{dtype}, store_binary, #{meth}" do
          bin = dtype.new(8).seq.to_binary
          y = dtype.new(8).fill(-1)
          assert_equal([-1, 1, 2, 3, 4, 5, 6, 7], walk(y, meth) { y.store_binary(bin) })
        end

        test "#{dtype}, an in-place cumsum, #{meth}" do
          y = dtype.new(8).fill(1)
          assert_equal([1, 2, 3, 4, 5, 6, 7, 8], walk(y, meth) { y.inplace.cumsum })
        end

        test "#{dtype}, an in-place map, #{meth}" do
          y = dtype.new(8).fill(-1)
          assert_equal([-1] + ([9] * 7), walk(y, meth) { y.inplace.map { |x| x + 10 } })
        end
      end
    end

    [:each, :each_with_index].each do |meth|
      test "Cumo::Bit, store_binary, #{meth}" do
        bin = [0b1111_1110].pack("C")
        y = Cumo::Bit.new(8).fill(0)
        assert_equal([0, 1, 1, 1, 1, 1, 1, 1], walk(y, meth) { y.store_binary(bin) })
      end
    end

    test "an in-place cumsum along each row" do
      y = Cumo::DFloat.new(2, 4).fill(1)
      assert_equal([1, 2, 3, 4, 1, 2, 3, 4], walk(y, :each_with_index) { y.inplace.cumsum(1) })
    end

    test "an in-place cumprod" do
      y = Cumo::SFloat[1, 2, 2, 2, 2, 2, 2, 2]
      assert_equal([1, 2, 4, 8, 16, 32, 64, 128], walk(y, :each_with_index) { y.inplace.cumprod })
    end

    test "an in-place map_with_index" do
      y = Cumo::SFloat.new(8).fill(-1)
      assert_equal([-1] + ([9] * 7), walk(y, :each_with_index) { y.inplace.map_with_index { |x, _i| x + 10 } })
    end

    test "an in-place map left by a raise" do
      y = Cumo::SFloat.new(8).fill(-1)
      seen = walk(y, :each_with_index) do
        n = 0
        y.inplace.map { |x| (n += 1) == 4 ? raise(StopIteration) : x + 10 }
      rescue StopIteration
        nil
      end
      assert_equal([-1, 9, 9, -1, -1, -1, -1, -1], seen)
    end
  end

  # A real operand of the complex type's precision is made complex as it is
  # read. The answer is the one casting it first gives, but for which bits a
  # NaN carries, which IEEE leaves open.
  sub_test_case "a complex and a real operand" do
    def same(a, b)
      floats, words = a.is_a?(Cumo::DComplex) ? ["D*", "q*"] : ["e*", "l*"]
      fa = a.to_binary.unpack(floats)
      fb = b.to_binary.unpack(floats)
      wa = a.to_binary.unpack(words)
      wb = b.to_binary.unpack(words)
      a.class == b.class && a.shape == b.shape && wa.each_index.all? { |i| wa[i] == wb[i] || (fa[i].nan? && fb[i].nan?) }
    end

    special = [0.0, -0.0, 1.0, -1.0, Float::INFINITY, -Float::INFINITY, Float::NAN, 1e-40, 1e-310, 3.0e38, 0.5, -7.25]

    [[Cumo::SComplex, Cumo::SFloat], [Cumo::DComplex, Cumo::DFloat]].each do |ck, rk|
      %w[+ - * /].each do |op|
        test "#{ck} #{op} #{rk} and back, over special values" do
          zs = special.product(special).map { |a, b| Complex(a, b) }
          z = ck.cast(zs).reshape(zs.size, 1)
          x = rk.cast(special).reshape(1, special.size)
          assert { same(z.send(op, x), z.send(op, ck.cast(x))) }
          assert { same(x.send(op, z), ck.cast(x).send(op, z)) }
        end

        test "#{ck} #{op} #{rk} over views, broadcasts and in place" do
          z = ck.new(5, 8).rand - Complex(0.5, 0.5)
          x = rk.new(8, 5).rand + 0.5
          [[z, x.transpose], [z[(0..).step(2), true], x[true, (0..).step(2)].transpose.reverse(0)],
           [z, x[0, true].reshape(5, 1)], [z, x[true, 1]], [z[1, true], x[true, 2]],
           [z[[4, 0, 4], true], x.transpose[[4, 0, 4], true]], [z, rk.cast(2.5)],
           [z[0, true], x.transpose], [z.sum, x]].each do |a, b|
            assert { same(a.send(op, b), a.send(op, ck.cast(b))) }
            assert { same(b.send(op, a), ck.cast(b).send(op, a)) }
          end
          y = z.dup
          w = z.dup
          y.inplace.send(op, x.transpose)
          w.inplace.send(op, ck.cast(x.transpose))
          assert { same(y, w) }
          y = z.dup
          w = z.dup
          v = y.inplace
          assert_same(v, x.transpose.send(op, v))
          ck.cast(x.transpose).send(op, w.inplace)
          assert { same(y, w) }
        end
      end

      # In a fresh interpreter, so that the counting cast stays out of the suite.
      test "#{ck} and #{rk} cast neither operand" do
        script = <<~RUBY
          require "cumo/narray"
          casts = 0
          #{ck}.singleton_class.prepend(Module.new { define_method(:cast) { |*a| casts += 1; super(*a) } })
          z = #{ck}.new(4).seq
          x = #{rk}.new(4).seq + 1
          [z + x, z - x, z * x, z / x, x + z, x - z, x * z, x / z]
          print casts
        RUBY
        assert_equal("0", run_child(script))
      end

      test "#{ck} and #{rk} of other shapes name them in the order written" do
        z = ck.new(3).seq
        x = rk.new(4).seq
        want = assert_raise(Cumo::NArray::ShapeError) { ck.cast(x) + z }.message
        assert_equal(want, assert_raise(Cumo::NArray::ShapeError) { x + z }.message)
        want = assert_raise(Cumo::NArray::ShapeError) { z + ck.cast(x) }.message
        assert_equal(want, assert_raise(Cumo::NArray::ShapeError) { z + x }.message)
      end
    end
  end

  sub_test_case "a host loop writing in place" do
    [:map, :map_with_index].each do |meth|
      test "#{meth} over a view that visits an element twice reads its own write" do
        y = Cumo::DFloat[0, 10]
        view = y[[0, 1, 0, 1, 0]]
        meth == :map ? view.inplace.map { |x| x + 1 } : view.inplace.map_with_index { |x, _i| x + 1 }
        assert_equal([3.0, 12.0], y.to_a)
      end

      # The writes are counted as they are made, not when the loop ends, which
      # an Enumerator does not reach here.
      test "#{meth} paused by an Enumerator shows what it wrote to each" do
        y = Cumo::SFloat.new(4).fill(-1)
        e = y.inplace.to_enum(meth)
        seen = []
        y.each_with_index do |x, i|
          if i.zero?
            e.next
            [100, 101, 102].each do |v|
              e.feed(v)
              e.next
            end
          end
          seen << x
        end
        # Left paused, the loop would keep its staging until the process ends.
        loop do
          e.feed(0)
          e.next
        end
        assert_equal([-1, 101, 102, -1], seen)
      end
    end
  end

  # Elements copied one at a time after a write give way to copying the rest
  # of the row, or of the array, at once.
  sub_test_case "a block sees what it wrote ahead of the element it is at" do
    def walk(shape, writes_at)
      y = Cumo::DFloat.new(*shape).seq
      want = (0...y.size).map(&:to_f)
      seen = []
      k = 0
      y.each_with_index do |x, *|
        if writes_at.call(k) && k + 1 < y.size
          y[(k + 1)..] = -k - 1
          ((k + 1)...y.size).each { |m| want[m] = -k - 1.0 }
        end
        seen << x
        k += 1
      end
      [want, seen]
    end

    [[1000], [1000, 1], [20, 50]].each do |shape|
      {
        "once" => ->(k) { k.zero? }, "twice" => ->(k) { [0, 500].include?(k) },
        "every 100" => ->(k) { (k % 100).zero? }, "every other" => ->(k) { k.even? },
        "every" => ->(_k) { true }
      }.each do |name, writes_at|
        test "#{shape}, #{name}" do
          want, seen = walk(shape, writes_at)
          assert_equal(want, seen)
        end
      end
    end
  end

  sub_test_case "a block sees what it wrote into the array it walks" do
    def walk(a, meth)
      seen = []
      i = 0
      case meth
      when :each            then a.each { |x| seen << Integer(x); a[i + 1] = 0 if i == 0; i += 1 }
      when :each_with_index then a.each_with_index { |x, j| seen << Integer(x); a[j + 1] = 0 if j == 0 }
      when :map             then a.map { |x| seen << Integer(x); a[i + 1] = 0 if i == 0; i += 1; x }
      when :map_with_index  then a.map_with_index { |x, j| seen << Integer(x); a[j + 1] = 0 if j == 0; x }
      end
      seen
    end

    def walk_result(a, meth)
      case meth
      when :map            then a.map { |x| x + 1 }
      when :map_with_index then a.map_with_index { |x, _j| x + 1 }
      end
    end

    [Cumo::Int32, Cumo::DFloat].each do |dtype|
      [:each, :each_with_index, :map, :map_with_index].each do |meth|
        test "#{dtype}, #{meth}" do
          assert_equal([1, 0, 1, 1], walk(dtype[1, 1, 1, 1], meth))
        end
      end
    end

    [:each, :each_with_index].each do |meth|
      test "Cumo::Bit, #{meth}" do
        assert_equal([1, 0, 1, 1], walk(Cumo::Bit[1, 1, 1, 1], meth))
      end
    end

    [Cumo::Int32, Cumo::DFloat].each do |dtype|
      [:map, :map_with_index].each do |meth|
        test "#{dtype}, #{meth} answers what the block returned" do
          a = dtype[1, 1, 1, 1]
          assert_equal([2, 2, 2, 2], walk_result(a, meth).to_a.map { |x| Integer(x) })
        end

        test "#{dtype}, #{meth} in place keeps the block's write" do
          a = dtype.cast([1] * 8)
          i = 0
          if meth == :map
            a.inplace.map { |x| a[i] = 9; i += 1; x }
          else
            a.inplace.map_with_index { |x, j| a[j] = 9; x }
          end
          assert_equal([1] * 8, a.to_a.map { |x| Integer(x) })
        end
      end
    end
  end

  test "median(nan: true) answers NaN wherever a NaN sits" do
    nan = Float::NAN
    [Cumo::SFloat, Cumo::DFloat, Cumo::HFloat].each do |dtype|
      (2..7).each do |len|
        (0...len).each do |pos|
          src = (1..len).map(&:to_f)
          src[pos] = nan
          assert(dtype[*src].median(nan: true).to_a.first.nan?, "#{dtype} len=#{len} pos=#{pos}")
        end
      end
      assert_equal([3.0], dtype[1, 2, 3, 4, 5].median(nan: true).to_a, "#{dtype} no NaN, odd")
      assert_equal([2.5], dtype[1, 2, 3, 4].median(nan: true).to_a, "#{dtype} no NaN, even")
    end
  end

  test "median(nan: true) reduces a row of a view on its own" do
    nan = Float::NAN
    a = Cumo::DFloat[[1, 2, nan], [4, 5, 6], [nan, nan, nan]]
    got = a.median(axis: 1, nan: true).to_a
    assert_equal([true, false, true], got.map { |x| x.nan? })
    assert_equal(5.0, got[1])
    assert_equal([true, true, true], a.median(axis: 0, nan: true).to_a.map(&:nan?))

    assert_equal([5.0, 1.5], a[[1, 0], true].median(axis: 1).to_a)
    assert_equal([5.0, true], [a[[1, 0], true].median(axis: 1, nan: true).to_a.first,
                               a[[1, 0], true].median(axis: 1, nan: true).to_a.last.nan?])
    assert_equal([1.5, 4.5], a[0..1, 0..1].median(axis: 1, nan: true).to_a)

    back = Cumo::DFloat[[1, 2, nan], [4, 5, 6]][true, [2, 1, 0]]
    assert_equal([1.5, 5.0], back.median(axis: 1).to_a)
    assert_equal([true, false], back.median(axis: 1, nan: true).to_a.map { |x| x.nan? })
    assert(a[true, 1].median(nan: true).to_a.first.nan?)
    assert_equal([3.5], a[true, 1].median.to_a)
  end

  test "median of a long row with one NaN" do
    a = Cumo::DFloat.new(20_000).seq
    a[12_345] = Float::NAN
    assert_equal([9999.0], a.median.to_a)
    assert(a.median(nan: true).to_a.first.nan?)
  end

  # Where each element of a row sits once the row is in order, ties left in the
  # order they came and NaN last. The kernel's radix sort is stable, so this is
  # an exact expectation rather than one of several valid answers.
  def sort_index_expect(view, axis)
    flat = view.to_a.flatten
    shape = view.shape
    strides = shape.each_index.map { |i| shape[(i + 1)..].inject(1, :*) }
    rank = ->(p) { [flat[p].is_a?(Float) && flat[p].nan? ? 1 : 0, flat[p].is_a?(Float) && flat[p].nan? ? 0 : flat[p]] }
    want = Array.new(flat.size)
    flat.each_index.group_by { |p|
      shape.each_index.reject { |d| axis.include?(d) }.map { |d| (p / strides[d]) % shape[d] }
    }.each_value do |row|
      order = row.sort_by.with_index { |p, i| rank.call(p) + [i] }
      row.each_with_index { |p, i| want[p] = order[i] }
    end
    want
  end

  def assert_sort_index(view, what, axes: nil, nan: false)
    axes ||= (0...view.ndim).map { |i| [i] } + [(0...view.ndim).to_a]
    axes.each do |axis|
      kw = nan ? { nan: true } : {}
      got = axis.size == view.ndim ? view.sort_index(**kw) : view.sort_index(axis: axis, **kw)
      assert_equal(sort_index_expect(view, axis), got.to_a.flatten,
                   "#{what} sort_index axis #{axis.inspect}#{nan ? " nan:true" : ""}")
    end
  end

  # sort, sort_index and median address their rows with the accessor for the
  # rank at hand, one apiece up to eight. Nothing above two dimensions reached
  # them, and a view is what makes the rank visible: a contiguous array of any
  # rank is flat and takes a different path.
  test "sort, sort_index and median answer the same over a view of any rank" do
    [[7, 9], [3, 4, 5], [2, 3, 2, 4], [2, 2, 2, 2, 3]].each do |shape|
      n = shape.reduce(:*)
      wide = shape[0..-2] + [shape[-1] * 2]
      base = Cumo::SFloat.cast((0...(n * 2)).to_a.shuffle(random: Random.new(11))).reshape(*wide)
      v = base[*([true] * (shape.size - 1)), 0...shape[-1]]
      axis = shape.size - 1
      rows = v.to_a.flatten.each_slice(shape[-1]).to_a

      assert_equal(rows.map(&:sort).flatten, v.sort(axis: axis).to_a.flatten, "sort #{shape.inspect}")

      picked = v.sort_index(axis: axis).to_a.flatten
      flat = v.to_a.flatten
      assert_equal(rows.map(&:sort).flatten, picked.map { |i| flat[i] }, "sort_index #{shape.inspect}")

      want = rows.map { |r| t = r.sort; t.size.odd? ? t[t.size / 2] : (t[t.size / 2 - 1] + t[t.size / 2]) / 2.0 }
      assert_equal(want, v.median(axis: axis).to_a.flatten, "median #{shape.inspect}")

      copy = v.dup
      copy.inplace.sort(axis: axis)
      assert_equal(rows.map(&:sort).flatten, copy.to_a.flatten, "inplace sort #{shape.inspect}")
    end
  end

  test "sort orders every row, whatever the axis and the layout" do
    # The sort ran on the host, one row at a time, behind a device
    # synchronization. The expectations are sorted in Ruby rather than taken
    # from another cumo call.
    rows = 12
    cols = 25
    n = rows * cols
    xs = Array.new(n) { |i| ((i * 37) % 101) - 50 }
    int_types = [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::UInt32]

    (int_types + [Cumo::SFloat, Cumo::DFloat]).each do |dtype|
      vals = dtype == Cumo::UInt8 || dtype == Cumo::UInt32 ? xs.map(&:abs) : xs
      src = dtype.cast(vals).reshape(rows, cols)
      table = src.to_a.map { |r| r.map(&:to_i) }

      assert_equal(table.flatten.sort, ints_of(src.sort).flatten, "#{dtype} flat")
      assert_equal(table.map(&:sort), ints_of(src.sort(axis: 1)), "#{dtype} axis 1")
      assert_equal(table.transpose.map(&:sort).transpose, ints_of(src.sort(axis: 0)), "#{dtype} axis 0")

      # a view the rows of which are not laid out end to end
      view = src[true, 0.step(cols - 1, 3)]
      assert_equal(view.to_a.map { |r| r.map(&:to_i).sort }, ints_of(view.sort(axis: 1)), "#{dtype} column slice")

      rev = src[(rows - 1).step(0, -1), true]
      assert_equal(rev.to_a.map { |r| r.map(&:to_i).sort }, ints_of(rev.sort(axis: 1)), "#{dtype} reversed rows")

      idx = src[[7, 0, 4, 11, 2], true]
      assert_equal(idx.to_a.map { |r| r.map(&:to_i).sort }, ints_of(idx.sort(axis: 1)), "#{dtype} index view")

      # sorted in place there is nowhere but the index array to put the answer
      fresh = dtype.cast(vals).reshape(rows, cols)
      fresh[[7, 0, 4, 11, 2], true].inplace.sort(axis: 1)
      assert_equal(idx.to_a.map { |r| r.map(&:to_i).sort },
                   ints_of(fresh[[7, 0, 4, 11, 2], true]), "#{dtype} index view in place")
      assert_equal(ints_of(src[[1, 3, 5, 6, 8, 9, 10], true]),
                   ints_of(fresh[[1, 3, 5, 6, 8, 9, 10], true]), "#{dtype} rows outside the index view")

      # a 3-d shape, and an axis that is neither the first nor the last
      cube = dtype.cast(vals[0, 2 * 5 * 3]).reshape(2, 5, 3)
      want = map_deep(cube.to_a, &:to_i).map { |plane| plane.transpose.map(&:sort).transpose }
      assert_equal(want, map_deep(cube.sort(axis: 1).to_a, &:to_i), "#{dtype} 3-d axis 1")
    end

    # every NaN sorts last whatever its sign, and -0.0 sorts below +0.0
    nan = Float::NAN
    neg_nan = Float::INFINITY - Float::INFINITY
    [Cumo::SFloat, Cumo::DFloat].each do |dtype|
      got = dtype.cast([3.0, nan, 1.0, neg_nan, 2.0]).sort.to_a
      assert_equal([1.0, 2.0, 3.0], got[0, 3], "#{dtype} NaN last")
      assert(got[3].nan? && got[4].nan?, "#{dtype} NaN last")

      zeros = dtype.cast([0.0, -1.0, -0.0, 1.0]).sort.to_a
      assert_equal([-1.0, 0.0, 0.0, 1.0], zeros, "#{dtype} signed zero")
      assert_equal([1, 1, 0, 0], zeros.map { |x| (1.0 / x).negative? ? 1 : 0 }, "#{dtype} signed zero order")
    end

    # The keys are made per width, so every float type is checked, with its NaNs
    # written as bits since a cast from Ruby need not keep the sign of one.
    {
      Cumo::DFloat => ["Q<", 0x7ff8000000000000, 0xfff8000000000000],
      Cumo::SFloat => ["L<", 0x7fc00000, 0xffc00000],
      Cumo::HFloat => ["S<", 0x7e00, 0xfe00],
      Cumo::BFloat => ["S<", 0x7fc0, 0xffc0],
    }.each do |dtype, (pack, pos_nan, neg_nan_bits)|
      inf = Float::INFINITY
      bits = dtype.cast([2.0, -inf, 0.0, -0.0, inf, 0.0, -2.0, 0.0]).to_binary.unpack("#{pack}*")
      bits[2] = neg_nan_bits
      bits[5] = pos_nan
      sorted = dtype.from_binary(bits.pack("#{pack}*")).sort
      got = sorted.to_a
      assert_equal([-inf, -2.0, 0.0, 0.0, 2.0, inf], got[0, 6], "#{dtype} order")
      assert_equal([1, 0], got[2, 2].map { |x| (1.0 / x).negative? ? 1 : 0 }, "#{dtype} signed zero order")
      assert_equal([neg_nan_bits, pos_nan].sort, sorted.to_binary.unpack("#{pack}*")[6, 2].sort, "#{dtype} NaNs last")
    end

    # nan:true asks for the order the default already produces. Its comparator
    # answered -1 for a NaN against anything, so the partition took elements
    # other than the NaN to the wrong side.
    [Cumo::SFloat, Cumo::DFloat, Cumo::HFloat].each do |dtype|
      got = dtype[9, 8, 7, nan, 6, 5, 4, 3, 2, 1].sort(nan: true).to_a
      assert_equal(10, got.size, "#{dtype} nan:true length")
      assert_equal((1..9).map(&:to_f), got[0, 9], "#{dtype} nan:true")
      assert(got[9].nan?, "#{dtype} nan:true NaN last")

      src = dtype.cast([[3.0, nan, 1.0], [neg_nan, 2.0, nan]])
      assert_equal([[1.0, 3.0, :nan], [2.0, :nan, :nan]],
                   map_deep(src.sort(axis: 1, nan: true).to_a) { |x| x.nan? ? :nan : x },
                   "#{dtype} nan:true along an axis")
    end

    assert_equal([1, 2, 3], Cumo::Int32[3, 1, 2].sort.to_a, "smallest case")
    assert_equal([7], Cumo::Int32[7].sort.to_a, "one element")
  end

  # Horner from Ruby, so the expectation does not come from another cumo call.
  # A coefficient is either one number or a value per element.
  def poly_expect(values, coefs)
    values.each_with_index.map do |x, i|
      cs = coefs.map { |c| c.is_a?(Array) ? c[i] : c }
      cs.empty? ? x : cs.reverse.reduce { |y, c| y * x + c }
    end
  end

  test "sort_index says where every element of a row came from" do
    # The sort ran on the host, one row at a time, behind a device
    # synchronization, and it read the array through its own index array, which
    # the indexer loop cannot address.
    rows = 12
    cols = 25
    n = rows * cols
    xs = Array.new(n) { |i| ((i * 37) % 101) - 50 }
    int_types = [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::UInt32]

    (int_types + [Cumo::SFloat, Cumo::DFloat]).each do |dtype|
      vals = dtype == Cumo::UInt8 || dtype == Cumo::UInt32 ? xs.map(&:abs) : xs
      src = dtype.cast(vals).reshape(rows, cols)
      assert_sort_index(src, dtype.to_s)
      assert_sort_index(src[true, 0.step(cols - 1, 3)], "#{dtype} column slice")
      assert_sort_index(src[(rows - 1).step(0, -1), true], "#{dtype} reversed rows")
      assert_sort_index(src[[7, 0, 4, 11, 2], true], "#{dtype} index view")

      cube = dtype.cast(vals[0, 2 * 5 * 3]).reshape(2, 5, 3)
      assert_sort_index(cube, "#{dtype} 3-d", axes: [[0], [1], [2], [0, 1], [1, 2], [0, 1, 2]])
    end

    # every NaN sorts last whatever its sign, and -0.0 sorts below +0.0
    nan = Float::NAN
    neg_nan = Float::INFINITY - Float::INFINITY
    [Cumo::SFloat, Cumo::DFloat].each do |dtype|
      got = dtype.cast([3.0, nan, 1.0, neg_nan, 2.0]).sort_index.to_a
      assert_equal([2, 4, 0], got[0, 3], "#{dtype} NaN last")
      assert_equal([1, 3], got[3, 2].sort, "#{dtype} NaN last")

      assert_equal([1, 2, 0, 3], dtype.cast([0.0, -1.0, -0.0, 1.0]).sort_index.to_a,
                   "#{dtype} signed zero")
    end

    # nan:true asks for the order the default already produces
    assert_equal([2, 3, 0, 1], Cumo::DFloat[3.0, nan, 1.0, 2.0].sort_index(nan: true).to_a,
                 "nan:true")
    [Cumo::SFloat, Cumo::DFloat, Cumo::HFloat].each do |dtype|
      src = dtype.cast([[3.0, nan, 1.0], [neg_nan, 2.0, nan]])
      assert_sort_index(src, "#{dtype} nan:true", axes: [[1]], nan: true)
    end

    assert_equal([0], Cumo::Int32[7].sort_index.to_a, "one element")
    assert_equal([1, 2, 0], Cumo::Int32[3, 1, 2].sort_index.to_a, "smallest case")
  end

  test "real= and imag= reach every element of a view" do
    # The two ran on the host, one element at a time, behind a device
    # synchronization; they were the last of gen/tmpl to do so.
    rows = 6
    cols = 10
    n = rows * cols
    re = Array.new(n) { |i| (i % 7) - 3.0 }
    im = Array.new(n) { |i| (i % 5) - 2.0 }
    fresh = Array.new(n) { |i| (i % 11) - 5.0 }

    [[Cumo::DComplex, Cumo::DFloat], [Cumo::SComplex, Cumo::SFloat]].each do |ct, rt|
      src = -> { ct.cast(re.each_index.map { |i| Complex(re[i], im[i]) }).reshape(rows, cols) }

      a = src.call
      a.real = rt.cast(fresh).reshape(rows, cols)
      assert_equal(fresh.each_index.map { |i| Complex(fresh[i], im[i]) }, a.to_a.flatten, "#{ct} real= array")

      a = src.call
      a.imag = rt.cast(fresh).reshape(rows, cols)
      assert_equal(fresh.each_index.map { |i| Complex(re[i], fresh[i]) }, a.to_a.flatten, "#{ct} imag= array")

      a = src.call
      a.real = 7.0
      assert_equal(re.each_index.map { |i| Complex(7.0, im[i]) }, a.to_a.flatten, "#{ct} real= scalar")

      # a view whose elements are not laid out end to end
      picked = (0...cols).step(3).to_a
      a = src.call
      a[true, 0.step(cols - 1, 3)].imag = 9.0
      want = re.each_index.map { |i| Complex(re[i], picked.include?(i % cols) ? 9.0 : im[i]) }
      assert_equal(want, a.to_a.flatten, "#{ct} imag= of a column slice")

      order = [3, 0, 5]
      a = src.call
      a[order, true].real = 4.0
      want = re.each_index.map { |i| Complex(order.include?(i / cols) ? 4.0 : re[i], im[i]) }
      assert_equal(want, a.to_a.flatten, "#{ct} real= of an index view")

      a = src.call
      a[(rows - 1).step(0, -1), true].imag = 2.5
      assert_equal(re.each_index.map { |i| Complex(re[i], 2.5) }, a.to_a.flatten, "#{ct} imag= of a reversed view")

      # a shape past the rank the indexer has a specialized accessor for
      deep = ct.cast((0...32).map { |i| Complex(re[i], im[i]) }).reshape(2, 2, 2, 2, 2)
      deep.real = rt.cast(fresh[0, 32]).reshape(2, 2, 2, 2, 2)
      assert_equal((0...32).map { |i| Complex(fresh[i], im[i]) }, deep.to_a.flatten, "#{ct} real= 5-d")

      one = ct.cast([Complex(1, 2)])
      one.imag = 8.0
      assert_equal([Complex(1, 8)], one.to_a, "#{ct} smallest case")
    end
  end

  test "poly evaluates every element, whatever the coefficients and the layout" do
    # poly runs with CUMO_NO_LOOP, so ndloop calls the iterator once per element.
    rows = 6
    cols = 10
    small = Array.new(rows * cols) { |i| (i * 13) % 3 }
    wide = Array.new(rows * cols) { |i| (i * 13) % 5 }

    # every dtype, with values an 8-bit result still holds
    [Cumo::Int8, Cumo::Int32, Cumo::UInt8, Cumo::UInt32,
     Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex, Cumo::RObject].each do |dtype|
      src = dtype.cast(small).reshape(rows, cols)
      assert_equal(poly_expect(small, []), src.poly.to_a.flatten, "#{dtype} no coefficient")
      assert_equal(poly_expect(small, [3]), src.poly(3).to_a.flatten, "#{dtype} one coefficient")
      assert_equal(poly_expect(small, [1, 2, 3]), src.poly(1, 2, 3).to_a.flatten, "#{dtype} three")
      assert_equal(poly_expect(small, [small, 2]), src.poly(src, 2).to_a.flatten,
                   "#{dtype} a coefficient that varies per element")
    end

    [Cumo::Int32, Cumo::Int64, Cumo::SFloat, Cumo::DFloat, Cumo::DComplex,
     Cumo::RObject].each do |dtype|
      src = dtype.cast(wide).reshape(rows, cols)
      coefs = [1, 2, 3, 4, 5, 6]
      assert_equal(poly_expect(wide, coefs), src.poly(*coefs).to_a.flatten, "#{dtype} six coefficients")

      view = src[true, 0.step(cols - 1, 3)]
      assert_equal(poly_expect(view.to_a.flatten, [1, 2, 3]), view.poly(1, 2, 3).to_a.flatten,
                   "#{dtype} column slice")

      rev = src[(rows - 1).step(0, -1), true]
      assert_equal(poly_expect(rev.to_a.flatten, [1, 2, 3]), rev.poly(1, 2, 3).to_a.flatten,
                   "#{dtype} reversed rows")

      idx = src[[3, 0, 5, 1], true]
      assert_equal(poly_expect(idx.to_a.flatten, [1, 2, 3]), idx.poly(1, 2, 3).to_a.flatten,
                   "#{dtype} index view")
      assert_equal(poly_expect(idx.to_a.flatten, [idx.to_a.flatten, 2]), idx.poly(idx, 2).to_a.flatten,
                   "#{dtype} index view with a coefficient of its own")

      # a shape past the dimension the indexer has a specialized accessor for
      deep = dtype.cast(wide[0, 2 * 2 * 2 * 2 * 2]).reshape(2, 2, 2, 2, 2)
      assert_equal(poly_expect(deep.to_a.flatten, [1, 2, 3]), deep.poly(1, 2, 3).to_a.flatten,
                   "#{dtype} 5-d")
    end

    assert_equal([17], Cumo::Int32[2].poly(1, 2, 3).to_a, "smallest case")
  end

  test "a store from a Ruby Array waits for the kernel that fills an index array" do
    # ndloop finds each row of an index-backed view by reading its index array
    # on the host, and a kernel writes that array. Without the wait the store
    # read whatever the memory pool had left there, and every row of
    # a[[2, 1], true] landed on row 0.
    rows = 3
    cols = 5
    warm = lambda do
      3.times do
        x = Cumo::Int32.zeros(rows, cols)
        x[[0], true].store([[9] * cols])
      end
    end
    values = [[1] * cols, [2] * cols]
    want = [[0] * cols, [2] * cols, [1] * cols]

    warm.call
    a = Cumo::Int32.zeros(rows, cols)
    a[[2, 1], true].store(values)
    assert_equal(want, a.to_a, "store")

    warm.call
    a = Cumo::Int32.zeros(rows, cols)
    a[[2, 1], true] = values
    assert_equal(want, a.to_a, "assignment")

    warm.call
    b = Cumo::Bit.new(rows, cols).fill(0)
    b[[2, 1], true].store([[1] * cols, [0] * cols])
    assert_equal([[0] * cols, [0] * cols, [1] * cols], b.to_a.map { |r| r.map(&:to_i) }, "Bit")

    # a sub-narray of the Array binds its own index array inside the loop,
    # after the entry point has already looked for one
    n = 40
    warm.call
    m = Cumo::Int32.new(4, n).seq
    d = Cumo::Int32.zeros(2, 2, n)
    d.store([m[[3, 1], true], m[[0, 2], true]])
    row = ->(k) { (k * n...(k + 1) * n).to_a }
    assert_equal([[row.call(3), row.call(1)], [row.call(0), row.call(2)]], d.to_a, "sub-narray")
  end

  test "an in-place operation on an index view of an RObject keeps its results through the GC" do
    script = <<~RUBY
      require "cumo/narray"
      ints = Array.new(6) { |i| (2**70) + i }
      a = Cumo::RObject[*ints]
      b = Cumo::RObject[ints, ints]
      views = [a[[5, 3, 1, 0, 2, 4]], b[[1, 0], [5, 3, 1, 0, 2, 4]]]
      GC.stress = true
      views.each { |view| view.inplace + 1 }
      GC.stress = false
      want = ints.map { |v| v + 1 }
      print [a.to_a == want, b.to_a == [want, want]].inspect
    RUBY
    assert_equal("[true, true]", run_child(script))
  end

  test "reshape! of an RObject keeps the elements through the GC" do
    script = <<~RUBY
      require "cumo/narray"
      strings = ->(tag) { Array.new(16) { |i| "\#{tag}-\#{i}-" + "x" * 40 } }
      changes = {
        "reshape!" => ->(a) { a.reshape!(2, 2, 4) },
        "tril!" => ->(a) { a.tril!(3) },
        "triu!" => ->(a) { a.triu!(-3) },
      }
      arrays = changes.keys.map { |tag| Cumo::RObject.cast(strings[tag]).reshape!(4, 4) }
      GC.stress = true
      changes.each_value.with_index { |change, i| change[arrays[i]] }
      GC.stress = false
      strings["other"]
      GC.start
      print changes.keys.zip(arrays).reject { |tag, a| a.to_a.flatten == strings[tag] }.map(&:first).inspect
    RUBY
    assert_equal("[]", run_child(script))
  end

  test "an RObject loop over an index view keeps the elements that Ruby takes out of the array" do
    script = <<~RUBY
      require "cumo/narray"
      element = Struct.new(:value, :array) do
        def +(other)
          array.fill(nil)
          GC.start
          Array.new(1000) { "x" * 40 }
          value + other
        end
      end
      a = Cumo::RObject.new(6)
      a.store(Array.new(6) { |i| element.new(i, a) })
      print (a[[5, 3, 1, 0, 2, 4]] + 10).to_a.inspect
    RUBY
    assert_equal("[15, 13, 11, 10, 12, 14]", run_child(script))
  end

  test "an RObject loop over an index view cleans up once when an element raises" do
    script = <<~RUBY
      require "cumo/narray"
      a = Cumo::RObject[1, 2, 3, nil, 5, 6]
      view = a[[5, 0, 1, 3, 2, 4]].inplace
      caught = 0
      20.times do
        view + 1
      rescue NoMethodError
        caught += 1
        GC.start
      end
      print [caught, a.to_a, a.free].inspect
    RUBY
    assert_equal("[20, [1, 2, 3, nil, 5, 6], true]", run_child(script))
  end

  test "an RObject loop does not take its work buffer from allocate" do
    script = <<~RUBY
      require "cumo/narray"
      #{RESHAPING_ALLOCATE}
      a = Cumo::RObject.new(600).seq
      view = a[(0...600).to_a.reverse].inplace
      one = Cumo::RObject.cast(1)
      Cumo::RObject.prepend(Reshaping)
      view + one
      print a.to_a == (1..600).to_a
    RUBY
    assert_equal("true", run_child(script))
  end

  test "an RObject loop waits for the kernel that fills an index array" do
    # Index arrays are filled by a kernel. Every dtype but RObject hands the
    # index on to a kernel of its own, which the stream already orders, but
    # RObject keeps its data on the host and reads the index there. Without a
    # wait the second such store onwards read an index the kernel had not
    # written yet: zeroes, then whatever the chunk held before, and a bus error
    # when that was not a valid address.
    cols = 7
    order = [6, 0, 5, 1, 4, 2, 3]
    rows = [[0, 1, 1, 0, 1, 1, 0], [1, 0, 1], [0, 1]]
    scatter = lambda do |vals|
      out = Array.new(cols, 0)
      cols.times { |p| out[order[p]] = vals[p] || 0 }
      out
    end
    want = rows.map(&scatter)

    # A fresh view every time, so the index array comes back out of the pool
    # rather than being allocated once and reused. Nothing may run between
    # taking the view and the store, or the kernel finishes on its own and the
    # window closes.
    4.times do |i|
      srcs = rows.map { |v| Cumo::RObject.cast(v) }
      dst = Cumo::RObject.new(rows.size, cols).fill(0)
      dst[true, order].store(srcs)
      assert_equal(want, ints_of(dst), "Array of narrays (#{i})")
    end

    src = Cumo::Int32.new(3, cols).seq
    want_src = src.to_a.map(&scatter)
    4.times do |i|
      dst = Cumo::RObject.new(3, cols).fill(0)
      dst[true, order].store(src)
      assert_equal(want_src, ints_of(dst), "RObject <- Int32 (#{i})")
    end

    bits = src.gt(9)
    want_bits = bits.to_a.map(&scatter)
    4.times do |i|
      dst = Cumo::RObject.new(3, cols).fill(0)
      dst[true, order].store(bits)
      assert_equal(want_bits, ints_of(dst), "RObject <- Bit (#{i})")
    end

    4.times do |i|
      dst = Cumo::RObject.new(3, cols).fill(0)
      dst[true, order].fill(9)
      assert_equal(Array.new(3) { Array.new(cols, 9) }, ints_of(dst), "RObject fill (#{i})")
    end
  end

  test "an index array reaches the store an Array of narrays runs" do
    # store_array runs the same-type store inside a loop of its own, which keeps
    # CUMO_NDF_INDEX_LOOP on, so an index array reaches a kernel whose iarray
    # carries byte steps only. An indexed operand has a step of zero there, so
    # every element of the row went to one address.
    cols = 7
    order = [6, 0, 5, 1, 4, 2, 3]
    rowvals = [[0, 1, 1, 0, 1, 1, 0], [1, 0, 1], [0, 1]]

    # Cumo::RObject keeps its data on the host and takes a loop of its own,
    # which addresses an index already
    [Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::DFloat, Cumo::Bit].each do |dtype|
      srcs = rowvals.map { |v| dtype.cast(v) }
      want = srcs.map do |src|
        vals = src.to_a.map(&:to_i)
        line = Array.new(cols) { |p| vals[p] || 0 }
        out = Array.new(cols)
        cols.times { |p| out[order[p]] = line[p] }
        out
      end

      dst = dtype.new(srcs.size, cols).fill(0)
      dst[true, order].store(srcs)
      assert_equal(want, ints_of(dst), "#{dtype} indexed destination")

      dst = dtype.new(srcs.size, cols).fill(0)
      dst[true, order] = srcs
      assert_equal(want, ints_of(dst), "#{dtype} indexed destination through []=")

      picked = dtype.cast([0, 1, 1, 0, 1])[[2, 0, 1]]
      one = dtype.new(1, 3).fill(0)
      one.store([picked])
      assert_equal([picked.to_a.map(&:to_i)], ints_of(one), "#{dtype} indexed sub-narray")
    end
  end

  test "stores between Bit and another dtype reach every element of a view" do
    # A Bit element is one bit, so the byte iarray cannot address it and ndloop
    # cannot stage it into a buffer either. Both directions ran once per row of
    # a view, and the Bit destination ran on the host. Expectations are built in
    # Ruby, not read off a contiguous copy, which shares the templates here.
    rows = 9
    cols = 7
    n = rows * cols
    xs = Array.new(n) { |i| ((i * 5) % 17) - 8 }
    src = Cumo::Int32.cast(xs).reshape(rows, cols)
    bits = src.gt(0)
    idx = [5, 0, 3, 8, 1]

    views = {
      "contiguous" => ->(a) { a },
      "column slice" => ->(a) { a[true, 1...(cols - 1)] },
      "reversed" => ->(a) { a[true, (cols - 1).step(0, -1)] },
      "row stride" => ->(a) { a[0.step(rows - 1, 2), true] },
      "index view" => ->(a) { a[idx, true] },
      "transpose" => ->(a) { a.transpose },
    }

    views.each do |what, take|
      iv = take.call(src)
      bv = take.call(bits)
      want_bit = map_deep(iv.to_a) { |x| x.positive? ? 1 : 0 }
      cells = take.call(Cumo::Int32.cast((0...n).to_a).reshape(rows, cols)).to_a.flatten

      assert_equal(want_bit, bv.to_a, "bit view #{what}")

      [Cumo::Int32, Cumo::DFloat].each do |k|
        assert_equal(want_bit, k.cast(bv).to_a.then { |a| map_deep(a, &:to_i) }, "#{k}.cast of #{what}")
        dst = k.zeros(*bv.shape)
        dst.store(bv)
        assert_equal(want_bit, map_deep(dst.to_a, &:to_i), "#{k}.store bit of #{what}")

        whole = k.zeros(rows, cols)
        take.call(whole).store(bv)
        want = Array.new(n, 0)
        cells.each_with_index { |cell, i| want[cell] = want_bit.flatten[i] }
        assert_equal(want, map_deep(whole.to_a, &:to_i).flatten, "#{k} view <- bit of #{what}")
      end

      [iv, Cumo::DFloat.cast(iv)].each do |source|
        dst = Cumo::Bit.new(*source.shape)
        dst.store(source)
        assert_equal(map_deep(source.to_a) { |x| x.zero? ? 0 : 1 }, dst.to_a,
                     "bit.store #{source.class} of #{what}")

        whole = Cumo::Bit.new(rows, cols).fill(1)
        take.call(whole).store(source)
        want = Array.new(n, 1)
        flat = map_deep(source.to_a) { |x| x.zero? ? 0 : 1 }.flatten
        cells.each_with_index { |cell, i| want[cell] = flat[i] }
        assert_equal(want, whole.to_a.flatten, "bit view <- #{source.class} of #{what}")
      end

      dst = Cumo::Bit.new(*bv.shape)
      dst.store(bv)
      assert_equal(want_bit, dst.to_a, "bit.store bit of #{what}")

      whole = Cumo::Bit.new(rows, cols).fill(0)
      take.call(whole).store(bv)
      want = Array.new(n, 0)
      cells.each_with_index { |cell, i| want[cell] = want_bit.flatten[i] }
      assert_equal(want, whole.to_a.flatten, "bit view <- bit of #{what}")
    end

    # a Bit view whose first element is not the first bit of its word
    flat = Array.new(200) { |i| ((i * 7) % 3).zero? ? 1 : 0 }
    long = Cumo::Bit.cast(flat)
    [0, 1, 8, 31, 32, 33, 63, 64, 65, 100, 127, 128].each do |i|
      v = long[i..(i + 20)]
      want = flat[i, 21]
      assert_equal(want, v.to_a, "offset #{i}")
      assert_equal(want, Cumo::Int32.cast(v).to_a, "Int32.cast at offset #{i}")

      d = Cumo::Bit.new(200).fill(0)
      d[i..(i + 20)] = v
      assert_equal(Array.new(200) { |k| (k >= i && k <= i + 20) ? flat[k] : 0 }, d.to_a,
                   "bit aset at offset #{i}")

      e = Cumo::Bit.new(200).fill(1)
      e[i..(i + 20)] = Cumo::Int32.new(21).seq % 2
      assert_equal(Array.new(200) { |k| (k >= i && k <= i + 20) ? (k - i) % 2 : 1 }, e.to_a,
                   "int aset at offset #{i}")
    end

    # a 5-d shape runs past the dimension-specialised accessors
    deep = [2, 2, 3, 2, 5]
    m = deep.inject(:*)
    a = Cumo::Int32.cast((0...m).to_a).reshape(*deep)
    b = a.gt(m / 2).transpose
    assert_equal(map_deep(a.transpose.to_a) { |x| x > (m / 2) ? 1 : 0 }, b.to_a, "5-d bit view")
    assert_equal(b.to_a, map_deep(Cumo::Int32.cast(b).to_a, &:to_i), "5-d Int32.cast")
    dst = Cumo::Bit.new(*b.shape)
    dst.store(a.transpose)
    assert_equal(map_deep(a.transpose.to_a) { |x| x.zero? ? 0 : 1 }, dst.to_a, "5-d bit.store int")
    dst2 = Cumo::Bit.new(*b.shape)
    dst2.store(b)
    assert_equal(b.to_a, dst2.to_a, "5-d bit.store bit")

    # a sub-array shorter than the row it is stored into is zero-filled, and the
    # kernel must not read past its end
    short = Cumo::Bit.new(3, 5).fill(1)
    short.store([Cumo::Bit.cast([1, 0, 1]), Cumo::Bit.cast([0, 1]), Cumo::Bit.cast([1, 1, 0, 1, 0])])
    assert_equal([[1, 0, 1, 0, 0], [0, 1, 0, 0, 0], [1, 1, 0, 1, 0]], short.to_a)
    short2 = Cumo::Bit.new(3, 5).fill(1)
    short2.store([Cumo::Int32.cast([1, 0, 5]), Cumo::Int32.cast([0, 2]), Cumo::Int32.cast([1, 1, 0, 3, 0])])
    assert_equal([[1, 0, 1, 0, 0], [0, 1, 0, 0, 0], [1, 1, 0, 1, 0]], short2.to_a)
  end

  test "reductions reach every element of an axis that is not the innermost" do
    # Reducing over anything but the last axis went through the indexer and put
    # every thread of a block on a different row of the input. The expectations
    # are folded in Ruby rather than read off a contiguous copy, so a wrong
    # address cannot cancel out between the two sides.
    rows = 9
    cols = 7
    xs = (1..(rows * cols)).to_a.shuffle(random: Random.new(4649))
    src = Cumo::Int32.cast(xs).reshape(rows, cols)
    idx = [5, 0, 3, 8, 1]

    views = {
      "contiguous" => ->(a) { a },
      "column slice" => ->(a) { a[true, 1...(cols - 1)] },
      "reversed" => ->(a) { a[true, (cols - 1).step(0, -1)] },
      "row stride" => ->(a) { a[0.step(rows - 1, 2), true] },
      "index view" => ->(a) { a[idx, true] },
      "transpose" => ->(a) { a.transpose },
    }
    views.each { |what, take| assert_reductions(take.call(src), what) }

    # a 5-d shape runs past the dimension-specialised accessors
    deep = [2, 3, 2, 2, 3]
    n = deep.inject(:*)
    a = Cumo::Int32.cast((1..n).to_a.shuffle(random: Random.new(57))).reshape(*deep)
    assert_reductions(a, "5-d")
    assert_reductions(a.transpose, "5-d transpose")
    assert_reductions(a[true, [2, 0], true, true, true], "5-d index view")

    # long enough for the reduce axis to be split across a second launch
    big = Cumo::Int32.new(3000, 33).seq
    assert_reductions(big, "3000x33", axes: [[0], [1]])
    assert_reductions(big[true, 0.step(32, 2)], "3000x33 column slice", axes: [[0], [1]])
    assert_reductions(big.transpose, "3000x33 transpose", axes: [[0], [1]])
  end

  test "an arithmetic operator with a numeric operand allocates only its result" do
    omit_unless_total_bytes_counts_arrays
    # A numeric operand used to be cast to a 0-dimensional array, which took a
    # whole kernel launch to fill. Measured in a child, or blocks another test
    # left in the pool serve the allocation and total_bytes does not move.
    script = <<~'RUBY'
      require "cumo/narray"
      pool = Cumo::CUDA::MemoryPool
      unless pool.enabled?
        print "no-pool"
        exit
      end
      a = Cumo::SFloat.new(256).seq
      keep = []
      100.times { keep << a + 1.5 }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      pool.free_all_blocks
      keep.clear
      GC.start
      pool.free_all_blocks
      before = pool.total_bytes
      keep = []
      100.times { keep << a + 1.5 }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      print pool.total_bytes - before
    RUBY
    lib = File.expand_path("../lib", __dir__)
    out = IO.popen([RbConfig.ruby, "-I#{lib}", "-e", script], &:read)
    omit("memory pool is disabled") if out == "no-pool"
    # 100 results of 1 KiB each, rounded up to the pool's 512 byte bins. A
    # 0-dimensional operand per operation would add another 100 bins.
    assert_operator(Integer(out), :<, 100 * (1024 + 512))
  end

  test "clip with numeric bounds allocates only its result" do
    omit_unless_total_bytes_counts_arrays
    # Each numeric bound used to be cast to a 0-dimensional array, and reading
    # the flag that reported min > max synchronized with the device on top of
    # that. Measured in a child, or blocks another test left in the pool serve
    # the allocation and total_bytes does not move.
    script = <<~'RUBY'
      require "cumo/narray"
      pool = Cumo::CUDA::MemoryPool
      unless pool.enabled?
        print "no-pool"
        exit
      end
      a = Cumo::SFloat.new(256).seq
      keep = []
      100.times { keep << a.clip(1.0, 200.0) }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      pool.free_all_blocks
      keep.clear
      GC.start
      pool.free_all_blocks
      before = pool.total_bytes
      keep = []
      100.times { keep << a.clip(1.0, 200.0) }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      print pool.total_bytes - before
    RUBY
    lib = File.expand_path("../lib", __dir__)
    out = IO.popen([RbConfig.ruby, "-I#{lib}", "-e", script], &:read)
    omit("memory pool is disabled") if out == "no-pool"
    # 100 results of 1 KiB each, rounded up to the pool's 512 byte bins. Two
    # 0-dimensional bounds per call would add another 200 bins.
    assert_operator(Integer(out), :<, 100 * (1024 + 512))
  end

  test "a numeric exponent allocates only its result" do
    omit_unless_total_bytes_counts_arrays
    # The exponent used to be cast to a 0-dimensional array, an Int32 one for
    # an Integer. Measured in a child, or blocks another test left in the pool
    # serve the allocation and total_bytes does not move.
    script = <<~'RUBY'
      require "cumo/narray"
      pool = Cumo::CUDA::MemoryPool
      unless pool.enabled?
        print "no-pool"
        exit
      end
      a = Cumo::SFloat.new(256).seq
      keep = []
      100.times { keep << a**2 }
      100.times { keep << a**2.5 }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      pool.free_all_blocks
      keep.clear
      GC.start
      pool.free_all_blocks
      before = pool.total_bytes
      keep = []
      100.times { keep << a**2 }
      100.times { keep << a**2.5 }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      print pool.total_bytes - before
    RUBY
    lib = File.expand_path("../lib", __dir__)
    out = IO.popen([RbConfig.ruby, "-I#{lib}", "-e", script], &:read)
    omit("memory pool is disabled") if out == "no-pool"
    # 200 results of 1 KiB each, rounded up to the pool's 512 byte bins. A
    # 0-dimensional exponent per call would add another 200 bins.
    assert_operator(Integer(out), :<, 200 * (1024 + 512))
  end

  test "a numeric exponent answers what the same exponent as an array answers" do
    # Int32 as the exponent does not widen any of these, so the array operand
    # is a fair reference for the value the scalar one is handed.
    [Cumo::SFloat, Cumo::DFloat, Cumo::Int32, Cumo::Int64, Cumo::DComplex].each do |dtype|
      a = dtype[1, 2, 3, 4]
      assert_equal((a**Cumo::Int32.new(4).fill(3)).to_a, (a**3).to_a, "#{dtype} ** 3")
      # a 9-d shape runs past the dimension-specialised kernels
      deep = dtype.new(*([2] * 9)).seq(1)
      assert_equal((deep**Cumo::Int32.new(*([2] * 9)).fill(2)).to_a.flatten,
                   (deep**2).to_a.flatten, "#{dtype} 9-d ** 2")
    end

    [Cumo::SFloat, Cumo::DFloat, Cumo::DComplex].each do |dtype|
      a = dtype[1, 2, 3, 4]
      assert_equal((a**dtype.new(4).fill(2.5)).to_a, (a**2.5).to_a, "#{dtype} ** 2.5")
      deep = dtype.new(*([2] * 9)).seq(1)
      assert_equal((deep**dtype.new(*([2] * 9)).fill(0.5)).to_a.flatten,
                   (deep**0.5).to_a.flatten, "#{dtype} 9-d ** 0.5")
    end

    # a narrower dtype keeps its own width, where an Int32 array operand widens it
    assert_equal(Cumo::UInt8, (Cumo::UInt8[1, 2, 16, 17]**2).class)
    assert_equal([1, 4, 0, 33], (Cumo::UInt8[1, 2, 16, 17]**2).to_a)
    assert_equal(Complex, (Cumo::DComplex[2]**Complex(0, 1)).to_a[0].class)
    # a Bignum exponent still falls through to the wider path
    assert_equal([1.0, Float::INFINITY], (Cumo::SFloat[1, 2]**(2**70)).to_a)
    assert_raise(RangeError) { Cumo::SFloat[1, 2]**(2**40) }
    assert_raise(RangeError) { Cumo::Int32[1, 2]**(2**70) }
  end

  test "RObject ** hands an Integer exponent to each element as a Ruby Integer" do
    a = Cumo::RObject[2, 3]
    assert_equal([8, 27], (a**3).to_a)
    # 8 used to reach the element as an object at address 0x8 and crash.
    assert_equal([256, 6561], (a**8).to_a)
    assert_equal([1024, 59_049], (a**10).to_a)
    assert_equal([1, 1], (a**0).to_a)
    assert_equal([2**64, 3**64], (a**64).to_a)
    assert_equal([8, 81], (a**Cumo::Int32[3, 4]).to_a)
    assert_equal([8, 27], (a**Cumo::Int32.cast(3)).to_a)
    assert_equal([Rational(1, 2), Rational(1, 3)], (a**-1).to_a)
    assert_equal([1], (Cumo::RObject[1]**(2**31)).to_a)
    assert_equal([4, 8], (2**Cumo::RObject[2, 3]).to_a)
  end

  test "a numeric operand compared against allocates only its result" do
    omit_unless_total_bytes_counts_arrays
    # The operand used to be cast to a 0-dimensional array, which took a whole
    # kernel launch to fill. Measured in a child, or blocks another test left
    # in the pool serve the allocation and total_bytes does not move.
    script = <<~'RUBY'
      require "cumo/narray"
      pool = Cumo::CUDA::MemoryPool
      unless pool.enabled?
        print "no-pool"
        exit
      end
      a = Cumo::SFloat.new(8192).seq
      keep = []
      100.times { keep << (a > 1.5) }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      pool.free_all_blocks
      keep.clear
      GC.start
      pool.free_all_blocks
      before = pool.total_bytes
      keep = []
      100.times { keep << (a > 1.5) }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      print pool.total_bytes - before
    RUBY
    lib = File.expand_path("../lib", __dir__)
    out = IO.popen([RbConfig.ruby, "-I#{lib}", "-e", script], &:read)
    omit("memory pool is disabled") if out == "no-pool"
    # 100 Bit results of 1 KiB each. A 0-dimensional operand per comparison
    # would add another 100 of the pool's 512 byte bins.
    assert_operator(Integer(out), :<, 100 * (1024 + 512))
  end

  test "a numeric operand answers what the same operand as an array answers" do
    # The operand keeps the receiver's dtype either way, so the array one is a
    # fair reference for the value the scalar one is handed.
    comparable = [Cumo::Int8, Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::UInt32,
                  Cumo::SFloat, Cumo::DFloat]
    (comparable + [Cumo::SComplex, Cumo::DComplex]).each do |dtype|
      ops = comparable.include?(dtype) ? %i[eq ne gt ge lt le] : %i[eq ne]
      a = dtype[1, 2, 3, 4]
      ops.each do |op|
        assert_equal(a.send(op, dtype.new(4).fill(3)).to_a, a.send(op, 3).to_a,
                     "#{dtype} #{op} 3")
      end
      # a 9-d shape runs past the dimension-specialised kernels
      deep = dtype.new(*([2] * 9)).seq(1)
      assert_equal(deep.eq(dtype.new(*([2] * 9)).fill(7)).to_a.flatten,
                   deep.eq(7).to_a.flatten, "#{dtype} 9-d eq 7")
    end

    [Cumo::SFloat, Cumo::DFloat].each do |dtype|
      a = dtype[-1, 0, 1, Float::NAN, Float::INFINITY]
      %i[eq ne gt ge lt le nearly_eq].each do |op|
        [1.0, Float::NAN, Float::INFINITY].each do |v|
          assert_equal(a.send(op, dtype.new(5).fill(v)).to_a, a.send(op, v).to_a,
                       "#{dtype} #{op} #{v}")
        end
      end
    end

    view = Cumo::Int32.new(3, 4).seq.transpose
    assert_equal(view.gt(Cumo::Int32.new(4, 3).fill(5)).to_a, view.gt(5).to_a)

    # the operand is converted the way casting it converts it
    assert_equal([0, 0, 0, 1], Cumo::UInt8[1, 2, 16, 255].eq(-1).to_a)
    assert_equal([1, 1, 1, 1], Cumo::UInt8[1, 2, 16, 255].gt(256).to_a)
    assert_raise(RangeError) { Cumo::Int32[1, 2].gt(2**40) }
  end

  test "a numeric NMath operand allocates only its result" do
    omit_unless_total_bytes_counts_arrays
    # The operand used to be cast to a 0-dimensional array, which took a whole
    # kernel launch to fill. Measured in a child, or blocks another test left
    # in the pool serve the allocation and total_bytes does not move.
    script = <<~'RUBY'
      require "cumo/narray"
      pool = Cumo::CUDA::MemoryPool
      unless pool.enabled?
        print "no-pool"
        exit
      end
      m = Cumo::DFloat::Math
      a = Cumo::DFloat.new(128).seq(1)
      keep = []
      100.times { keep << m.atan2(a, 1.5) }
      100.times { keep << m.atan2(1.5, a) }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      pool.free_all_blocks
      keep.clear
      GC.start
      pool.free_all_blocks
      before = pool.total_bytes
      keep = []
      100.times { keep << m.atan2(a, 1.5) }
      100.times { keep << m.atan2(1.5, a) }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      print pool.total_bytes - before
    RUBY
    lib = File.expand_path("../lib", __dir__)
    out = IO.popen([RbConfig.ruby, "-I#{lib}", "-e", script], &:read)
    omit("memory pool is disabled") if out == "no-pool"
    # 200 results of 1 KiB each. A 0-dimensional operand per call would add
    # another 200 of the pool's 512 byte bins.
    assert_operator(Integer(out), :<, 200 * (1024 + 512))
  end

  test "a numeric NMath operand answers what the same operand as an array answers" do
    # Either side of a module function can be the numeric one, so both are
    # compared against the same value spread over an array.
    [Cumo::SFloat, Cumo::DFloat].each do |dtype|
      m = dtype::Math
      a = dtype[1.0, -2.0, 0.5, 3.5]
      spread = dtype.new(4).fill(1.5)
      %i[atan2 hypot ldexp].each do |op|
        assert_equal(m.send(op, a, spread).to_a, m.send(op, a, 1.5).to_a, "#{dtype} #{op}(arr, 1.5)")
        assert_equal(m.send(op, spread, a).to_a, m.send(op, 1.5, a).to_a, "#{dtype} #{op}(1.5, arr)")
      end

      view = dtype.new(3, 4).seq(1).transpose
      assert_equal(m.atan2(view, dtype.new(4, 3).fill(1.5)).to_a, m.atan2(view, 1.5).to_a, "#{dtype} view")
      assert_equal(m.atan2(dtype.new(4, 3).fill(1.5), view).to_a, m.atan2(1.5, view).to_a, "#{dtype} view, reversed")

      deep = dtype.new(*([2] * 9)).seq(1)
      assert_equal(m.hypot(deep, dtype.new(*([2] * 9)).fill(1.5)).to_a.flatten,
                   m.hypot(deep, 1.5).to_a.flatten, "#{dtype} 9-d")
    end

    # nan and the infinities reach the kernel as themselves
    a = Cumo::DFloat[1.0, -2.0, Float::NAN, Float::INFINITY]
    [Float::NAN, Float::INFINITY, -Float::INFINITY, 0.0].each do |v|
      spread = Cumo::DFloat.new(4).fill(v)
      assert_equal(Cumo::DFloat::Math.atan2(a, spread).to_a.map(&:to_s),
                   Cumo::DFloat::Math.atan2(a, v).to_a.map(&:to_s), "atan2(arr, #{v})")
      assert_equal(Cumo::DFloat::Math.atan2(spread, a).to_a.map(&:to_s),
                   Cumo::DFloat::Math.atan2(v, a).to_a.map(&:to_s), "atan2(#{v}, arr)")
    end

    # two numerics still take the two-operand path
    assert_equal(Cumo::DFloat, Cumo::DFloat::Math.atan2(1.0, 2.0).class)
    assert_in_delta(Math.atan2(1.0, 2.0), Cumo::DFloat::Math.atan2(1.0, 2.0).to_a[0], 1e-15)
    assert_raise(Cumo::NArray::CastError) { Cumo::DFloat::Math.atan2(Cumo::DFloat[1.0], "x") }
    assert_raise(Cumo::NArray::CastError) { Cumo::DFloat::Math.atan2("x", Cumo::DFloat[1.0]) }
  end

  test "NMath binary functions on views that ndloop cannot flatten" do
    # same shape of view the unary tests use: before the indexer loop each of
    # these ran one kernel per row of the view
    rows = 40
    cols = 12
    xs = Array.new(rows * cols) { |i| ((i % 9) - 4).to_f }
    a = Cumo::DFloat.cast(xs).reshape(rows, cols)
    grid = (0...rows).map { |r| xs[r * cols, cols] }
    idx = Array.new(rows) { |i| ((i * 7) + 3) % rows }

    views = [
      [:flat, ->(m) { m }, grid],
      [:colslice, ->(m) { m[true, 2...(cols - 1)] }, grid.map { |row| row[2...(cols - 1)] }],
      [:transpose, :transpose.to_proc, grid.transpose],
      [:idxview, ->(m) { m[idx, true] }, idx.map { |i| grid[i] }]
    ]

    fm = Cumo::DFloat::Math
    views.each do |label, slice, want|
      v = slice.call(a)
      spread = Cumo::DFloat.new(*v.shape).fill(1.5)
      # the scalar operand reads the same elements the array one does
      assert_equal(fm.atan2(v, spread).to_a, fm.atan2(v, 1.5).to_a, "atan2 #{label}, numeric right")
      assert_equal(fm.atan2(spread, v).to_a, fm.atan2(1.5, v).to_a, "atan2 #{label}, numeric left")
      assert_equal(fm.hypot(spread, v).to_a, fm.hypot(1.5, v).to_a, "hypot #{label}, numeric left")

      got = fm.atan2(v, 1.5).to_a
      back = fm.atan2(1.5, v).to_a
      hyp = fm.hypot(v, 1.5).to_a
      want.each_with_index do |row, r|
        row.each_with_index do |x, c|
          assert_in_delta(Math.atan2(x, 1.5), got[r][c], 1e-12, "atan2 #{label} #{r},#{c}")
          assert_in_delta(Math.atan2(1.5, x), back[r][c], 1e-12, "atan2 reversed #{label} #{r},#{c}")
          assert_in_delta(Math.hypot(x, 1.5), hyp[r][c], 1e-12, "hypot #{label} #{r},#{c}")
        end
      end
    end

    # a 9-d shape runs past the dimension-specialised kernels
    ys = Array.new(512) { |i| ((i % 7) - 3).to_f }
    b = Cumo::DFloat.cast(ys).reshape(*([2] * 9))
    got = fm.atan2(b, 1.5).to_a.flatten
    ys.each_with_index { |x, i| assert_in_delta(Math.atan2(x, 1.5), got[i], 1e-12, "atan2 9-d #{i}") }
    assert_equal(fm.atan2(b, Cumo::DFloat.new(*([2] * 9)).fill(1.5)).to_a.flatten, got, "atan2 9-d, numeric right")
  end

  test "an integer array raised to a negative integer power raises ValueError" do
    # Each case runs in a child: pow_int sticks at p = -1 without its guard, and
    # the device spins until SIGKILL instead of failing the test.
    script = <<~'RUBY'
      require "cumo/narray"
      require "json"
      cases = {
        "UInt8 ** -2" => -> { Cumo::UInt8[1, 2, 3, 4]**-2 },
        "UInt16 ** -1" => -> { Cumo::UInt16[1, 2, 3, 4]**-1 },
        "UInt32 ** -3" => -> { Cumo::UInt32[1, 2, 3, 4]**-3 },
        "UInt64 ** -2**31" => -> { Cumo::UInt64[1, 2, 3, 4]**(-2**31) },
        "Int8 ** -2" => -> { Cumo::Int8[1, 2, 3, 4]**-2 },
        "Int16 ** -1" => -> { Cumo::Int16[1, 2, 3, 4]**-1 },
        "Int32 ** -3" => -> { Cumo::Int32[1, -1, 3, 4]**-3 },
        "Int64 ** -2**31" => -> { Cumo::Int64[1, 2, 3, 4]**(-2**31) },
        "Int64 ** -2**40" => -> { Cumo::Int64[1, 2, 3, 4]**(-2**40) },
        "Int64 ** -2**63" => -> { Cumo::Int64[1, 2, 3, 4]**(-2**63) },
        "Int8 ** -2**63" => -> { Cumo::Int8[1, 2, 3, 4]**(-2**63) },
        "UInt64 ** -2**63" => -> { Cumo::UInt64[1, 2, 3, 4]**(-2**63) },
        "Int8 ** Int8" => -> { Cumo::Int8[1, 2, 3, 4]**Cumo::Int8[2, -1, 2, 2] },
        "Int64 ** Int64" => -> { Cumo::Int64[1, 2, 3, 4]**Cumo::Int64[2, 2, 2, -1] },
        "Int32 ** Int32" => -> { Cumo::Int32[1, 2, 3, 4]**Cumo::Int32[2, -1, 2, 2] },
        "UInt8 ** Int32" => -> { Cumo::UInt8[1, 2, 3, 4]**Cumo::Int32[2, -1, 2, 2] },
        "2 ** Int8" => -> { 2**Cumo::Int8[1, -1] },
        "2 ** Int32" => -> { 2**Cumo::Int32[1, -1] }
      }
      results = cases.to_h do |name, f|
        f.call
        [name, "no error"]
      rescue StandardError => e
        [name, "#{e.class}: #{e.message}"]
      end
      results["after"] = (Cumo::Int8[2, 3]**Cumo::Int8[3, 2]).to_a
      print "\n", JSON.generate(results)
    RUBY
    results = JSON.parse(run_child(script, timeout: 60).lines.last)
    assert_equal([8, 9], results.delete("after"))
    assert_equal(18, results.size)
    results.each do |name, got|
      assert_equal("Cumo::NArray::ValueError: integers to negative integer powers are not allowed", got, name)
    end
  end

  test "an integer exponent of 2**31 or more is not narrowed to int" do
    assert_equal([1, 0, 1], (Cumo::Int64[1, 2, -1]**Cumo::Int64[2**31, 2**32, 2**40]).to_a)
    assert_equal([1, 0], (Cumo::Int64[1, 2]**((2**63) - 1)).to_a)
    assert_equal([1, 3.pow(2**31, 2**32)], (Cumo::UInt32[1, 3]**Cumo::UInt32[2**31, 2**31]).to_a)
    assert_equal([1, 3.pow((2**64) - 1, 2**64)], (Cumo::UInt64[1, 3]**Cumo::UInt64[(2**64) - 1, (2**64) - 1]).to_a)
    assert_equal([1, 0], (Cumo::UInt64[1, 2]**(2**63)).to_a)
  end

  # Ruby on Windows makes a Bignum of an Integer of 2**30 or more.
  sub_test_case "an Integer of 2**30 or more" do
    test "is an exponent like a smaller one" do
      [Cumo::Int8, Cumo::Int32, Cumo::Int64, Cumo::SFloat, Cumo::DFloat, Cumo::DComplex].each do |klass|
        assert_equal(klass[0, 1, 1], klass[0, 1, -1]**(2**30), klass.name)
        assert_equal(klass[0, 1, -1], klass[0, 1, -1]**((2**31) - 1), klass.name)
      end
      assert_equal([0, 1, 3.pow(2**30, 2**8)], (Cumo::UInt8[0, 1, 3]**(2**30)).to_a)
      [Cumo::SFloat, Cumo::DFloat].each do |klass|
        assert_equal([1, -1], (klass[1, -1]**(-(2**30) - 1)).to_a, klass.name)
        [2**31, (2**62) - 1, -(2**62)].each { |e| assert_raise(RangeError) { klass[1]**e } }
        [2**62, -(2**62) - 1, (2**64) - 1, -(2**64)].each { |e| assert_equal([1], (klass[1]**e).to_a) }
      end
      assert_raise(Cumo::NArray::ValueError) { Cumo::Int8[1]**(-(2**30) - 1) }
      assert_raise(RangeError) { Cumo::UInt8[3]**(2**31) }
    end

    test "is refused as the offset of a diagonal past the end" do
      a = Cumo::DFloat.new(3, 3).seq
      [2**30, 2**40, -(2**30) - 1, -(2**63)].each { |k| assert_raise(ArgumentError) { a.diagonal(k) } }
      assert_raise_message("offset is given twice") { a.diagonal(0, 2**30) }
      assert_raise(RangeError) { a.diagonal(2**70) }
    end

    test "zeroes all or nothing as the diagonal of triu and tril" do
      [2**31, 2**40].each do |k|
        [Cumo::DFloat, Cumo::Bit].each do |klass|
          a = klass.ones(3, 3)
          none = klass.zeros(3, 3)
          assert_equal([none, a, a, none], [a.triu(k), a.tril(k), a.triu(-k), a.tril(-k)], "#{klass} #{k}")
        end
      end
    end

    test "is a length for reshape and from_binary" do
      a = Cumo::DFloat.new(3, 3).seq
      assert_raise_message("Total size must be same") { a.reshape(2**30) }
      assert_raise_message("Total size size must be divisor") { a.reshape(2**30, nil) }
      assert_raise_message("specified size is too large") { Cumo::Int8.from_binary("abc", 2**30) }
      assert_raise_message("size must be non-negative") { a.reshape(-(2**30) - 1) }
      assert_raise(RangeError) { a.reshape(2**70) }
      assert_raise(RangeError) { Cumo::Int8.from_binary("abc", 2**70) }
    end

    test "is refused as an axis" do
      a = Cumo::DFloat.new(3, 3).seq
      assert_raise_message("dimension is out of range") { a.sum(axis: 2**30) }
      assert_raise_message("out of dimension range") { a.transpose(2**30) }
      assert_raise(RangeError) { a.sum(axis: 2**40) }
      assert_raise(RangeError) { a.transpose(2**40) }
    end
  end

  test "marshal_load rejects an RObject shape longer than its content" do
    [[], [1, 2]].each do |content|
      data = [1, [(2**32) + content.size], 0, content]
      assert_raise(ArgumentError) { Cumo::RObject.allocate.marshal_load(data) }
    end
  end

  test "a negative float power of an integer array goes to DFloat" do
    b = Cumo::Int32[1, 2, 3, 4]**-0.5
    assert_kind_of(Cumo::DFloat, b)
    assert_equal((Cumo::DFloat[1, 2, 3, 4]**-0.5).to_a, b.to_a)
  end

  test "the exponents around the negative-power guard are unchanged" do
    %w[UInt8 UInt16 UInt32 UInt64].each do |name|
      u = Cumo.const_get(name)[1, 2, 3, 4]
      assert_equal([1, 1, 1, 1], (u**0).to_a, "#{name} ** 0")
      assert_equal([1, 2, 3, 4], (u**1).to_a, "#{name} ** 1")
      assert_equal([1, 8, 27, 64], (u**3).to_a, "#{name} ** 3")
      assert_equal([1, 16, 81, 256 % (1 << 8)], (Cumo::UInt8[1, 2, 3, 4]**4).to_a) if name == "UInt8"
    end
  end

  test "a float or complex array raised to the INT_MIN power answers instead of spinning" do
    # -p overflows for INT32_MIN and the wrapped negative shifts down to -1, so
    # pow_positive_int would never leave its loop. pow_int takes the magnitude
    # in unsigned now. The exponent reaches it three ways: as a Fixnum, as an
    # Int32 array, and as an Int32 array against a numeric base through coerce.
    # This runs in a child for the same reason as the unsigned test above: a
    # spinning kernel only stops for SIGKILL.
    script = <<~'RUBY'
      require "cumo/narray"
      int_min = Cumo::Int32[-2**31, -2**31, -2**31]
      out = [Cumo::SFloat[0.5, 1.0, 2.0]**(-2**31),
             Cumo::DFloat[0.5, 1.0, 2.0]**(-2**31),
             Cumo::SFloat[0.5, 1.0, 2.0]**(-2**31 + 1),
             Cumo::DFloat[0.5, 1.0, 2.0]**(-2**31 + 1),
             Cumo::SFloat[0.5, 1.0, 2.0]**int_min,
             Cumo::DFloat[0.5, 1.0, 2.0]**int_min].map { |v| v.to_a.join(",") }
      out << (0.5**Cumo::Int32[-2**31, 1, 2]).to_a.join(",")
      # the complex path overflows the same way and only has to finish
      (Cumo::SComplex[Complex(0.5, 0)]**(-2**31)).to_a
      (Cumo::DComplex[Complex(0.5, 0)]**(-2**31)).to_a
      (Cumo::DComplex[Complex(0.5, 0)]**Cumo::Int32[-2**31]).to_a
      print out.join("|")
    RUBY
    lib = File.expand_path("../lib", __dir__)
    r, w = IO.pipe
    pid = Process.spawn(RbConfig.ruby, "-I#{lib}", "-e", script, out: w, err: File::NULL)
    w.close
    reader = Thread.new { r.read }
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 60
    until Process.waitpid(pid, Process::WNOHANG)
      if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        Process.kill("KILL", pid)
        Process.waitpid(pid)
        reader.kill
        flunk("a float power of INT_MIN did not finish in 60 seconds")
      end
      sleep 0.05
    end
    # 0.5 ** -2**31 overflows to infinity and 2.0 ** -2**31 underflows to zero
    assert_equal(((["Infinity,1.0,0.0"] * 6) << "Infinity,0.5,0.25").join("|"), reader.value)
  end

  test "the exponents around the INT_MIN power are unchanged" do
    [Cumo::SFloat, Cumo::DFloat].each do |klass|
      a = klass[0.5, 1.0, 2.0]
      assert_equal([1.0, 1.0, 1.0], (a**0).to_a, "#{klass} ** 0")
      assert_equal([0.5, 1.0, 2.0], (a**1).to_a, "#{klass} ** 1")
      assert_equal([0.25, 1.0, 4.0], (a**2).to_a, "#{klass} ** 2")
      assert_equal([0.125, 1.0, 8.0], (a**3).to_a, "#{klass} ** 3")
      assert_equal([0.0625, 1.0, 16.0], (a**4).to_a, "#{klass} ** 4")
      assert_equal([32.0, 1.0, 0.03125], (a**-5).to_a, "#{klass} ** -5")
      # past 64 the exponent reaches pow() as a double either way
      assert_equal([2.0**-100, 1.0, 2.0**100], (a**100).to_a, "#{klass} ** 100")
      assert_equal([2.0**100, 1.0, 2.0**-100], (a**-100).to_a, "#{klass} ** -100")
    end
    assert_in_delta(1.1**100, (Cumo::SFloat[1.1]**100).to_a[0], 1.0, "SFloat ** 100")
    assert_in_delta(1.1**100, (Cumo::DFloat[1.1]**100).to_a[0], 1e-9, "DFloat ** 100")
    assert_equal(2.0**-100, (Cumo::DComplex[Complex(0.5, 0)]**100).to_a[0].real, "DComplex ** 100")
  end

  test "linspace and logspace of one point give the start" do
    floats = [Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex, Cumo::RObject]
    ints = [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64]
    (floats + ints).each do |dtype|
      a = dtype.linspace(3, 5, 1)
      assert_equal([dtype, [1], [3]], [a.class, a.shape, a.to_a])
      assert_equal([3], dtype.linspace(3, 3, 1).to_a, dtype)
      assert_equal([3, 5], dtype.linspace(3, 5, 2).to_a, dtype)
      assert_equal([], dtype.linspace(3, 5, 0).to_a, dtype)
    end
    floats.each do |dtype|
      a = dtype.logspace(3, 5, 1, 2)
      assert_equal([dtype, [1]], [a.class, a.shape])
      assert_in_delta(0, (a.to_a[0] - 8).abs, 1e-5, dtype)
    end
    assert_equal([1000], Cumo::DFloat.logspace(3, 5, 1).to_a)
    assert_equal([1i], Cumo::DComplex.linspace(1i, 2, 1).to_a)
    assert_equal([3], Cumo::DFloat.linspace(3, 5, 1.0).to_a)
    assert_equal([-60_000], Cumo::HFloat.linspace(-60_000, 60_000, 1).to_a, "a width the type cannot hold")
  end

  test "linspace and logspace of one point take the end that more points take" do
    %i[linspace logspace].each do |name|
      assert_raise(RangeError) { Cumo::DFloat.public_send(name, 3, 5i, 1) }
      assert_raise(NoMethodError) { Cumo::DFloat.public_send(name, 3, Time.at(100), 1) }
      [5, 5i].each do |last|
        one, two = [1, 2].map { |n| Cumo::RObject.public_send(name, 3, last, n).to_a[0] }
        assert_equal([two.class, two], [one.class, one], "#{name} to #{last}")
      end
    end
  end

  test "linspace and logspace end on the end value" do
    floats = [Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex, Cumo::RObject]
    ints = [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64]
    counts = [2, 3, 12, 22, 42, 50, 62, 99, 104, 162]
    (floats + ints).each do |dtype|
      [[0, 1], [0, 100], [100, 3], [0.1, 0.9]].each do |x1, x2|
        want = [x1, x2].map { |x| dtype == Cumo::RObject ? x.to_f : dtype.cast(x).to_a[0] }
        counts.each do |n|
          a = dtype.linspace(x1, x2, n)
          assert_equal([n, *want], [a.size, *a[[0, -1]].to_a], "#{dtype}.linspace(#{x1}, #{x2}, #{n})")
        end
      end
    end
    floats.each do |dtype|
      counts.each do |n|
        got = dtype.logspace(0, 1, n, 2).to_a[-1]
        assert_equal(dtype.logspace(1, 1, 1, 2).to_a[0], got, "#{dtype}.logspace(0, 1, #{n}, 2)")
      end
    end
    assert_equal(10.0, Cumo::DFloat.logspace(0, 1).to_a[-1])
    assert_equal([-1, 0, 1], Cumo::Int32.linspace(-1, 1, 3).to_a)
    assert_equal([3i, 1.5 + 1.5i, 3], Cumo::DComplex.linspace(3i, 3, 3).to_a)
  end

  test "an integer seq from an Integer is exact past 2**53" do
    wrap = ->(x, bits, signed) { ((x + (signed ? 2**(bits - 1) : 0)) % (2**bits)) - (signed ? 2**(bits - 1) : 0) }
    ints = {
      Cumo::Int8 => [8, true], Cumo::Int16 => [16, true], Cumo::Int32 => [32, true], Cumo::Int64 => [64, true],
      Cumo::UInt8 => [8, false], Cumo::UInt16 => [16, false], Cumo::UInt32 => [32, false], Cumo::UInt64 => [64, false],
    }
    ints.each do |dtype, (bits, signed)|
      [[2**53 + 1, 1], [-(2**53) - 1, -3], [2**63 - 3, 1], [-(2**63), 2], [7, 2**53 + 1], [5, -2]].each do |beg, step|
        want = Array.new(6) { |i| wrap.call(beg + (step * i), bits, signed) }
        assert_equal(want, dtype.new(6).seq(beg, step).to_a, "#{dtype} #{beg} #{step}")
        assert_equal(want.each_slice(2).to_a, dtype.zeros(2, 3).transpose.seq(beg, step).to_a, "#{dtype} #{beg} #{step}")
        picked = dtype.zeros(12)
        picked[[0, 3, 4, 7, 8, 11]].seq(beg, step)
        assert_equal(want, picked[[0, 3, 4, 7, 8, 11]].to_a, "#{dtype} #{beg} #{step}")
      end
    end
    assert_equal([2**64 - 3, 2**64 - 2, 2**64 - 1, 0], Cumo::UInt64.new(4).seq(2**64 - 3).to_a)
    assert_equal([2**64 - 1, 2**64 - 2], Cumo::UInt64.new(2).seq(2**64 - 1, -1).to_a)
    assert_equal([0, 2**63 + 1, 2], Cumo::UInt64.new(3).seq(0, 2**63 + 1).to_a)
    assert_equal([0, 2**53 + 1], Cumo::Int64.new(2).seq(nil, Cumo::Int64[2**53 + 1]).to_a)

    last = 2**53 + 1
    [Cumo::Int64[last], Cumo::Int64[[last]], Cumo::Int64[last - 1, last].max].each do |beg|
      assert_equal([last, last + 1], Cumo::Int64.new(2).seq(beg).to_a)
    end
  end

  test "an integer seq from a Float or a number out of 64 bits keeps its values" do
    assert_equal([1, 2, 2, 3], Cumo::Int64.new(4).seq(1.5, 0.5).to_a)
    assert_equal([-1, 0, 0, 1], Cumo::Int64.new(4).seq(-1.5).to_a)
    assert_equal([2**53, 2**53], Cumo::Int64.new(2).seq(2.0**53, 1).to_a)
    assert_equal([2**63 - 1] * 2, Cumo::Int64.new(2).seq(2**63).to_a)
    assert_equal([2**64 - 1] * 2, Cumo::UInt64.new(2).seq(2**64).to_a)
    [-(2**63) - 1, -(2**64) - 1].each do |beg|
      assert_equal([-(2**63)] * 2, Cumo::Int64.new(2).seq(beg, -1).to_a, beg)
      assert_equal([2**63] * 2, Cumo::UInt64.new(2).seq(beg, -1).to_a, beg)
    end
    assert_equal([2, 2], Cumo::Int64.new(2).seq(2, Cumo::RObject[nil]).to_a, "the to_f of a nil")
    assert_equal([Cumo::Int64[5], Cumo::Int64[6]], Cumo::RObject.new(2).seq(Cumo::Int64[5]).to_a)
    assert_raise(TypeError) { Cumo::Int64.new(2).seq(Cumo::Int64[1, 2]) }
    assert_raise(TypeError) { Cumo::Int64.new(2).seq("1") }
  end

  test "an integer linspace between Integers is exact past 2**53" do
    big = 2**53 + 1
    signed = [[big, big + 3], [big, big + 1000], [big + 1000, big], [-big, -big - 1000], [-big - 1000, -big],
              [0, 2**62 + 3], [-(2**63), 2**63 - 1], [2**63 - 1, -(2**63)]]
    unsigned = [[big, big + 1000], [0, 2**64 - 1], [2**64 - 1, 0], [2**64 - 4, 2**64 - 1]]
    { Cumo::Int64 => signed, Cumo::UInt64 => signed + unsigned, Cumo::Int32 => signed, Cumo::UInt8 => signed }.each do |dtype, ends|
      ends.each do |x1, x2|
        [2, 4, 7, 1000].each do |n|
          points = Array.new(n) { |i| (x1 + Rational((x2 - x1) * i, n - 1)).truncate }
          want = Cumo::UInt64.cast(points.map { |x| x % 2**64 })
          assert_equal(dtype.cast(want).to_a, dtype.linspace(x1, x2, n).to_a, "#{dtype}.linspace(#{x1}, #{x2}, #{n})")
        end
        assert_equal(dtype.cast(Cumo::UInt64[x1 % 2**64]).to_a, dtype.linspace(x1, x2, 1).to_a)
      end
    end
    assert_equal([2**53, 2**53], Cumo::Int64.linspace(big, 2.0**53, 2).to_a, "a Float end")
    assert_equal([2**53, 2**63 - 1], Cumo::Int64.linspace(big, 2**63, 2).to_a, "an end out of 64 bits")
    assert_equal([2**64 - 1, 2**62, 2**63], Cumo::UInt64.linspace(-1, 2**63, 3).to_a, "ends that share no 64-bit type")
  end

  test "linspace and logspace drop the fraction of the number of points" do
    counts = { 3.9 => 3, Rational(7, 2) => 3, 2.5 => 2, 1.9 => 1, 0.5 => 0, -0.5 => 0 }
    [Cumo::DFloat, Cumo::SFloat, Cumo::Int32, Cumo::RObject].each do |dtype|
      counts.each { |n, want| assert_equal(dtype.linspace(3, 5, want).to_a, dtype.linspace(3, 5, n).to_a, "#{dtype} #{n}") }
    end
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      counts.each { |n, want| assert_equal(dtype.logspace(3, 5, want).to_a, dtype.logspace(3, 5, n).to_a, "#{dtype} #{n}") }
    end
    assert_equal([3, 4, 5], Cumo::DFloat.linspace(3, 5, 3.9).to_a)
    assert_equal([1000, 10_000, 100_000], Cumo::DFloat.logspace(3, 5, 3.9).to_a)

    %i[linspace logspace].each do |name|
      assert_raise(ArgumentError) { Cumo::DFloat.public_send(name, 3, 5, -1.5) }
      [Float::NAN, Float::INFINITY, 2**70].each { |n| assert_raise(RangeError) { Cumo::DFloat.public_send(name, 3, 5, n) } }
      ["3", [3], false].each { |n| assert_raise(TypeError) { Cumo::DFloat.public_send(name, 3, 5, n) } }
    end
    assert_raise(TypeError) { Cumo::DFloat.linspace(3, 5, nil) }
    assert_equal(50, Cumo::DFloat.logspace(3, 5, nil).size)
  end

  test "diagonal drops the fraction of an offset" do
    a = Cumo::Int32.new(3, 3).seq
    { 1.0 => 1, 1.9 => 1, Rational(3, 2) => 1, 1.0.prev_float => 0, -0.5 => 0, -1.0 => -1, -1.9 => -1 }.each do |given, k|
      assert_equal(a.diagonal(k).to_a, a.diagonal(given).to_a, given)
      assert_equal(a.trace(k), a.trace(given), given)
      assert_equal(Cumo::Int32[1, 2].diag(k), Cumo::Int32[1, 2].diag(given), given)
    end
    assert_equal([1, 5], a.diagonal(1.0).to_a)
    assert_equal([3, 7], a.diagonal([1, 0], 1.0).to_a)
    assert_equal([3, 7], a.diagonal(1.0, [1, 0]).to_a)
  end

  test "diagonal refuses an offset that is not a number" do
    a = Cumo::Int32.new(3, 3).seq
    ["1", :a, true, false, 0..1, { axis: 0 }, Cumo::Int32.cast(1), Cumo::Int32[0, 1]].each do |k|
      assert_raise(TypeError, k.inspect) { a.diagonal(k) }
      assert_raise(TypeError, k.inspect) { a.trace(k) }
    end
    [1e30, Float::NAN, Float::INFINITY].each { |k| assert_raise(RangeError, k.to_s) { a.diagonal(k) } }
    [3.0, -3.0].each { |k| assert_raise(ArgumentError, k.to_s) { a.diagonal(k) } }
    [[1, 1.0], [1.0, false], [false, 1]].each do |args|
      assert_raise(ArgumentError.new("offset is given twice")) { a.diagonal(*args) }
    end
  end

  test "diagonal takes nil as an argument left out" do
    a = Cumo::Int32.new(3, 3).seq
    [[nil], [nil, nil]].each { |args| assert_equal([0, 4, 8], a.diagonal(*args).to_a) }
    [[1, nil], [nil, 1]].each { |args| assert_equal([1, 5], a.diagonal(*args).to_a) }
    a = Cumo::Int32.new(2, 3, 4)
    [[nil, [0, 1]], [[0, 1], nil]].each { |args| assert_equal([4, 2], a.diagonal(*args).shape) }
  end

  test "an offset and a number of points are converted to an integer once" do
    calls = []
    number = lambda do |i, &block|
      Object.new.tap do |o|
        o.define_singleton_method(:to_int) do
          calls << :to_int
          block&.call
          i
        end
      end
    end

    a = Cumo::Int32.new(6).seq
    assert_equal([1, 5], a.diagonal(number.call(1) { a.reshape!(2, 3) }).to_a)
    assert_equal([[0, 1, 0], [0, 0, 2], [0, 0, 0]], Cumo::Int32[1, 2].diag(number.call(1)).to_a)
    assert_equal([3, 4, 5], Cumo::DFloat.linspace(3, 5, number.call(3)).to_a)
    assert_equal([1000, 10_000, 100_000], Cumo::DFloat.logspace(3, 5, number.call(3)).to_a)
    assert_equal([:to_int] * 4, calls)
  end

  test "linspace over objects gives the end the class of the other elements" do
    a = Cumo::RObject.linspace(0, 1, 50).to_a
    assert_equal([Float], a.map(&:class).uniq)
    assert_equal([0.0, 1.0], a.values_at(0, -1))
    assert_equal([Time.at(0), Time.at(5), Time.at(10)], Cumo::RObject.linspace(Time.at(0), Time.at(10), 3).to_a)
    assert_equal(Time.at(1), Cumo::RObject.linspace(Time.at(0), Time.at(1), 50).to_a[-1])
    a = Cumo::RObject.logspace(0, 1, 50, 2).to_a
    assert_equal([[Float], 2.0], [a.map(&:class).uniq, a[-1]])
    assert_equal(Float::INFINITY, Cumo::RObject.linspace(0, Float::INFINITY, 3).to_a[-1])
    assert_equal(1e308, Cumo::RObject.linspace(-1e308, 1e308, 2).to_a[-1])
  end

  test "linspace and logspace of a narrow type do not round the step to the type" do
    [Cumo::HFloat, Cumo::BFloat, Cumo::SFloat].each do |dtype|
      [[0, 1, 100_000], [-1000, 1, 999], [0.1, 0.9, 70]].each do |x1, x2, n|
        want = dtype.cast(Cumo::DFloat.linspace(x1, x2, n))
        assert_equal(want.to_a, dtype.linspace(x1, x2, n).to_a, "#{dtype}.linspace(#{x1}, #{x2}, #{n})")
      end
      want = dtype.cast(2.0)**dtype.cast(Cumo::DFloat.linspace(0, 1, 100_000))
      assert_equal(want.to_a, dtype.logspace(0, 1, 100_000, 2).to_a, "#{dtype}.logspace")
    end
    assert_equal([-60_000, 60_000], Cumo::HFloat.linspace(-60_000, 60_000, 2).to_a)
    assert_equal(0, Cumo::HFloat.linspace(-3.3, 3.3, 11).to_a[5])
    [Cumo::BFloat, Cumo::SFloat].each do |dtype|
      assert_equal(dtype[-3e38, 3e38].to_a, dtype.linspace(-3e38, 3e38, 2).to_a, dtype)
    end
    { Cumo::HFloat => 2.0**-11, Cumo::BFloat => 2.0**-8 }.each do |dtype, half|
      x = 1 + half + 2.0**-30
      assert_equal(dtype[x, x].to_a, dtype.linspace(x, x, 2).to_a, "#{dtype} rounds each end once")
    end
  end

  test "linspace and logspace take a one-element array for the number it holds" do
    [Cumo::Int8[-100, 0, 100], Cumo::HFloat[-60_000, 60_000]].each do |x|
      first, last = x.to_a.minmax
      [Cumo::DFloat, Cumo::RObject].each do |dtype|
        assert_equal([first, 0, last], dtype.linspace(x.min, x.max, 3).to_a, "#{dtype} over #{x.class}")
        assert_equal([last, 0, first], dtype.linspace(x.max, x.min, 3).to_a, "#{dtype} over #{x.class} downward")
      end
    end
    assert_equal([1 + 2i, 2 + 1i, 3], Cumo::DComplex.linspace(Cumo::DComplex[[1 + 2i]], Cumo::Int8.cast(3), 3).to_a)
    first = Cumo::DFloat[2].inplace
    last = Cumo::DFloat[6].inplace
    assert_equal([2, 4, 6], Cumo::DFloat.linspace(first, last, 3).to_a)
    assert_equal([4, 16, 64], Cumo::DFloat.logspace(first, last, 3, 2).to_a)
    assert_equal([[2], [6]], [first.to_a, last.to_a])
  end

  test "linspace and logspace do not write into the arrays marked inplace that they take" do
    points = ->(name, *args) { Cumo::RObject.public_send(name, *args).to_a.map(&:to_a) }
    source = Cumo::DFloat[7, 3, 2, 6]
    ends = [Cumo::DFloat, Cumo::Int32, Cumo::RObject].map { |type| [type[2, 3], type[6, 7]] }
    ends << [source[[2, 1]], source[[3, 0]]]
    ends.each do |x1, x2|
      [[x1.inplace, x2], [x1, x2.inplace], [x1.inplace, x2.inplace], [x1.dup.inplace!, x2.dup.inplace!]].each do |args|
        marks = args.map(&:inplace?)
        message = "#{x1.class} #{marks}"
        assert_equal([[2, 3], [4, 5], [6, 7]], points.(:linspace, *args, 3), message)
        assert_equal([[4, 8], [16, 32], [64, 128]], points.(:logspace, *args, 3, 2), message)
        assert_false(Cumo::RObject.linspace(*args, 1)[0].inplace?, message)
        assert_raise(TypeError) { Cumo::DFloat.linspace(*args, 3) }
        assert_raise(TypeError) { Cumo::DFloat.logspace(*args, 3) }
        assert_equal([[[2, 3], [6, 7]], marks], [args.map(&:to_a), args.map(&:inplace?)], message)
      end
    end
    [Cumo::DFloat.cast(2), Cumo::DFloat[2], Cumo::DFloat[2, 4]].each do |base|
      held = base.to_a
      want = (0..2).map { |i| (base**i).to_a }
      marked = base.inplace
      assert_equal(want, points.(:logspace, 0, 2, 3, marked))
      assert_equal([held, true], [marked.to_a, marked.inplace?])
    end
  end

  test "seq and logseq do not write into the arrays marked inplace that they take" do
    points = ->(name, *args) { Cumo::RObject.new(3).public_send(name, *args).to_a.map(&:to_a) }
    source = Cumo::DFloat[7, 3, 2, 1]
    ends = [Cumo::DFloat, Cumo::Int32, Cumo::RObject].map { |type| [type[2, 3], type[1, 7]] }
    ends << [source[[2, 1]], source[[3, 0]]]
    ends.each do |beg, step|
      default_base = points.(:logseq, beg, step)
      [[beg.inplace, step], [beg, step.inplace], [beg.inplace, step.inplace], [beg.dup.inplace!, step.dup.inplace!],
       [beg.inplace.freeze, step.inplace.freeze]].each do |args|
        marks = args.map(&:inplace?)
        message = "#{beg.class} #{marks}"
        assert_equal([[2, 3], [3, 10], [4, 17]], points.(:seq, *args), message)
        assert_equal([[2, 3], [3, 10], [4, 17]], points.(:indgen, *args), message)
        assert_equal([[2, 3], [3, 4], [4, 5]], points.(:seq, args[0]), message)
        assert_equal([[0, 0], [1, 7], [2, 14]], points.(:seq, nil, args[1]), message)
        assert_equal([[4, 8], [8, 1024], [16, 131072]], points.(:logseq, *args, 2), message)
        assert_equal(default_base, points.(:logseq, *args), message)
        assert_equal([[[2, 3], [1, 7]], marks], [args.map(&:to_a), args.map(&:inplace?)], message)
      end
    end
    [Cumo::DFloat.cast(2), Cumo::DFloat[2], Cumo::DFloat[2, 4], Cumo::Int32[2, 4], Cumo::RObject[2, 4]].each do |base|
      held = base.to_a
      want = (0..2).map { |i| (base**i).to_a }
      [base.inplace, base.dup.inplace!, base.inplace.freeze].each do |marked|
        assert_equal(want, points.(:logseq, 0, 1, marked))
        assert_equal([held, true], [marked.to_a, marked.inplace?])
      end
    end
  end

  test "comparing a number marked inplace does not allocate device memory for it" do
    a = Cumo::DFloat.cast(1).inplace!
    assert_true(a == Cumo::DFloat.cast(1))
    assert_false(a.free)
  end

  test "seq and logseq round the step to the type first" do
    [Cumo::HFloat, Cumo::BFloat, Cumo::SFloat].each do |dtype|
      step = dtype.cast(0.1).to_a[0]
      want = dtype.cast((0...300).map { |i| 1 + step * i })
      assert_equal(want.to_a, dtype.new(300).seq(1, 0.1).to_a, "#{dtype}#seq")
      assert_equal((dtype.cast(2.0)**(want / 16)).to_a, dtype.new(300).logseq(1.0 / 16, 0.1 / 16, 2).to_a, "#{dtype}#logseq")
    end
    assert_equal(Cumo::HFloat[-2.0**-24 + 3 * 1.3330078125].to_a, Cumo::HFloat.new(4).seq(-2.0**-24, 1.3330078125)[-1..].to_a)
  end

  test "an integer seq and linspace of a fractional step do not fall one short" do
    want = [-5, -4, -3, -3, -2, -1, -1, 0, 0, 1, 1, 2, 3, 3, 4, 5]
    assert_equal(want, Cumo::Int32.linspace(-5, 5, 16).to_a)
    assert_equal(want.map(&:-@), Cumo::Int32.linspace(5, -5, 16).to_a)
    assert_equal(want.map { |i| -i % 2**64 }, Cumo::UInt64.new(16).seq(5, -2.0 / 3).to_a)
    [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64,
     Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64].each do |dtype|
      [26, 51].each do |n|
        step = -10 / (n - 1.0)
        want = Array.new(n) { |i| (11 + step * i).to_i }
        assert_equal(want, dtype.new(n).seq(11, step).to_a, "#{dtype}#seq, #{n} points")
        assert_equal(want, dtype.linspace(11, 1, n).to_a, "#{dtype}.linspace, #{n} points")
      end
    end
  end

  test "an integer seq of a fractional start and step rounds as Ruby does" do
    x = Cumo::Int32.new(3, 3).fill(7)
    x[[2, 0], true].seq(0.1, 0.3)
    want = Array.new(6) { |i| (0.1 + 0.3 * i).to_i }
    assert_equal([want[3..], [7, 7, 7], want[..2]], x.to_a)
  end

  test "an integer seq of a whole step is exact where the product passes 2**53" do
    assert_equal([-2, 2**53 - 3], Cumo::Int64.new(4).seq(-2**54, 2**53 - 1).to_a[2..])
    assert_equal([-2, 2**53 - 3], Cumo::Int64.new(4).seq(-2.0**54, 2.0**53 - 1).to_a[2..])
  end

  test "seq wraps an out-of-range start the way fill and cast do" do
    # f_seq answers a double for the integer types, and the device saturates an
    # out-of-range double, so a negative start collapsed to zero.
    assert_equal([254, 255, 0, 1], Cumo::UInt8.new(4).seq(-2).to_a)
    assert_equal([65534, 65535, 0, 1], Cumo::UInt16.new(4).seq(-2).to_a)
    assert_equal([4294967294, 4294967295, 0, 1], Cumo::UInt32.new(4).seq(-2).to_a)
    assert_equal([18446744073709551614, 18446744073709551615, 0, 1], Cumo::UInt64.new(4).seq(-2).to_a)
    assert_equal([56, 57, 58], Cumo::UInt8.new(3).seq(-200).to_a)
    # a negative step walks the same way
    assert_equal([0, 255, 254, 253], Cumo::UInt8.new(4).seq(0, -1).to_a)

    # every start seq accepts answers what fill and cast answer for it
    [Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64,
     Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64].each do |dtype|
      [-2, -1, 0, 1, 3].each do |beg|
        assert_equal(dtype.new(1).fill(beg).to_a, dtype.new(1).seq(beg).to_a, "#{dtype} seq(#{beg})")
        assert_equal(dtype.cast(beg).to_a, dtype.new(1).seq(beg).to_a, "#{dtype} seq(#{beg}) vs cast")
      end
    end

    # UInt64 holds everything from 2**63 up exactly, and fill and cast answer
    # those starts exactly, so seq has to as well
    [2**63, 2**63 + 2**53, 2**64 - 2048].each do |beg|
      assert_equal(Cumo::UInt64.new(1).fill(beg).to_a, Cumo::UInt64.new(1).seq(beg).to_a,
                   "UInt64 seq(#{beg})")
      assert_equal(Cumo::UInt64.cast(beg).to_a, Cumo::UInt64.new(1).seq(beg).to_a,
                   "UInt64 seq(#{beg}) vs cast")
    end

    # a view and a 9-d shape run the other dimension-specialised kernels
    assert_equal([254, 0], Cumo::UInt8.new(2, 2).seq(-2)[true, 0].to_a)
    assert_equal([254, 255, 0, 1], Cumo::UInt8.new(*([2] * 9)).seq(-2).to_a.flatten.first(4))

    # the signed types and the positive overflows are unchanged
    assert_equal([-56, -55, -54], Cumo::Int8.new(3).seq(200).to_a)
    assert_equal([44, 45, 46], Cumo::UInt8.new(3).seq(300).to_a)
    assert_equal([25536, 25537, 25538], Cumo::Int16.new(3).seq(-40000).to_a)
    # the floats never go through the integer conversion
    assert_equal([-2.5, -1.5, -0.5], Cumo::DFloat.new(3).seq(-2.5).to_a)
    assert_equal([-2.5, -1.5, -0.5], Cumo::SFloat.new(3).seq(-2.5).to_a)
  end

  test "a numeric on the left of an operator allocates only its result" do
    omit_unless_total_bytes_counts_arrays
    # coerce cast the numeric to a 0-dimensional array, which took a whole
    # kernel launch to fill. Measured in a child, or blocks another test left
    # in the pool serve the allocation and total_bytes does not move.
    script = <<~'RUBY'
      require "cumo/narray"
      pool = Cumo::CUDA::MemoryPool
      unless pool.enabled?
        print "no-pool"
        exit
      end
      a = Cumo::SFloat.new(256).seq
      keep = []
      100.times { keep << 0.5 * a }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      pool.free_all_blocks
      keep.clear
      GC.start
      pool.free_all_blocks
      before = pool.total_bytes
      keep = []
      100.times { keep << 0.5 * a }
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      print pool.total_bytes - before
    RUBY
    lib = File.expand_path("../lib", __dir__)
    out = IO.popen([RbConfig.ruby, "-I#{lib}", "-e", script], &:read)
    omit("memory pool is disabled") if out == "no-pool"
    # 100 results of 1 KiB each. The 0-dimensional operand coerce built would
    # add another 100 of the pool's 512 byte bins.
    assert_operator(Integer(out), :<, 100 * (1024 + 512))
  end

  test "a numeric on the left answers what the same value as an array answers" do
    [Cumo::SFloat, Cumo::DFloat, Cumo::Int32, Cumo::Int64].each do |dtype|
      a = dtype[1, 2, 3, 4]
      spread = dtype.new(4).fill(2)
      assert_equal((spread + a).to_a, (2 + a).to_a, "#{dtype} 2 + a")
      assert_equal((spread - a).to_a, (2 - a).to_a, "#{dtype} 2 - a")
      assert_equal((spread * a).to_a, (2 * a).to_a, "#{dtype} 2 * a")
      assert_equal((spread / a).to_a, (2 / a).to_a, "#{dtype} 2 / a")
      assert_equal((spread % a).to_a, (2 % a).to_a, "#{dtype} 2 % a")
      assert_equal((spread**a).to_a, (2**a).to_a, "#{dtype} 2 ** a")
      assert_equal((spread < a).to_a, (2 < a).to_a, "#{dtype} 2 < a")
      assert_equal((spread <= a).to_a, (2 <= a).to_a, "#{dtype} 2 <= a")
    end

    # the operand order is not commuted: a view, a 9-d shape and an index-backed
    # view all reach the same elements
    view = Cumo::SFloat.new(2, 3).seq(1).transpose
    assert_equal((Cumo::SFloat.new(3, 2).fill(2.0) - view).to_a, (2.0 - view).to_a, "view")
    idx = Cumo::SFloat.new(6).seq(1)[[3, 1, 2]]
    assert_equal((Cumo::SFloat.new(3).fill(2.0) - idx).to_a, (2.0 - idx).to_a, "index view")
    deep = Cumo::SFloat.new(*([2] * 9)).seq(1)
    assert_equal((Cumo::SFloat.new(*([2] * 9)).fill(2.0) / deep).to_a.flatten,
                 (2.0 / deep).to_a.flatten, "9-d")
    assert_equal([], (0.5 * Cumo::SFloat.new(0)).to_a, "empty")

    # dividing by an element that is zero still raises from the left
    assert_raise(ZeroDivisionError) { 3 / Cumo::Int32[1, 0, 2] }
    assert_raise(ZeroDivisionError) { 3 % Cumo::Int32[1, 0, 2] }
    # and an out-of-range numeric still raises where casting it raised
    assert_raise(RangeError) { 2**40 * Cumo::Int32[1, 2] }
  end

  test "a numeric cast to a 0-dimensional array still reads back" do
    # the value stays a Ruby numeric until something asks for the element
    [Cumo::SFloat, Cumo::DFloat, Cumo::Int32, Cumo::UInt8, Cumo::DComplex].each do |dtype|
      assert_equal([3], dtype.cast(3).to_a, "#{dtype} cast(3).to_a")
      assert_equal([3], dtype.cast(3).dup.to_a, "#{dtype} cast(3).dup")
      assert_equal([3], Marshal.load(Marshal.dump(dtype.cast(3))).to_a, "#{dtype} marshal")
      assert_equal([9], (dtype.cast(3) * dtype[3]).to_a, "#{dtype} cast * array")
      assert_equal([6], (dtype.cast(3) + dtype.cast(3)).to_a, "#{dtype} cast + cast")
      w = dtype.cast(3)
      w.store(5)
      assert_equal([5], w.to_a, "#{dtype} cast then store")
      assert_not_equal("", dtype.cast(3).inspect, "#{dtype} cast.inspect")
    end
    assert_equal([1], Cumo::Bit.cast(1).to_a)
    assert_equal([1.5], Cumo::RObject.cast(1.5).to_a)
    # the range check still happens where casting it happened
    assert_raise(RangeError) { Cumo::Int32.cast(2**40) }
    assert_raise(RangeError) { Cumo::Int32[1, 2].coerce(2**40) }
    assert_equal([Cumo::SFloat, Cumo::SFloat],
                 Cumo::SFloat[1, 2].coerce(1.0).map(&:class))
  end

  sub_test_case "a Rational and another Numeric count as a Float" do
    def setup
      @numerics = [1/2r, Class.new(Numeric) { def to_f = 0.5 }.new]
      @pairs = @numerics.map { |number| [0.5, number] } << [2.0, 2r] << [-1 / 3.0, -1/3r]
      @reals = [Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat, Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64,
                Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64]
    end

    def assert_same_array(expected, actual, message)
      assert_equal([expected.class, expected.shape, expected.to_binary], [actual.class, actual.shape, actual.to_binary], message)
    end

    test "in an operation" do
      names = { @reals => %i[+ - * / % ** eq ne > >= < <=], [Cumo::SComplex, Cumo::DComplex] => %i[+ - * / ** eq ne] }
      names.each do |dtypes, ops|
        dtypes.product(ops, @pairs) do |dtype, op, (float, number)|
          a = dtype[3, 1, 2]
          assert_same_array(a.public_send(op, float), a.public_send(op, number), "#{dtype} #{op} #{number.class} #{float}")
        end
      end
      @reals.each do |dtype|
        a = dtype[3, 1, 2]
        %i[+ - * / **].each { |op| assert_same_array(0.5.public_send(op, a), (1/2r).public_send(op, a), "Rational #{op} #{dtype}") }
        a.divmod(0.5).zip(a.divmod(1/2r)) { |expected, actual| assert_same_array(expected, actual, "#{dtype} divmod") }
      end
    end

    test "in an operation in place" do
      a = Cumo::SFloat[3, 1, 2]
      a.inplace * (1/2r)
      assert_equal([1.5, 0.5, 1.0], a.to_a)
    end

    test "as the value to store" do
      [*@reals, Cumo::SComplex, Cumo::DComplex, Cumo::Bit].each do |dtype|
        expected = dtype[3, 1, 2]
        expected[1] = 2.5
        a = dtype[3, 1, 2]
        a[1] = 5/2r
        assert_same_array(expected, a, dtype)
        assert_same_array(dtype.new(3).store(2.5), dtype.new(3).store(5/2r), dtype)
      end
      a = Cumo::DFloat[3, 1, 2]
      @numerics.each { |number| assert_equal([0.5, 0.5, 0.5], a.fill(0).store(number).to_a) }
      a[Cumo::Bit[1, 0, 1]] = 5/2r
      assert_equal([2.5, 0.5, 2.5], a.to_a)
    end

    test "in Cumo::NMath" do
      @numerics.each do |number|
        assert_same_array(Cumo::NMath.sqrt(0.5), Cumo::NMath.sqrt(number), number.class)
        assert_same_array(Cumo::NMath.atan2(Cumo::SFloat[1, 2], 0.5), Cumo::NMath.atan2(Cumo::SFloat[1, 2], number), number.class)
      end
    end

    test "but stay what they are in an RObject" do
      # a Rational equals the Float of the same value
      [(1/2r)**Cumo::RObject[2, 3], 1/2r + Cumo::RObject[2, 3], Cumo::RObject.new(2).store(1/2r)].each do |a|
        assert_equal([Rational, Rational], a.to_a.map(&:class))
      end
      assert_equal([1/4r, 1/8r], ((1/2r)**Cumo::RObject[2, 3]).to_a)
      assert_equal(Cumo::RObject, Cumo::DFloat[1, 2].outer(1/2r).class)
      assert_equal(Cumo::RObject, Cumo::NArray[1/2r].class)
    end

    test "unless they do not convert to one" do
      number = Class.new(Numeric).new
      assert_raise(TypeError) { Cumo::DFloat[1, 2] * number }
      assert_raise(TypeError) { Cumo::DFloat[1, 2].store(number) }
      assert_raise(TypeError) { Cumo::NMath.sqrt(number) }
    end
  end

  test "every subscript form still answers after the null free was dropped" do
    # aref_md handed every dimension to the device free, even the ones whose
    # subscript is a range or true and never allocated an index array. Freeing
    # NULL costs a pool lookup and a driver call per dimension per subscript.
    # There is no Ruby-visible signal for the call itself, so this only pins
    # that each form of subscript still reaches the elements it should.
    a = Cumo::SFloat.new(4, 4).seq(1)
    assert_equal([[1.0, 2.0], [5.0, 6.0]], a[0..1, 0..1].to_a, "range, range")
    assert_equal(a.to_a, a[true, true].to_a, "true, true")
    assert_equal([[6.0, 8.0], [14.0, 16.0]], a[[1, 3], [1, 3]].to_a, "index, index")
    assert_equal([[5.0, 6.0, 7.0, 8.0], [13.0, 14.0, 15.0, 16.0]], a[[1, 3], true].to_a, "index, true")
    assert_equal([[2.0, 4.0], [10.0, 12.0]], a[[0, 2], [1, 3]].to_a, "index, index again")
    assert_equal([2.0, 6.0, 10.0, 14.0], a[true, 1].to_a, "true, scalar")
    assert_equal([[1.0, 3.0], [9.0, 11.0]], a[(0..3).step(2), (0..3).step(2)].to_a, "step, step")
    assert_equal(6.0, a[1, 1].to_a[0], "scalar, scalar")
    deep = Cumo::SFloat.new(2, 2, 2, 2).seq(1)
    assert_equal(deep.to_a, deep[true, true, true, true].to_a, "4-d all true")
    assert_equal([[2.0, 4.0], [6.0, 8.0]], deep[0, true, true, 1].to_a, "4-d mixed")
    assert_equal(deep[[1, 0], true, true, true].to_a.flatten.sort,
                 deep.to_a.flatten.sort, "4-d index on the outer axis")
  end

  test "an integer divided or reduced by a numeric zero still raises" do
    assert_raise(ZeroDivisionError) { Cumo::Int32[1, 2, 3] / 0 }
    assert_raise(ZeroDivisionError) { Cumo::Int32[[1, 2], [3, 4]][true, 0] / 0 }
    assert_raise(ZeroDivisionError) { Cumo::Int32[1, 2, 3] % 0 }
    assert_equal([0, 1, 1], (Cumo::Int32[1, 2, 3] / 2).to_a)
    assert_equal([1, 0, 1], (Cumo::Int32[1, 2, 3] % 2).to_a)
  end

  test "the operators that take a numeric operand answer what Numo answers" do
    ints = Cumo::Int32[7, 3, 100]
    assert_equal([5, 1, 4], (ints & 5).to_a)
    assert_equal([7, 7, 101], (ints | 5).to_a)
    assert_equal([2, 6, 97], (ints ^ 5).to_a)
    assert_equal([28, 12, 400], (ints << 2).to_a)
    assert_equal([1, 0, 25], (ints >> 2).to_a)
    floats = Cumo::SFloat[7, -3, 100]
    assert_equal([-7, -3, -100], floats.copysign(-1).to_a)
    assert_equal([7, 3, 100], floats.copysign(1).to_a)
  end

  test "a reduction over a strided view does not copy the operand" do
    omit_unless_total_bytes_counts_arrays
    # In a child, or blocks another test left in the pool serve the copy and it
    # does not show up in total_bytes.
    script = <<~'RUBY'
      require "cumo/narray"
      pool = Cumo::CUDA::MemoryPool
      unless pool.enabled?
        print "no-pool"
        exit
      end
      a = Cumo::SFloat.new(1024, 1024).seq
      a.transpose.sum(axis: -1)
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      pool.free_all_blocks
      before = pool.total_bytes
      a.transpose.sum(axis: -1)
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      print pool.total_bytes - before
    RUBY
    lib = File.expand_path("../lib", __dir__)
    out = IO.popen([RbConfig.ruby, "-I#{lib}", "-e", script], &:read)
    omit("memory pool is disabled") if out == "no-pool"
    assert_operator(Integer(out), :<, 1024 * 1024 * 4)
  end

  test "a reduction answering an index copies a strided view" do
    # The index the kernel answers counts along memory, so a strided operand
    # would answer an index into the base rather than into the view.
    a = Cumo::Int32.new(6, 5).seq
    v = a[true, 1..3]
    assert_equal([15, 16, 17], v.max_index(axis: 0).to_a)
    assert_equal([2, 5, 8, 11, 14, 17], v.max_index(axis: 1).to_a)
  end

  test "copy of an RObject view stays on the host" do
    # RObject data is host memory, so it must not take the kernel path
    a = Cumo::RObject.cast([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    assert_equal([[7, 8, 9], [1, 2, 3]], a[[2, 0], true].copy.to_a)
    assert_equal([[1, 4, 7], [2, 5, 8], [3, 6, 9]], a.transpose.copy.to_a)
  end

  test "expand_dims stops at the maximum number of dimensions" do
    max = 12 # CUMO_NA_MAX_DIMENSION
    a = Cumo::DFloat.zeros(*([2] * (max - 1)))
    assert_equal(max, a.expand_dims(0).ndim)
    assert_equal(max, a.expand_dims(max - 1).ndim)
    b = Cumo::DFloat.zeros(*([2] * max))
    assert_raise(Cumo::NArray::DimensionError) { b.expand_dims(0) }
    assert_raise(Cumo::NArray::DimensionError) { b.expand_dims(max) }
    # dimensions no adjacent pair of which ndloop can contract, so the loop
    # reaches the kernel with every one of them
    base = Cumo::DFloat.zeros(*([3] * max))
    view = base[*([0..1] * max)]
    assert_raise(Cumo::NArray::DimensionError) { view.expand_dims(max / 2) }
    view.fill(9.0)
    assert_equal(view.size, base.flatten.eq(9.0).count_true)
  end

  test "expand_dims inserts an axis that keeps the view contiguous" do
    b = Cumo::Int32.new(4, 3).seq
    bases = [
      b,
      b[1..3, true],
      b.reverse(0),
      Cumo::Int32.new(4, 3, 2).seq[true, true, 0],
      b[[3, 2, 1, 0], true],
    ]

    bases.each do |x|
      (0..x.ndim).each do |k|
        args = ([true] * k) + [:new] + ([true] * (x.ndim - k))
        e = x.expand_dims(k)
        assert { e.to_a == x[*args].to_a }
        assert { e.contiguous? == x[*args].contiguous? }
        assert { e.fortran_contiguous? == x[*args].fortran_contiguous? }
        assert { e.flatten.to_a == x.flatten.to_a }
        assert { e.to_binary == x.to_binary }
      end
    end

    assert { b.expand_dims(0).contiguous? }
    assert { b.expand_dims(2).contiguous? }
    assert { !b[[3, 2, 1, 0], true].expand_dims(0).contiguous? }
    assert { b.expand_dims(-3).to_a == b.expand_dims(0).to_a }
    assert { Cumo::Int32.cast(5).expand_dims(0).to_a == [5] }
    assert { b.expand_dims(1).reshape!(b.size).to_a == b.flatten.to_a }
  end

  test "a length-1 axis does not break contiguity" do
    b = Cumo::Int32.new(6, 4).seq

    assert { b.expand_dims(0).contiguous? }
    assert { b.expand_dims(2).contiguous? }
    assert { b.expand_dims(0).transpose(1, 0, 2).contiguous? }
    assert { b[2..2, 3..3].contiguous? }
    assert { !b[true, 1..2].contiguous? }
    assert { !b.transpose.contiguous? }

    v = b.expand_dims(1).transpose(0, 2, 1)
    assert { v.shape == [6, 4, 1] }
    assert { v.contiguous? }
    assert { v.flatten.to_a == b.flatten.to_a }
    assert { v.reshape(b.size).to_a == b.flatten.to_a }
    assert { v.to_binary == b.to_binary }

    w = b.expand_dims(0).transpose(1, 0, 2)
    assert { w.reshape(b.size).to_a == b.flatten.to_a }

    [b.expand_dims(0), b.expand_dims(2), v, w, b[2..2, 3..3],
     b.reverse(0).expand_dims(2), b[true, 1..2].expand_dims(1)].each do |x|
      assert { x.flatten.to_a == x.dup.flatten.to_a }
      assert { x.to_binary == x.dup.to_binary }
      assert { x.to_a == x.dup.to_a }
    end

    r = Cumo::DFloat.new(4, 1).seq.reverse(1)
    assert { r.contiguous? }
    r.reshape!(4)
    assert { r.to_a == [0.0, 1.0, 2.0, 3.0] }

    u = b.expand_dims(1).transpose(0, 2, 1)
    u.reshape!(b.size)
    assert { u.to_a == b.flatten.to_a }

    part = Cumo::Int32.new(6, 4).seq
    part[1..2, true].expand_dims(1).store(-7)
    assert { part.to_a == [[0, 1, 2, 3], [-7, -7, -7, -7], [-7, -7, -7, -7],
                           [12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]] }

    c = Cumo::DFloat.new(4, 4).seq
    t = c.expand_dims(1).transpose(0, 2, 1)
    ref = t.dup
    t.triu!
    ref.triu!
    assert { t.to_a == ref.to_a }
  end

  test "a length-1 axis leaves flatten on the stride path" do
    omit_unless_total_bytes_counts_arrays
    script = <<~'RUBY'
      require "cumo/narray"
      pool = Cumo::CUDA::MemoryPool
      unless pool.enabled?
        print "no-pool"
        exit
      end
      a = Cumo::Int32.new(1024, 64).seq.reverse
      a.flatten
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      pool.free_all_blocks
      costs = (0..2).flat_map do |k|
        args = ([true] * k) + [:new] + ([true] * (2 - k))
        [a.expand_dims(k), a[*args]].map do |v|
          Cumo::CUDA::Runtime.cudaDeviceSynchronize
          before = pool.total_bytes
          v.flatten
          Cumo::CUDA::Runtime.cudaDeviceSynchronize
          pool.total_bytes - before
        end
      end
      print costs.inspect
    RUBY
    lib = File.expand_path("../lib", __dir__)
    out = IO.popen([RbConfig.ruby, "-I#{lib}", "-e", script], &:read)
    omit("memory pool is disabled") if out == "no-pool"
    assert_equal "[0, 0, 0, 0, 0, 0]", out
  end

  test "kahan_sum keeps what a plain sum loses, in parallel" do
    nan = Float::NAN
    flat = lambda do |v|
      v = v.to_a if v.respond_to?(:ndim)
      v = v.first while v.is_a?(Array) && v.size == 1
      v
    end
    rel_err = lambda do |v, exact|
      ((Rational(flat.call(v)) - exact) / exact).abs
    end

    # one huge term and many tiny ones, which a sequential plain sum drops
    n = 100_000
    src = [1e16] + Array.new(n - 1) { 1.0 }
    exact = Rational(10**16) + (n - 1)
    a = Cumo::DFloat.cast(src)
    assert(rel_err.call(a.kahan_sum, exact) < 1e-15,
           "kahan_sum error #{rel_err.call(a.kahan_sum, exact).to_f}")

    # values spread widely enough that the tree a plain sum walks loses digits
    spread = Array.new(n) { |i| ((i * 2_654_435_761) % 1_000_003) / 1_000_003.0 - 0.5 }
    b = Cumo::DFloat.cast(spread)
    exact_spread = spread.map { |v| Rational(v) }.sum
    assert(rel_err.call(b.kahan_sum, exact_spread) < rel_err.call(b.sum, exact_spread),
           "kahan_sum #{rel_err.call(b.kahan_sum, exact_spread).to_f} should beat " \
           "the plain sum #{rel_err.call(b.sum, exact_spread).to_f}")

    # skipping NaN, and answering what the plain form does when there is none
    with_nan = Cumo::DFloat.cast([1e16, nan, 1.0, 2.0, nan, 3.0])
    kept = Cumo::DFloat.cast([1e16, 1.0, 2.0, 3.0])
    assert_equal(flat.call(kept.kahan_sum), flat.call(with_nan.kahan_sum(nan: true)))
    assert_equal(flat.call(kept.kahan_sum), flat.call(kept.kahan_sum(nan: true)))
    assert_equal(0.0, flat.call(Cumo::DFloat.cast([nan] * 8).kahan_sum(nan: true)))

    # a reduce axis long enough to be split across blocks, over a view
    base = Cumo::DFloat.new(4, 30_000).seq + 1
    [base, base[true, 29_999.step(0, -1)], base.transpose].each_with_index do |v, i|
      [0, 1].each do |ax|
        assert_in_delta(0, (v.kahan_sum(axis: ax) - v.sum(axis: ax)).abs.max, 1e-3,
                        "view #{i} axis #{ax}")
      end
    end

    c = Cumo::DComplex.cast(src.map { |x| Complex(x, -x) })
    got = flat.call(c.kahan_sum)
    assert(((Rational(got.real) - exact) / exact).abs < 1e-15, "complex real part")
    assert(((Rational(got.imag) + exact) / exact).abs < 1e-15, "complex imaginary part")
  end

  test "kahan_sum of values with an infinity is the infinity" do
    inf = Float::INFINITY
    nan = Float::NAN
    max = Float::MAX

    a = Cumo::DFloat[[inf, 1, 2], [1, -inf, 2], [2, inf, inf], [max, max, -1], [1, 1e16, -1e16]]
    sums = [inf, -inf, inf, inf, 1.0]
    assert_equal(sums, a.kahan_sum(axis: 1).to_a)
    assert_equal(sums, a.kahan_sum(axis: 1, nan: true).to_a)

    mixed = Cumo::DFloat[[inf, -inf, 1], [inf, nan, 1]]
    assert_equal([1, 1], mixed.kahan_sum(axis: 1).isnan.to_a)
    assert_equal([1, 0], mixed.kahan_sum(axis: 1, nan: true).isnan.to_a)
    assert_equal(inf, mixed.kahan_sum(axis: 1, nan: true)[1])

    # a reduce axis long enough to be split across blocks
    long = Cumo::DFloat.ones(3, 30_000)
    long[0, 12_345] = inf
    long[1, 29_999] = -inf
    assert_equal([inf, -inf, 30_000.0], long.kahan_sum(axis: 1).to_a)

    c = Cumo::DComplex[[Complex(inf, 1), Complex(1, 1e16), Complex(2, -1e16)],
                       [Complex(1, 3), Complex(1e16, -inf), Complex(-1e16, 4)]]
    [{}, { nan: true }].each do |opts|
      got = c.kahan_sum(axis: 1, **opts)
      assert_equal([inf, 1.0], got.real.to_a)
      assert_equal([1.0, -inf], got.imag.to_a)
    end
    got = Cumo::DComplex[[Complex(inf, nan), Complex(2, 3)], [Complex(5, -inf), Complex(nan, 7)]].kahan_sum(axis: 1, nan: true)
    assert_equal([2.0, 5.0], got.real.to_a)
    assert_equal([3.0, -inf], got.imag.to_a)
  end

  test "the index reductions answer the earliest extreme, and the first NaN with nan" do
    nan = Float::NAN
    inf = Float::INFINITY
    got = lambda do |a, op, nan_aware = false|
      v = nan_aware ? a.send(op, nan: true) : a.send(op)
      v = v.to_a if v.respond_to?(:ndim)
      v = v.first while v.is_a?(Array) && v.size == 1
      v
    end
    check = lambda do |label, a, want|
      %i[max_index min_index argmax argmin].each_with_index do |op, i|
        assert_equal(want[i], got.call(a, op), "#{label} #{op}")
      end
    end
    [Cumo::SFloat, Cumo::DFloat].each do |dtype|
      # long enough that the reduce axis is split across blocks
      n = 20_000
      body = (0...n).map { |i| (i * 7 % 101) - 50.0 }
      want = [body.each_with_index.max_by { |v, i| [v, -i] }[1],
              body.each_with_index.min_by { |v, i| [v, i] }[1]]
      check.call("#{dtype} plain", dtype.cast(body), [want[0], want[1], want[0], want[1]])

      # -inf must not lose to the identity, and every element being NaN or the
      # same value answers 0 as numo does
      check.call("#{dtype} all -inf", dtype.cast([-inf] * n), [0, 0, 0, 0])
      check.call("#{dtype} all +inf", dtype.cast([inf] * n), [0, 0, 0, 0])
      check.call("#{dtype} all NaN", dtype.cast([nan] * n), [0, 0, 0, 0])
      check.call("#{dtype} -inf 0 1 inf", dtype.cast([-inf, 0.0, 1.0, inf]), [3, 0, 3, 0])
      check.call("#{dtype} ties", dtype.cast([1.0, 2.0, 2.0, 1.0]), [1, 0, 1, 0])

      # without a NaN anywhere, nan: true has to answer what the plain form does
      clean = dtype.cast(body)
      %i[max_index min_index argmax argmin].each do |op|
        assert_equal(got.call(clean, op), got.call(clean, op, true), "#{dtype} #{op} nan: true, no NaN")
      end

      with_nan = dtype.cast([3.0, -1.0, nan, 1.0, nan])
      %i[max_index min_index argmax argmin].each do |op|
        assert_equal(2, got.call(with_nan, op, true), "#{dtype} #{op} takes the first NaN")
        assert_equal(op.to_s.include?("max") ? 0 : 1, got.call(with_nan, op),
                     "#{dtype} #{op} without nan skips NaN")
      end
    end

    [Cumo::Int32, Cumo::Int64].each do |dtype|
      lo = dtype == Cumo::Int32 ? -(2**31) : -(2**63)
      check.call("#{dtype} all min", dtype.cast([lo] * 100), [0, 0, 0, 0])
      check.call("#{dtype} ties", dtype.cast([1, 2, 2, 1]), [1, 0, 1, 0])
    end

    # a column whose every element is the identity's own value: the identity
    # has to lose to it, or the answer is the identity's index rather than the
    # first element of that column
    {
      "column of -inf" => [[[5.0, -inf], [6.0, -inf]], [[2, 1], [0, 1]]],
      "column of +inf" => [[[5.0, inf], [6.0, inf]], [[2, 1], [0, 1]]],
      "column of NaN" => [[[5.0, nan], [6.0, nan]], [[2, 1], [0, 1]]],
    }.each do |label, (src, want)|
      a = Cumo::DFloat.cast(src)
      assert_equal(want[0], a.max_index(axis: 0).to_a, "#{label} max_index")
      assert_equal(want[1], a.min_index(axis: 0).to_a, "#{label} min_index")
    end

    b = Cumo::DFloat.new(5, 24).seq
    [b, b.transpose, b[true, 23.step(0, -1)]].each_with_index do |v, vi|
      [0, 1].each do |ax|
        %i[max_index min_index argmax argmin].each do |op|
          assert_equal(v.send(op, axis: ax).to_a, v.send(op, axis: ax, nan: true).to_a,
                       "view #{vi} axis #{ax} #{op} over a view with no NaN")
        end
      end
    end
  end

  test "the nan-aware reductions skip NaN, and min and max answer NaN" do
    nan = Float::NAN
    flat = ->(v) { v.respond_to?(:ndim) ? v.to_a.flatten : [v] }
    nan_p = lambda do |v|
      return v.real.nan? || v.imag.nan? if v.is_a?(Complex)
      v.respond_to?(:nan?) && v.nan?
    end
    close = lambda do |got, want, label|
      g = flat.call(got)
      w = flat.call(want)
      assert_equal(w.size, g.size, label)
      g.zip(w).each_with_index do |(x, y), i|
        if nan_p.call(y)
          assert(nan_p.call(x), "#{label}[#{i}]: expected NaN, got #{x.inspect}")
        else
          assert_in_delta(0, (x - y).abs, (y.abs * 1e-5) + 1e-5, "#{label}[#{i}]")
        end
      end
    end

    [Cumo::SFloat, Cumo::DFloat].each do |dtype|
      with = dtype.cast([3.0, -1.0, nan, 1.0, 5.0])
      kept = dtype.cast([3.0, -1.0, 1.0, 5.0])
      %i[sum prod mean var stddev rms].each do |op|
        close.call(with.send(op, nan: true), kept.send(op), "#{dtype} #{op}")
      end
      %i[min max ptp].each { |op| close.call(with.send(op, nan: true), nan, "#{dtype} #{op}") }
      close.call(with.minmax(nan: true)[0], nan, "#{dtype} minmax min")
      close.call(with.minmax(nan: true)[1], nan, "#{dtype} minmax max")

      none = dtype.cast([nan] * 4)
      close.call(none.sum(nan: true), 0, "#{dtype} sum of all NaN")
      close.call(none.prod(nan: true), 1, "#{dtype} prod of all NaN")
      close.call(none.var(nan: true), 0, "#{dtype} var of all NaN")
      close.call(none.stddev(nan: true), 0, "#{dtype} stddev of all NaN")
      %i[mean rms min max ptp].each do |op|
        close.call(none.send(op, nan: true), nan, "#{dtype} #{op} of all NaN")
      end
    end

    # whole rows are NaN, so the answer is the plain reduction over the rows
    # that are left
    [Cumo::DFloat, Cumo::DComplex].each do |dtype|
      base = dtype.new(6, 40).seq + 1
      nan_rows = [1, 4]
      kept_rows = (0...6).to_a - nan_rows
      a = base.copy
      a[nan_rows, true] = nan
      kept = base[kept_rows, true]
      %i[sum mean var stddev rms].each do |op|
        close.call(a.send(op, axis: 0, nan: true), kept.send(op, axis: 0), "#{dtype} #{op} axis 0")
        close.call(a.send(op, nan: true), kept.send(op), "#{dtype} #{op} flat")
        close.call(a.transpose.send(op, axis: 1, nan: true), kept.transpose.send(op, axis: 1),
                   "#{dtype} #{op} transposed")
      end
      next if dtype == Cumo::DComplex

      # every column meets a NaN row, so every one of these is NaN
      all_nan = Cumo::DFloat.new(40).fill(nan)
      %i[min max ptp].each do |op|
        close.call(a.send(op, axis: 0, nan: true), all_nan, "#{dtype} #{op} axis 0")
        close.call(a.transpose.send(op, axis: 1, nan: true), all_nan, "#{dtype} #{op} transposed")
      end
      got = a.minmax(axis: 0, nan: true)
      close.call(got[0], all_nan, "#{dtype} minmax axis 0 min")
      close.call(got[1], all_nan, "#{dtype} minmax axis 0 max")
      # a column with no NaN keeps the plain answer
      clean = base[kept_rows, true]
      %i[min max ptp].each do |op|
        close.call(clean.send(op, axis: 0, nan: true), clean.send(op, axis: 0),
                   "#{dtype} #{op} axis 0 without nan")
      end
    end
  end

  test "a boolean mask reaches every element of a view and no others" do
    mask_expect = lambda do |a, m|
      flat = a.flatten.to_a
      bits = m.flatten.to_a
      flat.each_with_index.select { |_, i| bits[i] == 1 }.map(&:first)
    end
    check = lambda do |label, a, m|
      assert_equal(mask_expect.call(a, m), a[m].to_a, label)
    end
    # around a word of bits, and around the size the loop is split at
    [7, 31, 32, 33, 1000, 8191, 8192, 8193, 40_000].each do |n|
      a = Cumo::DFloat.new(n).seq
      check.call("1d n=#{n} half", a, a.gt(n / 2))
      check.call("1d n=#{n} none", a, a.gt(n * 2))
      check.call("1d n=#{n} all", a, a.ge(0))
      check.call("1d n=#{n} alternating", a, (a % 2).eq(0))
    end
    # rows long enough that the loop reaches the kernel; the transpose below is
    # the short-row case, and only an index on the innermost axis reaches the
    # loop as an index array
    base = Cumo::DFloat.new(8, 20_000).seq
    order = (0...20_000).to_a.shuffle(random: Random.new(3))
    views = {
      "contiguous" => base,
      "column slice" => base[true, 0.step(19_999, 2)],
      "reversed" => base[true, 19_999.step(0, -1)],
      "index array on the outer axis" => base[[7, 0, 3, 5, 1], true],
      "index array on the innermost axis" => base[true, order],
      "index array on both axes" => base[[7, 0, 3, 5, 1], order],
      "transposed" => base.transpose,
    }
    views.each do |label, v|
      check.call(label, v, v.gt(80_000))
      check.call("#{label} on a reversed mask", v, v.reverse.gt(80_000))
    end
  end

  # The expectations are built in Ruby out of the source's own bytes, so a
  # kernel that reached the wrong element cannot cancel out against a copy.
  swap_dtypes = [
    Cumo::UInt8, Cumo::Int16, Cumo::Int32, Cumo::Int64,
    Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex,
  ]
  swap_expect = lambda do |binary, elmsz|
    binary.b.each_char.each_slice(elmsz).map { |bytes| bytes.reverse.join }.join.b
  end

  test "swap_byte reverses the bytes of every element of a view" do
    rows, cols = 6, 8
    values = Array.new(rows * cols) { |i| (i * 37) % 251 }
    views = {
      "contiguous" => ->(a) { a },
      "column slice" => ->(a) { a[true, 2...6] },
      "reversed" => ->(a) { a[true, (cols - 1).step(0, -1)] },
      "row stride" => ->(a) { a[0.step(rows - 1, 2), true] },
      "index view" => ->(a) { a[[4, 1, 0, 3], true] },
      "column index" => ->(a) { a[true, [7, 0, 3]] },
      "transpose" => ->(a) { a.transpose },
    }
    swap_dtypes.each do |dtype|
      elmsz = dtype::ELEMENT_BYTE_SIZE
      src = dtype.cast(values).reshape(rows, cols)
      views.each do |what, take|
        v = take.call(src)
        assert_equal(swap_expect.call(v.to_binary, elmsz), v.swap_byte.to_binary.b, "#{dtype} #{what}")
      end
      # a 5-d shape runs past the dimension-specialised kernels
      deep = dtype.cast(values).reshape(2, 2, 2, 2, 3)
      assert_equal(swap_expect.call(deep.to_binary, elmsz), deep.swap_byte.to_binary.b, "#{dtype} 5d")
      slice = deep[true, 1, true, true, 0...2]
      assert_equal(swap_expect.call(slice.to_binary, elmsz), slice.swap_byte.to_binary.b, "#{dtype} 5d slice")
    end
  end

  # An inplace swap_byte hands the same address in on both sides, so a whole
  # element has to be read before any of it is written.
  test "an inplace swap_byte reverses in place" do
    values = Array.new(48) { |i| (i * 37) % 251 }
    swap_dtypes.each do |dtype|
      elmsz = dtype::ELEMENT_BYTE_SIZE
      want = swap_expect.call(dtype.cast(values).to_binary, elmsz)

      flat = dtype.cast(values)
      flat.inplace.swap_byte
      assert_equal(want, flat.to_binary.b, "#{dtype} flat")

      whole = dtype.cast(values).reshape(6, 8)
      view = whole[true, 2...6]
      before = swap_expect.call(view.to_binary, elmsz)
      view.inplace.swap_byte
      assert_equal(before, view.to_binary.b, "#{dtype} view")
      untouched = whole[true, 0...2]
      assert_equal(dtype.cast(values).reshape(6, 8)[true, 0...2].to_binary.b, untouched.to_binary.b,
                   "#{dtype} beyond the view")
    end
  end

  test "hton, to_network, to_vacs and to_host go through swap_byte" do
    a = Cumo::Int32.new(20).seq(1)
    assert_equal(a.swap_byte.to_binary, a.hton.to_binary)
    # Whichever way round the host is, one of the two swaps and the other is
    # already in the order it names.
    assert_equal([a.to_binary, a.swap_byte.to_binary].sort,
                 [a.to_network.to_binary, a.to_vacs.to_binary].sort)
    assert_equal(a.to_binary, a.to_host.to_binary)
  end

  test "at() rejects a scalar subscript" do
    a = Cumo::DFloat.new(3, 3, 3).seq
    assert_raise(IndexError) { a.at(0, 1, 2) }
    assert_raise(IndexError) { a.at([0, 1], 1, 2) }
    assert_raise(IndexError) { a.at(0.0, 1, 2) }
    assert_raise(IndexError) { Cumo::DFloat.new(4).seq.at(1) }
    assert_equal([2.0, 13.0, 24.0], a.at([0, 1, 2], [0, 1, 2], [-1, -2, -3]).to_a)
    assert_equal([0.0, 13.0], a.at(0..1, 0..1, 0..1).to_a)
    assert_equal([5.0], a.at([0], [1], [2]).to_a)
    assert_equal([5.0], a.at(Cumo::Int32[0], Cumo::Int32[1], Cumo::Int32[2]).to_a)
  end

  test "an element read waits for the kernel that filled the view's index" do
    rows, cols = 4096, 512
    a = Cumo::SFloat.new(rows, cols).seq(1)
    busy = Cumo::SFloat.new(2048, 2048).seq(1)
    wrong = []
    8.times do |rep|
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      30.times { busy.inplace * 2.0 }
      order = (0...rows).to_a.rotate(rep * 7 + 1)
      view = a[Cumo::Int32.cast(order), true]
      got = view[0, 0].to_a.first
      wrong << [rep, got] if got != order[0] * cols + 1.0
    end
    assert_equal([], wrong)
  end

  test "an element read waits for the kernel that filled a mask's index" do
    n = 1 << 20
    a = Cumo::SFloat.new(n).seq(1)
    busy = Cumo::SFloat.new(2048, 2048).seq(1)
    wrong = []
    8.times do
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      30.times { busy.inplace * 2.0 }
      view = a[a > 1.0]
      wrong << view[0].to_a.first if view[0].to_a.first != 2.0
    end
    assert_equal([], wrong)
  end

  test "trimming a dimension waits for the kernel that filled the view's index" do
    rows, cols = 4096, 512
    a = Cumo::SFloat.new(rows, cols).seq(1)
    busy = Cumo::SFloat.new(2048, 2048).seq(1)
    wrong = []
    8.times do |rep|
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      30.times { busy.inplace * 2.0 }
      order = (0...rows).to_a.rotate(rep * 11 + 3)
      got = a[Cumo::Int32.cast(order), true][0, true][0].to_a.first
      wrong << [rep, got] if got != order[0] * cols + 1.0
    end
    assert_equal([], wrong)
  end

  test "a subclass of RObject keeps its data on the host too" do
    klass = Class.new(Cumo::RObject)
    a = klass.new(6)
    a.allocate
    a.store([1, 2, 3, 4, 5, 6])
    assert_equal([1, 2, 3, 4, 5, 6], a.copy.to_a)
    assert_equal([5, 1, 3], a[[4, 0, 2]].copy.to_a)
    assert_equal(true, a.free)
  end

  # marshal_load takes its shape from the data it is handed, but the buffer
  # already in hand was sized for the shape being replaced, and nothing sized
  # it again. A larger shape wrote past the end of it. Runs in a child process
  # because a regression here corrupts the heap rather than failing a test.
  test "marshal_load into an allocated array sizes its buffer again" do
    script = <<~RUBY
      require "cumo/narray"

      a = Cumo::RObject.new(2)
      a.store([+"a", +"b"])
      a.marshal_load([1, [4096], 0, Array.new(4096) { |i| i }])
      grew = a.size == 4096 && a[0].to_a.first == 0 && a[4095].to_a.first == 4095

      b = Cumo::RObject.new(4096)
      b.store(Array.new(4096) { +"x" })
      b.marshal_load([1, [2], 0, [+"p", +"q"]])
      shrank = b.to_a == ["p", "q"]

      c = Cumo::DFloat.new(2).seq
      c.marshal_load(Cumo::DFloat.new(3, 4).seq(10).marshal_dump)
      typed = c.shape == [3, 4] && c[2, 3].to_a == [21.0]

      # RObject so that a view without this guard corrupts the heap rather
      # than quietly growing: a frozen String is swapped in whole for the
      # other types, which hides the write.
      e = Cumo::RObject.new(8)
      e.store(Array.new(8) { +"a" })
      viewed = begin
        e[2..5].marshal_load([1, [4096], 0, Array.new(4096) { +"z" }])
        "no error"
      rescue ArgumentError
        "ArgumentError"
      end

      # A buffer sized for sixteen bytes is not what the copy after a grown
      # shape reads a megabyte out of.
      f = Cumo::RObject.new(2)
      f.store([+"a", +"b"])
      f.marshal_load([1, [1 << 20], 0, Array.new(1 << 20) { |i| i }])
      borrowed = f.size == (1 << 20) && f[(1 << 20) - 1].to_a.first == (1 << 20) - 1

      # Converting a shape element runs to_int, which is Ruby free to reach
      # this array and free or replace the buffer before it is released here.
      reentered = %w[free store marshal_load].map do |what|
        g = Cumo::RObject.new(4)
        g.store([1, 2, 3, 4])
        o = Object.new
        o.define_singleton_method(:to_int) do
          case what
          when "free" then g.free
          when "store" then g.store([5, 6, 7, 8])
          else g.marshal_load([1, [2], 0, [+"x", +"y"]])
          end
          8
        end
        g.marshal_load([1, [o], 0, Array.new(8) { |i| i }])
        g.to_a == (0...8).to_a
      end

      print [grew, shrank, typed, viewed, borrowed, *reentered].join(",")
    RUBY
    lib = File.expand_path("../lib", __dir__)
    r, w = IO.pipe
    pid = Process.spawn(RbConfig.ruby, "-I#{lib}", "-e", script, out: w, err: File::NULL)
    w.close
    reader = Thread.new { r.read }
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 60
    until Process.waitpid(pid, Process::WNOHANG)
      if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        Process.kill("KILL", pid)
        Process.waitpid(pid)
        reader.kill
        flunk("marshal_load did not finish in 60 seconds")
      end
      sleep 0.05
    end
    assert { Process.last_status.success? }
    assert_equal("true,true,true,ArgumentError,true,true,true,true", reader.value)
  end

  # initialize is on every NArray and reachable through send, and it took a
  # new shape while leaving the buffer sized for the old one in place. Runs in
  # a child process because a regression here corrupts the heap.
  test "initialize with a new shape sizes the buffer again" do
    script = <<~RUBY
      require "cumo/narray"

      a = Cumo::DFloat.new(8).seq
      a.send(:initialize, [4096])
      grew = begin
        a.sum
        "no error"
      rescue RuntimeError
        "RuntimeError"
      end
      a.seq
      reusable = a.size == 4096 && a.sum.to_a.first == 4096 * 4095 / 2

      b = Cumo::RObject.new(4)
      b.store([1, 2, 3, 4])
      b.send(:initialize, [4096])
      robject = begin
        b[0] = 99
        "no error"
      rescue RuntimeError
        "RuntimeError"
      end
      GC.start

      c = Cumo::DFloat.new(64).seq
      viewed = [[4, 4], [1000], [2, 2, 2, 2, 2, 2]].map do |shape|
        begin
          c[0..7].send(:initialize, shape)
          "no error"
        rescue ArgumentError
          "ArgumentError"
        end
      end
      # the base has to come through all of that untouched
      base = c.to_a == (0...64).map(&:to_f)

      print [grew, reusable, robject, *viewed, base].join(",")
    RUBY
    lib = File.expand_path("../lib", __dir__)
    r, w = IO.pipe
    pid = Process.spawn(RbConfig.ruby, "-I#{lib}", "-e", script, out: w, err: File::NULL)
    w.close
    reader = Thread.new { r.read }
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 60
    until Process.waitpid(pid, Process::WNOHANG)
      if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        Process.kill("KILL", pid)
        Process.waitpid(pid)
        reader.kill
        flunk("reinitialize did not finish in 60 seconds")
      end
      sleep 0.05
    end
    assert { Process.last_status.success? }
    assert_equal("RuntimeError,true,RuntimeError,ArgumentError,ArgumentError,ArgumentError,true",
                 reader.value)
  end

  test "new still takes a shape either way" do
    assert_equal([2, 3], Cumo::DFloat.new(2, 3).shape)
    assert_equal([2, 3], Cumo::DFloat.new([2, 3]).shape)
    assert_equal([[0.0, 1.0], [2.0, 3.0]], Cumo::DFloat.new(2, 2).seq.to_a)
  end

  # A view is laid out against the shape its base had when it was made, and
  # reads the data through the base's pointer, so a base that takes a smaller
  # shape used to leave the view reading past what it got: garbage out of an
  # array, and writes landing wherever that reached.
  test "a view whose base took a smaller shape is refused" do
    [
      [:range, ->(a) { a[0..1023] }],
      [:index, ->(a) { a[Cumo::Int32.cast((0...1024).to_a)] }],
      [:step, ->(a) { a[(0...1024).step(1)] }],
      [:stride, ->(a) { a[(0..1023).step(2)] }],
      [:reversed, ->(a) { a[1023.step(0, -1)] }]
    ].each do |what, build|
      a = Cumo::DFloat.new(1024).seq
      v = build.call(a)
      a.marshal_load([1, [2], 0, "\x00" * 16])
      assert_raise(RuntimeError, what.to_s) { v.sum }
      assert_raise(RuntimeError, what.to_s) { v[100] = 7.0 }
    end

    # the base was never allocated when the view was taken, so there was
    # nothing about the buffer to go on
    b = Cumo::DFloat.new(1024)
    w = b[0..1023]
    b.__send__(:initialize, [2])
    b.seq
    assert_raise(RuntimeError) { w.sum }
    assert_equal([0.0, 1.0], b.to_a)
  end

  test "a view is refused on every dtype whose base shrank" do
    [
      Cumo::DFloat,
      Cumo::SFloat,
      Cumo::Int32,
      Cumo::UInt8,
      Cumo::DComplex,
      Cumo::RObject,
      Cumo::Bit
    ].each do |dtype|
      a = dtype.new(1024)
      a.store(1)
      v = a[0..1023]
      a.__send__(:initialize, [2])
      a.store(0)
      assert_raise(RuntimeError, dtype.to_s) { dtype == Cumo::Bit ? v.count_true : v.sum }
    end
  end

  # An empty subscript makes a real view that reaches nowhere, so it stays
  # usable whatever the base does.
  test "an empty view is left alone when its base shrinks" do
    [
      [:array, ->(a) { a[[]] }],
      [:int32, ->(a) { a[Cumo::Int32.cast([])] }],
      [:range, ->(a) { a[0...0] }],
      [:range_at_end, ->(a) { a[8...8] }]
    ].each do |what, build|
      a = Cumo::DFloat.new(8).seq
      v = build.call(a)
      assert_equal([0], v.shape, what.to_s)
      a.__send__(:initialize, [2])
      a.seq
      assert_equal([], v.to_a, what.to_s)
    end
  end

  # Once a base has been made smaller its views have to be measured from then
  # on, including after it grows again: growing back part of the way leaves
  # them still reaching past it.
  test "a base that grew after shrinking is still watched" do
    a = Cumo::DFloat.new(1024).seq
    v = a[0..1023]
    a.__send__(:initialize, [2])
    a.__send__(:initialize, [512])
    a.seq
    assert_raise(RuntimeError) { v.sum }

    b = Cumo::DFloat.new(1024).seq
    w = b[0..1023]
    b.__send__(:initialize, [2])
    b.__send__(:initialize, [4096])
    b.seq
    # back to holding what the view reaches, so it is let through again
    assert_equal(1024 * 1023 / 2.0, w.sum.to_a.first)
  end

  test "a view still works while its base is big enough" do
    a = Cumo::DFloat.new(8).seq
    assert_equal([2.0, 3.0, 4.0, 5.0], a[2..5].to_a)
    assert_equal([3.0, 1.0, 4.0], a[Cumo::Int32.cast([3, 1, 4])].to_a)
    assert_equal([7.0, 6.0, 5.0], a[7.step(5, -1)].to_a)
    v = a[0..7]
    a.__send__(:initialize, [16])
    a.seq
    # growing leaves every earlier view inside the base
    assert_equal((0...8).map(&:to_f), v.to_a)
    v[0] = 9.0
    assert_equal(9.0, a[0].to_a.first)
  end

  test "initialize leaves a frozen array alone" do
    a = Cumo::DFloat.new(4).seq
    a.freeze
    assert_raise(RuntimeError) { a.__send__(:initialize, [4]) }
    assert_raise(RuntimeError) { a.__send__(:initialize, [4096]) }
    assert_equal([0.0, 1.0, 2.0, 3.0], a.to_a)
  end

  test "marshal round trips an array that was never allocated" do
    a = Cumo::DFloat.new(2, 3).seq
    assert_equal(a.to_a, Marshal.load(Marshal.dump(a)).to_a)
    r = Cumo::RObject.cast([+"a", +"b"])
    assert_equal(%w[a b], Marshal.load(Marshal.dump(r)).to_a)
    frozen = Cumo::RObject.new(2)
    frozen.store([1, 2])
    frozen.freeze
    assert_raise(RuntimeError) { frozen.marshal_load([1, [4], 0, [1, 2, 3, 4]]) }
  end

  # The host buffer an Array subscript is staged in was freed after the loop
  # that fills it, and that loop raises on an index out of range, so every
  # rejected subscript kept its buffer. Runs in a child process because the
  # measurement is of the process itself.
  test "a rejected Array subscript does not keep its staging buffer" do
    omit "needs /proc/self/status" unless File.readable?("/proc/self/status")
    script = <<~RUBY
      require "cumo/narray"

      def rss = File.read("/proc/self/status")[/VmRSS:\\s+(\\d+)/, 1].to_i

      a = Cumo::DFloat.new(10).seq
      bad = [0] * 100_000
      bad[-1] = 999
      200.times { a[bad] rescue IndexError }
      GC.start
      before = rss
      2_000.times { a[bad] rescue IndexError }
      GC.start
      print(rss - before < 100_000)
    RUBY
    lib = File.expand_path("../lib", __dir__)
    r, w = IO.pipe
    pid = Process.spawn(RbConfig.ruby, "-I#{lib}", "-e", script, out: w, err: File::NULL)
    w.close
    reader = Thread.new { r.read }
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 120
    until Process.waitpid(pid, Process::WNOHANG)
      if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        Process.kill("KILL", pid)
        Process.waitpid(pid)
        reader.kill
        flunk("the rejected-subscript loop did not finish in 120 seconds")
      end
      sleep 0.05
    end
    assert { Process.last_status.success? }
    assert_equal("true", reader.value)
  end

  # divmod on RObject calls whatever the element's class defines, and the pair
  # it answered was taken apart without being looked at, so a short Array
  # handed back the words beyond it as Ruby objects.
  test "divmod on RObject checks what the element answered" do
    answers = lambda do |answer|
      Class.new do
        define_method(:divmod) { |_other| answer }
      end
    end
    to_ary = ->(answer) { Class.new { define_method(:to_ary) { answer } }.new }

    refused = {
      "scalar" => 12345,
      "short" => [1],
      "empty" => [],
      "string" => "ab",
      "nil" => nil,
      "to_ary of one" => to_ary.call([1]),
      "to_ary of no Array" => to_ary.call(12345)
    }
    refused.each do |what, answer|
      a = Cumo::RObject[answers.call(answer).new, answers.call(answer).new]
      assert_raise(TypeError, what) { a.divmod(1) }
    end

    taken = { "pair" => [7, 8], "longer" => [7, 8, 9], "to_ary" => to_ary.call([7, 8]) }
    taken.each do |what, answer|
      klass = answers.call(answer)
      q, r = Cumo::RObject[klass.new, klass.new].divmod(1)
      assert_equal([[7, 7], [8, 8]], [q.to_a, r.to_a], what)
    end

    # The length is of the converted Array, and an element that answered is not
    # the last word on the ones after it.
    pair = answers.call([7, 8]).new
    short = answers.call(to_ary.call([9])).new
    assert_raise(TypeError) { Cumo::RObject[pair, short].divmod(1) }

    assert_equal([[2, -3], [1, 2]], Cumo::RObject[7, -7].divmod(3).map(&:to_a))
    assert_equal([[3], [Rational(1, 2)]], Cumo::RObject[Rational(7, 2)].divmod(1).map(&:to_a))
  end

  test "an object with to_int can be used as a subscript and as a shape" do
    o = Object.new
    def o.to_int = 3
    a = Cumo::DFloat.new(10).seq
    assert_equal([3, 3], Cumo::DFloat.new([o, 3]).shape)
    assert_equal([2, 3], Cumo::DFloat.from_binary("\0" * 64, [2, o]).shape)
    assert_equal([1.0, 3.0, 2.0], a[[1, o, 2]].to_a)
    assert_equal([1.0, 3.0], a.at([1, o]).to_a)
    assert_equal([0.0, 5.0, 10.0, 15.0], Cumo::DFloat.new(4, 4).seq.diagonal(0, [0, 1]).to_a)
    d = Cumo::DFloat.allocate
    d.marshal_load(Cumo::DFloat.new(2, 2).seq.marshal_dump)
    assert_equal([[0.0, 1.0], [2.0, 3.0]], d.to_a)
    two = Object.new
    def two.to_int = 2
    def two.<=>(_other) = 0
    assert_equal([4], Cumo::DFloat.new(4, 4, 4).seq.sum(axis: [0, (two..two)]).shape)
    b = Cumo::DFloat.new(4)
    assert_equal(32, b.store_binary("\0" * 64, two))
  end

  # A subscript, a shape, an axis list, a marshal array and the string behind
  # from_binary are each measured once and walked afterwards, and the
  # conversion of every element is Ruby code that can empty that same object.
  # The reads that followed went past the end of the buffer, and its contents
  # were read back as VALUEs. Runs in a child process because a regression here
  # takes the process down rather than failing a test.
  test "an array or string emptied from inside a conversion is not read past its end" do
    script = <<~RUBY
      require "cumo/narray"

      def shrinking(n)
        ary = []
        o = Object.new
        o.define_singleton_method(:to_int) { ary.replace([]); GC.start; 0 }
        ary.concat([o] + Array.new(n, 1))
        ary
      end

      # A short array stays embedded in its own object, so it has to start
      # long enough to own a heap buffer that replace() can hand back.
      def shrinking_heap(len)
        ary = Array.new(4096, 1)
        o = Object.new
        o.define_singleton_method(:to_int) { ary.replace([]); GC.start; 0 }
        ary[0] = o
        ary.slice!(len..)
        ary
      end

      cases = {
        "aref" => -> { Cumo::DFloat.new(10).seq[shrinking(2048)] },
        "aref2" => -> { a = shrinking(2048); Cumo::DFloat.new(10, 10).seq[a, a] },
        "aset" => -> { Cumo::DFloat.new(10).seq[shrinking(2048)] = 0 },
        "at" => -> { Cumo::DFloat.new(64).seq.at(shrinking(2048)) },
        "at2" => -> { a = shrinking(2048); Cumo::DFloat.new(8, 8).seq.at(a, a) },
        "shape" => -> { Cumo::DFloat.new(shrinking(7)) },
        "from_binary" => -> { Cumo::DFloat.from_binary("\\0" * 8192, shrinking(7)) },
        "diagonal" => -> { Cumo::DFloat.new(4, 4).seq.diagonal(0, shrinking_heap(2)) },
        "axis" => lambda {
          axes = Array.new(4096, 0)
          o = Object.new
          o.define_singleton_method(:<=>) { |_| 0 }
          o.define_singleton_method(:to_int) { axes.replace([]); GC.start; 0 }
          axes[0] = (o..o)
          axes.slice!(3..)
          Cumo::DFloat.new(4, 4, 4).seq.sum(axis: axes)
        },
        "from_binary_string" => lambda {
          str = "A" * (1 << 20)
          o = Object.new
          o.define_singleton_method(:to_int) { str.replace(""); GC.start; 8 }
          Cumo::DFloat.from_binary(str, [o, 16384])
        },
        "store_binary_offset" => lambda {
          str = "A" * (1 << 20)
          o = Object.new
          o.define_singleton_method(:to_int) { str.replace(""); GC.start; 0 }
          Cumo::DFloat.new(16384).store_binary(str, o)
        },
        "nvrtc" => lambda {
          opts = Array.new(4096, "-x")
          o = Object.new
          o.define_singleton_method(:to_str) { opts.replace([]); GC.start; "-DA=1" }
          opts[0] = o
          opts.slice!(8..)
          prog = Cumo::CUDA::NVRTC.nvrtcCreateProgram("__global__ void k(){}", "k.cu", [], [])
          Cumo::CUDA::NVRTC.nvrtcCompileProgram(prog, opts)
        },
        "marshal_load" => lambda {
          a = Array.new(4096, 0)
          o = Object.new
          o.define_singleton_method(:to_int) { a.replace([]); GC.start; 4 }
          a[0] = 1
          a[1] = [o]
          a[2] = 0
          a[3] = "\\0" * 32
          a.slice!(4..)
          Cumo::DFloat.allocate.marshal_load(a)
        }
      }
      got = cases.map do |name, c|
        begin
          c.call
          "\#{name}=no error"
        rescue StandardError => e
          "\#{name}=\#{e.class}"
        end
      end
      print got.join(",")
    RUBY
    lib = File.expand_path("../lib", __dir__)
    r, w = IO.pipe
    pid = Process.spawn(RbConfig.ruby, "-I#{lib}", "-e", script, out: w, err: File::NULL)
    w.close
    reader = Thread.new { r.read }
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 120
    until Process.waitpid(pid, Process::WNOHANG)
      if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        Process.kill("KILL", pid)
        Process.waitpid(pid)
        reader.kill
        flunk("the shrinking-array cases did not finish in 120 seconds")
      end
      sleep 0.05
    end
    assert { Process.last_status.success? }
    want = [
      "aref=TypeError",
      "aref2=TypeError",
      "aset=TypeError",
      "at=TypeError",
      "at2=TypeError",
      "shape=TypeError",
      "from_binary=TypeError",
      "diagonal=TypeError",
      "axis=Cumo::NArray::DimensionError",
      "from_binary_string=ArgumentError",
      "store_binary_offset=ArgumentError",
      "nvrtc=TypeError",
      "marshal_load=TypeError"
    ]
    assert_equal(want.join(","), reader.value)
  end

  # A host loop takes a pointer into each array it walks before it reads the
  # first element, and the elements of an RObject array are Ruby objects whose
  # methods the loop calls. Freeing or reshaping the receiver from in there
  # left the loop walking memory the pool had taken back. The cases below also
  # hold the line between that and what stays allowed: another array, and the
  # same one once the loop is over. Runs in a child process because a
  # regression here takes the process down rather than failing a test.
  test "an array a loop is walking cannot be freed from inside the loop" do
    script = <<~RUBY
      require "cumo/narray"

      N = 300

      # What the element's method tries: pull the buffer out from under the loop
      # that is walking it, and keep what the attempt answered.
      def wreck(how, target)
        # free answers whether it freed anything rather than raising, so what
        # it answered is the outcome.
        if how == :free
          $got ||= (target.free ? "freed" : "not freed")
          return
        end
        case how
        when :marshal then target.marshal_load(Cumo::RObject[1].marshal_dump)
        when :init then target.send(:initialize, [1])
        when :initcopy then target.send(:initialize_copy, Cumo::RObject.cast(Array.new(4000, 7)))
        end
        $got ||= "allowed"
      rescue StandardError => e
        $got ||= e.class.to_s
      end

      def elements(meth, how, answer)
        klass = Class.new
        target = nil
        klass.send(:define_method, meth) { |*| wreck(how, target); answer }
        a = Cumo::RObject.cast(Array.new(N) { klass.new })
        target = a
        a
      end

      cases = {
        "divmod/free" => -> { elements(:divmod, :free, [1, 2]).divmod(1).map { |x| x.to_a.first }.join("") },
        "divmod/marshal" => -> { elements(:divmod, :marshal, [1, 2]).divmod(1).map { |x| x.to_a.first }.join("") },
        "divmod/init" => -> { elements(:divmod, :init, [1, 2]).divmod(1).map { |x| x.to_a.first }.join("") },
        "plus/free" => -> { (elements(:+, :free, 1) + 1).to_a.first },
        "abs/free" => -> { elements(:abs, :free, 2).abs.to_a.first },
        "sum/free" => -> { elements(:+, :free, 1).sum.to_a },
        "inspect/free" => -> { elements(:inspect, :free, "x").inspect.include?("x") },
        "eq/free" => -> { elements(:==, :free, true).eq(1).count_true_cpu },
        "each/free" => lambda {
          a = Cumo::RObject.cast(Array.new(N, 1))
          a.each { wreck(:free, a) }
          a.to_a.first
        },
        "map/free" => lambda {
          a = Cumo::RObject.cast(Array.new(N, 1))
          a.map { wreck(:free, a) }.to_a.size
        },
        "view/free" => lambda {
          a = Cumo::RObject.cast(Array.new(N, 1))
          a[2..5].map { wreck(:free, a) }.to_a.size
        },
        "nested/free" => lambda {
          a = Cumo::RObject.cast(Array.new(N, 1))
          a.each { a.sum; wreck(:free, a) }
          a.to_a.first
        },
        "output/free" => lambda {
          all = []
          orig = Cumo::RObject.method(:allocate)
          Cumo::RObject.define_singleton_method(:allocate) { (o = orig.call).tap { all << o } }
          begin
            a = elements(:+, :free, 1)
            all.clear
            klass = Class.new
            klass.send(:define_method, :+) { |*| wreck(:free, all.last); 1 }
            b = Cumo::RObject.cast(Array.new(N) { klass.new })
            all.clear
            r = b + 1
            [r.equal?(all.last), r.to_a.first]
          ensure
            Cumo::RObject.singleton_class.send(:remove_method, :allocate)
          end
        },
        "extract0/free" => lambda {
          a = nil
          klass = Class.new
          klass.send(:define_method, :+) { |*| a.extract_cpu; wreck(:free, a); 1 }
          a = Cumo::RObject.cast(klass.new)
          (a + 1).to_a
        },
        # Not only the host loops: taking the pointer of one argument runs
        # allocate, and the kernel is launched on what the others handed over.
        "pending/free" => lambda {
          a = Cumo::DFloat.new(2048).seq
          b = Cumo::DFloat.cast(5.0)
          b.define_singleton_method(:allocate) { wreck(:free, a); super() }
          (a + b).to_a[0]
        },
        # Two loops can walk the same array at once, so the hold is counted:
        # the one that ends first leaves the other's standing.
        "threads/free" => lambda {
          a = Cumo::RObject.cast(Array.new(N, 1))
          q1 = Queue.new
          q2 = Queue.new
          t = Thread.new do
            first = true
            a.each { next unless first; first = false; q1.push(:in); q2.pop }
            q1.push(:done)
          end
          q1.pop
          first = true
          a.each do
            next unless first
            first = false
            q2.push(:go)
            q1.pop
            wreck(:free, a)
          end
          t.join
          a.to_a.first
        },
        "initcopy/free" => lambda {
          a = nil
          klass = Class.new
          klass.send(:define_method, :+) { |*| wreck(:initcopy, a); 1 }
          a = Cumo::RObject.cast(Array.new(8) { klass.new })
          (a + 1).to_a.size
        },
        # store walks a row at a time, so the hold on each row has to come
        # back, or the row stays unfreeable for the rest of the process.
        "subnarray/after" => lambda {
          rows = [Cumo::RObject.cast([1, 2]), Cumo::RObject.cast([3, 4])]
          dst = Cumo::RObject.new(2, 2)
          dst.store(rows)
          wreck(:free, rows[0])
          [dst.to_a, rows[1].free]
        },
        # A view has no buffer of its own to size again, which initialize
        # says and this did not: the store went past what its strides cover.
        "viewcopy" => lambda {
          a = Cumo::RObject.cast(Array.new(8, 1))
          v = a[2..5]
          wreck(:initcopy, v)
          [v.to_a, a.to_a.size, v.dup.to_a.size]
        },
        # An operation left suspended inside a Fiber never runs its ensure, so
        # its hold stands and the array it was walking refuses to be rebuilt
        # for the rest of its life. The GC still collects it. Giving that hold
        # back instead costs an object for every loop, which is where this
        # library's own measurements already put the GC in the way.
        "fiber/abandoned" => lambda {
          a = Cumo::RObject.cast(Array.new(N, 1))
          e = Enumerator.new { |y| a.each { |x| y << x } }
          e.next
          e = nil
          GC.start
          wreck(:free, a)
          a.to_a.first
        },
        # Refused, and then Ruby runs: the shape's own to_int can put a loop
        # on this array, and the buffer let go below is the one it walks.
        "reinit/after_to_int" => lambda {
          a = Cumo::RObject.cast(Array.new(N) { |i| "s\#{i}" })
          e = nil
          o = Object.new
          o.define_singleton_method(:to_int) do
            e = Enumerator.new { |y| a.each { |x| y << x } }
            e.next
            3
          end
          $got = begin
            a.send(:initialize, [o])
            "allowed"
          rescue StandardError => ex
            ex.class.to_s
          end
          [a.shape, e.next]
        },
        # The shape's to_int can also freeze the array, and the buffer let
        # go below is what a frozen array can no longer take back.
        "reinit/frozen_in_to_int" => lambda {
          a = Cumo::RObject.cast(Array.new(8, 1))
          o = Object.new
          o.define_singleton_method(:to_int) { a.freeze; 3 }
          $got = begin
            a.send(:initialize, [o])
            "allowed"
          rescue StandardError => ex
            ex.class.to_s
          end
          [a.shape, a.to_a.first]
        },
        # A compacting GC moves the wrapper objects of the arrays a loop
        # walks, so what the loop keeps of them cannot be a VALUE.
        "compaction" => lambda {
          klass = Class.new
          klass.send(:define_method, :+) do |*|
            GC.verify_compaction_references(expand_heap: true, toward: :empty)
            1
          end
          a = Cumo::RObject.cast([klass.new, 2, 3, 4])
          (a + 1).to_a
        },
        # reshape! keeps the buffer but rewrites the shape a loop walks by, and
        # the loop keeps a pointer into that shape. Reached from allocate,
        # which a loop calls to give an argument its buffer.
        "reshape/grow" => lambda {
          b = Cumo::DFloat.new(2)
          b.define_singleton_method(:allocate) { super(); reshape!(1, 1, 2) }
          $got = begin
            b.fill(1.0)
            "allowed"
          rescue StandardError => ex
            ex.class.to_s
          end
          b.shape
        },
        "reshape/shrink" => lambda {
          a = Cumo::RObject.new(2, 3)
          a.define_singleton_method(:allocate) { super(); reshape!(6) }
          $got = begin
            a.eye
            "allowed"
          rescue StandardError => ex
            ex.class.to_s
          end
          a.shape
        },
        # reshape writes the shape over whatever dup answered, which is Ruby
        # and can answer the array a loop is walking.
        "reshape/dup" => lambda {
          a = nil
          klass = Class.new
          klass.send(:define_method, :+) do |*|
            $got ||= begin
              a.reshape(2, 2)
              "allowed"
            rescue StandardError => ex
              ex.class.to_s
            end
            1
          end
          a = Cumo::RObject.cast(Array.new(4) { klass.new })
          a.define_singleton_method(:dup) { a }
          [(a + 1).to_a.size, a.shape]
        },
        # Taking an argument's buffer runs allocate, and what allocate answers
        # is given the shape of a new array. It can answer the very array the
        # loop is walking, which has no buffer yet at that point.
        "new/allocate" => lambda {
          sub = Class.new(Cumo::DFloat)
          x = sub.new(2)
          first = true
          give_x = false
          x.define_singleton_method(:allocate) do
            if first
              first = false
              give_x = true
              sub.define_singleton_method(:allocate) { give_x ? (give_x = false; x) : super() }
              $got = begin
                sub.from_binary("a" * 16, [1, 1, 1, 1, 1, 1, 1, 1, 2])
                "allowed"
              rescue StandardError => ex
                ex.class.to_s
              end
            end
            super()
          end
          x.fill(1.0)
          [x.shape, x.to_a.first]
        },
        # The hold on a row of a store comes back when that row is done, not
        # when the whole store is: the next row can free it.
        "subnarray/next_row" => lambda {
          r0 = Cumo::DFloat[1, 2]
          o = Object.new
          o.define_singleton_method(:to_f) { wreck(:free, r0); 3.0 }
          d = Cumo::DFloat.new(2, 2)
          d.store([r0, [o, 4.0]])
          d.to_a
        },
        "other/free" => lambda {
          a = Cumo::RObject.cast(Array.new(N, 1))
          b = Cumo::RObject.cast(Array.new(N, 2))
          a.map { wreck(:free, b) }
          a.to_a.first
        },
        "after/free" => lambda {
          a = Cumo::RObject.cast(Array.new(N, 1))
          a.sum
          wreck(:free, a)
          a.free
        }
      }
      got = cases.map do |name, c|
        $got = nil
        begin
          r = c.call
          "\#{name}=\#{$got}/\#{r}"
        rescue StandardError => e
          "\#{name}=\#{$got}/raised \#{e.class}"
        end
      end
      print got.join(",")
    RUBY
    lib = File.expand_path("../lib", __dir__)
    r, w = IO.pipe
    pid = Process.spawn(RbConfig.ruby, "-I#{lib}", "-e", script, out: w, err: File::NULL)
    w.close
    reader = Thread.new { r.read }
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 120
    until Process.waitpid(pid, Process::WNOHANG)
      if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        Process.kill("KILL", pid)
        Process.waitpid(pid)
        reader.kill
        flunk("the loop-and-free cases did not finish in 120 seconds")
      end
      sleep 0.05
    end
    assert { Process.last_status.success? }
    want = [
      "divmod/free=not freed/12",
      "divmod/marshal=RuntimeError/12",
      "divmod/init=RuntimeError/12",
      "plus/free=not freed/1",
      "abs/free=not freed/2",
      "sum/free=not freed/[1]",
      "inspect/free=not freed/true",
      "eq/free=not freed/300",
      "each/free=not freed/1",
      "map/free=not freed/300",
      "view/free=not freed/4",
      "nested/free=not freed/1",
      "output/free=not freed/[true, 1]",
      "extract0/free=not freed/[1]",
      "pending/free=not freed/5.0",
      "threads/free=not freed/1",
      "initcopy/free=RuntimeError/8",
      "subnarray/after=freed/[[[1, 2], [3, 4]], true]",
      "viewcopy=ArgumentError/[[1, 1, 1, 1], 8, 4]",
      "fiber/abandoned=not freed/1",
      'reinit/after_to_int=RuntimeError/[[300], "s1"]',
      "reinit/frozen_in_to_int=RuntimeError/[[8], 1]",
      "compaction=/[1, 3, 4, 5]",
      "reshape/grow=RuntimeError/[2]",
      "reshape/shrink=RuntimeError/[2, 3]",
      "reshape/dup=RuntimeError/[4, [4]]",
      "new/allocate=RuntimeError/[[2], 1.0]",
      "subnarray/next_row=freed/[[1.0, 2.0], [3.0, 4.0]]",
      "other/free=freed/1",
      "after/free=freed/false"
    ]
    assert_equal(want.join(","), reader.value)
  end

  # initialize_copy took the shape of what it copies and kept the buffer it
  # had, so the store wrote past it: over the array allocated next to it on
  # the device, and over the heap for RObject. A frozen receiver got the new
  # shape before the store refused to write, and copying an array onto itself
  # read the shape the setup had just let go of. Runs in a child process
  # because a regression here takes the process down rather than failing a
  # test.
  test "initialize_copy takes a buffer for the shape it copies" do
    script = <<~RUBY
      require "cumo/narray"

      cases = {
        # The receiver held 8 elements and the source has 4000.
        "grow" => lambda {
          a = Cumo::RObject.cast(Array.new(8, 1))
          a.send(:initialize_copy, Cumo::RObject.cast(Array.new(4000, 7)))
          GC.start
          [a.shape, a.to_a.uniq]
        },
        # The array allocated next to the receiver on the device is what the
        # write went over.
        "neighbour" => lambda {
          small = Cumo::DFloat.new(2).seq
          victim = Cumo::DFloat.new(256).fill(7)
          victim.sum
          small.send(:initialize_copy, Cumo::DFloat.new(65536).seq)
          [small.shape, victim.eq(7).count_true_cpu]
        },
        # The store is the write a frozen array refuses, and the shape was
        # taken before it.
        "frozen" => lambda {
          a = Cumo::DFloat.new(8).seq
          a.sum
          a.freeze
          got = begin
            a.send(:initialize_copy, Cumo::DFloat.new(65536).seq)
            "allowed"
          rescue StandardError => e
            e.class.to_s
          end
          [got, a.shape, Float(a.sum)]
        },
        "self" => lambda {
          b = Cumo::DFloat.new(2, 3).seq
          r = b.send(:initialize_copy, b)
          GC.start
          [r.equal?(b), b.shape, b.to_a]
        },
        # The source reads the buffer the receiver is about to let go of.
        "own view" => lambda {
          c = Cumo::DFloat.new(6).seq
          c.send(:initialize_copy, c[0..1])
          d = Cumo::DFloat.new(2).seq
          d.send(:initialize_copy, d[[0, 0, 1, 1, 0]])
          [c.to_a, d.to_a]
        },
        # The byte order comes from what the caller handed over, not from the
        # copy taken of it when it shares the buffer.
        "flags of own view" => lambda {
          b = Cumo::Int32[1, 2, 3, 4].swap_byte
          b.send(:initialize_copy, b[0..3])
          [b.byte_swapped?, b.to_host.to_a]
        },
        "other view" => lambda {
          e = Cumo::DFloat.new(3).seq
          e.send(:initialize_copy, Cumo::DFloat.new(8).seq[2..5])
          e.to_a
        },
        "into a view" => lambda {
          g = Cumo::DFloat.new(4).seq
          begin
            g[0..1].send(:initialize_copy, g)
            "allowed"
          rescue StandardError => e
            e.class.to_s
          end
        },
        "number source" => lambda {
          g = Cumo::DFloat.new(4).seq
          begin
            g.send(:initialize_copy, 5)
            "allowed"
          rescue StandardError => e
            e.class.to_s
          end
        },
        # The source is read into an array of its own while the buffer it may
        # be reading is still there: here its elements read views of the
        # receiver, which the free would have taken away.
        "robject source" => lambda {
          box = Struct.new(:v) { def to_f = v.to_f }
          a = Cumo::DFloat[10.0, 20.0, 30.0, 40.0]
          a.send(:initialize_copy,
                 Cumo::RObject.cast([box.new(a[3..3]), box.new(a[2..2]),
                                     box.new(a[1..1]), box.new(a[0..0])]))
          a.to_a
        },
        # cast is a Ruby method, so what it answers is looked at.
        "cast answers self" => lambda {
          k = Class.new(Cumo::DFloat)
          a = k.new(2, 3, 4).seq
          k.define_singleton_method(:cast) { |_| a }
          got = begin
            a.send(:initialize_copy, Cumo::Int32[1, 2])
            "allowed"
          rescue StandardError => e
            e.class.to_s
          end
          [got, a.shape, Float(a.sum)]
        },
        # A source that cannot be read leaves the receiver as it was.
        "source cannot be read" => lambda {
          a = Cumo::DFloat[1.0, 2.0]
          got = begin
            a.send(:initialize_copy, Cumo::DFloat.new(4))
            "allowed"
          rescue StandardError => e
            e.class.to_s
          end
          [got, a.shape, a.to_a]
        },
        # The number a 0-dimensional cast was told to hold belonged to the
        # shape it had.
        "pending scalar" => lambda {
          s = Cumo::DFloat.cast(5)
          s.send(:initialize_copy, Cumo::DFloat[])
          s.inspect.split("#").last
        },
        # Copying an array onto itself does not skip what the refusals answer.
        "self when refused" => lambda {
          a = Cumo::DFloat[1.0, 2.0].freeze
          v = Cumo::DFloat[1.0, 2.0][0..0]
          [(begin
              a.send(:initialize_copy, a)
              "allowed"
            rescue StandardError => e
              e.class.to_s
            end),
           (begin
              v.send(:initialize_copy, v)
              "allowed"
            rescue StandardError => e
              e.class.to_s
            end)]
        },
        # A number this array was lazily given is what the source reads, and
        # it is let go of with the shape, so the source is read first.
        "pending scalar source" => lambda {
          s = Cumo::DFloat.cast(5.0)
          s.send(:initialize_copy, s.view)
          t = Cumo::DFloat.cast(5.0)
          t.send(:initialize_copy, t[:new])
          [s.to_a, t.to_a]
        },
        # The cast of a subclass answers the class the dtype is named by, and
        # the copy of a Bit subclass does the same.
        "subclass" => lambda {
          subf = Class.new(Cumo::DFloat)
          a = subf.new(4).seq
          a.sum
          subb = Class.new(Cumo::Bit)
          b = subb.new(4).fill(1)
          [a.send(:initialize_copy, Cumo::Int32[1, 2, 3, 4]).to_a,
           b.send(:initialize_copy, subb.new(4).fill(0)).to_a]
        },
        # Nothing of the receiver is touched when the source cannot be read,
        # whether or not the receiver holds a buffer of its own.
        "unreadable source" => lambda {
          u = Cumo::DFloat.new(2)
          got = begin
            u.send(:initialize_copy, Cumo::DFloat.new(4))
            "allowed"
          rescue StandardError => e
            e.class.to_s
          end
          k = Class.new(Cumo::Bit)
          ba = k.new(4).fill(0)
          k.define_singleton_method(:cast) { |_| Cumo::Bit.new(64) }
          got2 = begin
            ba.send(:initialize_copy, Cumo::Int32[1, 1])
            "allowed"
          rescue StandardError => e
            e.class.to_s
          end
          [got, u.shape, got2, ba.shape, ba.to_a.uniq]
        },
        # A source of another class is read first as well: converting it is
        # what fails halfway, and the receiver is untouched when it does.
        "other class fails" => lambda {
          u = Cumo::DFloat.new(2)
          got = begin
            u.send(:initialize_copy, Cumo::RObject.cast([10.0, 20.0, "bad", 40.0]))
            "allowed"
          rescue StandardError => e
            e.class.to_s
          end
          [got, u.shape, u.inspect.include?("(empty)")]
        },
        # Empty and of a class the receiver cannot take: the same answer
        # whether or not the receiver holds a buffer.
        "empty other class" => lambda {
          a = Cumo::DFloat.new(2)
          b = Cumo::DFloat[1.0, 2.0]
          b.sum
          [a.send(:initialize_copy, Cumo::DComplex.new(0)).shape,
           b.send(:initialize_copy, Cumo::DComplex.new(0)).shape]
        },
        # initialize lets the number go with the shape as well, and the
        # branch that would have put it in element zero reaches a buffer
        # nobody took when the new shape is empty.
        "initialize drops it too" => lambda {
          x = Cumo::DFloat.cast(1.0)
          x.send(:initialize, 0)
          x.allocate
          y = Cumo::DFloat.cast(1.0)
          y.send(:initialize, 4)
          [x.shape, x.inspect.include?("(empty)"), y.inspect.include?("(empty)")]
        },
        # The cast of a subclass answers the source itself when the dtype
        # already matches, so what is read is a copy taken here instead.
        "subclass of the dtype" => lambda {
          subf = Class.new(Cumo::DFloat)
          a = subf.new(3).seq
          a.sum
          a.send(:initialize_copy, Cumo::DFloat[7.0, 8.0])
          [a.instance_of?(subf), a.shape, a.to_a]
        },
        # allocate is Ruby and can answer an array that was lazily given a
        # number, which is the third way a shape gets replaced.
        "new drops it too" => lambda {
          lazy = Cumo::DFloat.cast(1.0)
          k = Class.new(Cumo::DFloat)
          k.define_singleton_method(:allocate) { lazy }
          r = k.new(0).copy
          r.allocate
          [r.equal?(lazy), r.shape, r.inspect.include?("(empty)")]
        },
        # What calls initialize_copy for a living.
        "dup and clone" => lambda {
          a = Cumo::DFloat.new(2, 3).seq
          v = a[true, 0..1]
          b = Cumo::Bit[1, 0, 1, 1]
          r = Cumo::RObject.cast(["a", :b, 3])
          [a.dup.to_a == a.to_a, a.clone.to_a == a.to_a, v.dup.to_a == v.to_a,
           b.dup.to_a == b.to_a, r.dup.to_a == r.to_a,
           Marshal.load(Marshal.dump(a)).to_a == a.to_a]
        }
      }
      print cases.map { |name, c| "\#{name}=\#{c.call}" }.join(",")
    RUBY
    lib = File.expand_path("../lib", __dir__)
    r, w = IO.pipe
    pid = Process.spawn(RbConfig.ruby, "-I#{lib}", "-e", script, out: w, err: File::NULL)
    w.close
    reader = Thread.new { r.read }
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 120
    until Process.waitpid(pid, Process::WNOHANG)
      if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        Process.kill("KILL", pid)
        Process.waitpid(pid)
        reader.kill
        flunk("the initialize_copy cases did not finish in 120 seconds")
      end
      sleep 0.05
    end
    assert { Process.last_status.success? }
    want = [
      "grow=[[4000], [7]]",
      "neighbour=[[65536], 256]",
      "frozen=[\"RuntimeError\", [8], 28.0]",
      "self=[true, [2, 3], [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]]",
      "own view=[[0.0, 1.0], [0.0, 0.0, 1.0, 1.0, 0.0]]",
      "flags of own view=[true, [1, 2, 3, 4]]",
      "other view=[2.0, 3.0, 4.0, 5.0]",
      "into a view=ArgumentError",
      "number source=TypeError",
      "robject source=[40.0, 30.0, 20.0, 10.0]",
      "cast answers self=[\"RuntimeError\", [2, 3, 4], 276.0]",
      "source cannot be read=[\"RuntimeError\", [2], [1.0, 2.0]]",
      "pending scalar=shape=[0](empty)",
      "self when refused=[\"RuntimeError\", \"ArgumentError\"]",
      "pending scalar source=[[5.0], [5.0]]",
      "subclass=[[1.0, 2.0, 3.0, 4.0], [0, 0, 0, 0]]",
      "unreadable source=[\"RuntimeError\", [2], \"RuntimeError\", [4], [0]]",
      "other class fails=[\"TypeError\", [2], true]",
      "empty other class=[[0], [0]]",
      "initialize drops it too=[[0], true, true]",
      "subclass of the dtype=[true, [2], [7.0, 8.0]]",
      "new drops it too=[true, [0], true]",
      "dup and clone=[true, true, true, true, true, true]"
    ]
    assert_equal(want.join(","), reader.value)
  end

  # The sizes below are the ones where the operand and the output actually
  # race. Smaller ones answer right even with the copy taken out. A race does
  # not always land the wrong way, so each runs a few rounds.
  test "an inplace op reads a transposed operand from before its own writes" do
    want = (Cumo::SFloat.new(512, 512).seq + Cumo::SFloat.new(512, 512).seq.transpose).to_a
    3.times do |round|
      b = Cumo::SFloat.new(512, 512).seq
      b.inplace + b.transpose
      assert_equal(want, b.to_a, "round #{round}")
    end
  end

  test "an inplace op reads a broadcast row it is about to overwrite" do
    a = Cumo::Int32.new(256, 256).seq
    want = (a + a[0, true]).to_a
    3.times do |round|
      b = Cumo::Int32.new(256, 256).seq
      b.inplace + b[0, true]
      assert_equal(want, b.to_a, "round #{round}")
    end
  end

  test "an inplace op reads a reversed operand from before its own writes" do
    n = 1 << 20
    a = Cumo::Int32.new(n).seq
    want = (a + a.reverse).to_a
    3.times do |round|
      b = Cumo::Int32.new(n).seq
      b.inplace + b.reverse
      assert_equal(want, b.to_a, "round #{round}")
    end
  end

  # ndloop_find_inplace weighs shape and class too, so the first argument
  # carrying the flag is not always the one written.
  test "an inplace flag the output selection turns down does not lose the write" do
    a = Cumo::SFloat.new(4, 4).seq
    want = (a + a[0, true]).to_a
    a[0, true].inplace + a.inplace
    assert_equal(want, a.to_a)
  end

  test "an op with two overlapping inplace operands reads both from before its own writes" do
    n = 1 << 20
    [Cumo::Int32, Cumo::DFloat].each do |dtype|
      a = dtype.new(n).seq
      want = (a + a.reverse).to_a
      3.times do |round|
        b = dtype.new(n).seq
        b.inplace + b.reverse.inplace
        assert_equal(want, b.to_a, "#{dtype} round #{round}")
      end
    end

    a = (Cumo::Int32.new(n).seq % 3).eq(0)
    want = (a ^ a.reverse).to_a
    3.times do |round|
      b = a.copy
      b.inplace ^ b.reverse.inplace
      assert_equal(want, b.to_a, "Bit round #{round}")
    end

    a = Cumo::RObject[7, 3]
    assert_equal([10, 10], (a.inplace + a.reverse.inplace).to_a)
    a = Cumo::RObject[7, 3]
    assert_equal([[2, 0], [1, 3]], a.inplace.divmod(a.reverse.inplace).map(&:to_a))
    a = Cumo::RObject[1, 2, 3]
    assert_equal([3, 5, 4], (a.inplace + a[[1, 2, 0]].inplace).to_a)
  end

  test "mask selects from the array itself when both carry the inplace flag" do
    [[true, false], [false, true], [true, true]].each do |flags|
      bits = Cumo::Bit[1, 0, 1, 1]
      mask, value = [bits, bits.reverse].zip(flags).map { |x, flag| flag ? x.inplace : x }
      assert_equal([1, 0, 1], mask.mask(value).to_a, flags.inspect)
    end
  end

  test "an operand overlapping the one written is copied whichever carries the first flag" do
    a = Cumo::RObject[1, 5, 2]
    assert_equal([1, 2], a[0..1].clip(Cumo::RObject[0].inplace, a[1..2].inplace).to_a)
    assert_equal([1, 1, 2], a.to_a)

    a = Cumo::Int32.new(1024, 1024).seq
    want = (a + a[0, true]).to_a
    3.times do |round|
      b = Cumo::Int32.new(1024, 1024).seq
      b[0, true].inplace + b.inplace
      assert_equal(want, b.to_a, "round #{round}")
    end
  end

  test "an inplace op does not copy an operand that has no element of the output" do
    n = 1 << 16
    a = Cumo::Int32.new(n).seq
    Cumo::CUDA::Runtime.cudaDeviceSynchronize
    GC.start
    before = Cumo::CUDA::MemoryPool.used_bytes
    a[0...n / 2].inplace + a[n / 2..-1]
    assert_equal(before, Cumo::CUDA::MemoryPool.used_bytes)
    a[0...n / 2].inplace + a[n / 2..-1].inplace
    assert_equal(before, Cumo::CUDA::MemoryPool.used_bytes)
    assert_equal([n, n + 3], a[0..1].to_a)
  end

  test "a comparison does not copy an operand it could never write over" do
    a = Cumo::SFloat.new(512, 512).seq
    want = (a > a.transpose).to_a
    Cumo::CUDA::Runtime.cudaDeviceSynchronize
    GC.start
    before = Cumo::CUDA::MemoryPool.used_bytes
    bits = a.inplace > a.transpose
    assert_equal(512 * 512 / 8, Cumo::CUDA::MemoryPool.used_bytes - before)
    assert_equal(want, bits.to_a)
  end

  test "an inplace op does not copy an operand that sits where the output does" do
    a = Cumo::SFloat.new(64, 64).seq
    Cumo::CUDA::Runtime.cudaDeviceSynchronize
    GC.start
    before = Cumo::CUDA::MemoryPool.used_bytes
    a.inplace + a
    assert_equal(before, Cumo::CUDA::MemoryPool.used_bytes)
    assert_equal([0.0, 2.0, 4.0, 6.0], a[0, 0..3].to_a)
  end

  sub_test_case "storing a Ruby Array of NArrays" do
    test "each sub-narray keeps its own offset" do
      store_types.each do |dtype|
        src = dtype.new(2, 8).seq
        rows = [src[1, true], src[0, true]]
        want = rows.map(&:to_a)
        assert_equal(want, dtype.zeros(2, 8).store(rows).to_a)
        assert_equal(want, dtype.cast(rows).to_a)
        assert_equal(want, dtype[*rows].to_a)
      end

      deep = Cumo::Int32.new(2, 3, 8).seq
      planes = [deep[1, true, true], deep[0, true, true]]
      assert_equal(planes.map(&:to_a), Cumo::Int32.zeros(2, 3, 8).store(planes).to_a)

      bits = Cumo::Int32.new(2, 8).seq.gt(3)
      brows = [bits[1, true], bits[0, true]]
      assert_equal(brows.map(&:to_a), Cumo::Bit.cast(brows).to_a)
    end

    test "an index-backed sub-narray does not lend its index to the next row" do
      store_types.each do |dtype|
        src = dtype.new(2, 8).seq
        rows = [src[0, [7, 6, 5, 4, 3, 2, 1, 0]], src[1, true]]
        assert_equal(rows.map(&:to_a), dtype.zeros(2, 8).store(rows).to_a)
      end

      bits = Cumo::Int32.new(2, 8).seq.gt(3)
      brows = [bits[0, [7, 6, 5, 4, 3, 2, 1, 0]], bits[1, true]]
      assert_equal(brows.map(&:to_a), Cumo::Bit.new(2, 8).store(brows).to_a)
    end

    test "a row shorter in an outer axis does not inherit the index of the row before" do
      src = Cumo::Int32.new(3, 8).seq
      rows = [src[[2, 0, 1], true], Cumo::Int32.new(1, 8).seq(100)]
      d = Cumo::Int32.zeros(2, 3, 8)
      d.store(rows)
      assert_equal(rows[0].to_a, d[0, true, true].to_a)
      assert_equal([(100..107).to_a, [0] * 8, [0] * 8], d[1, true, true].to_a)
    end

    test "a row shorter than the plane is zero filled along every axis" do
      zeros = lambda { |shape| shape.size == 1 ? Array.new(shape[0], 0) : Array.new(shape[0]) { zeros.call(shape[1..]) } }
      pad = lambda do |a, shape|
        head = shape.size == 1 ? a : a.map { |x| pad.call(x, shape[1..]) }
        head + Array.new(shape[0] - a.size) { shape.size == 1 ? 0 : zeros.call(shape[1..]) }
      end
      selections = [[0...2, true, true], [true, 0...2, true], [true, true, 0...5], [[0, 1], true, true]]

      store_types.each do |dtype|
        src = dtype.new(3, 4, 8).seq
        selections.each do |sel|
          row = src[*sel]
          d = dtype.new(2, 3, 4, 8).fill(9)
          d.store([src, row])
          assert_equal(src.to_a, d[0, true, true, true].to_a)
          assert_equal(pad.call(row.to_a, [3, 4, 8]), d[1, true, true, true].to_a)
        end
      end

      bsrc = Cumo::Int32.new(3, 4, 8).seq.gt(20)
      selections.each do |sel|
        brow = bsrc[*sel]
        b = Cumo::Bit.new(2, 3, 4, 8).fill(1)
        b.store([bsrc, brow])
        assert_equal(bsrc.to_a, b[0, true, true, true].to_a)
        assert_equal(pad.call(brow.to_a, [3, 4, 8]), b[1, true, true, true].to_a)
      end

      deep = Cumo::Int32.new(3, 4, 2, 8).seq
      [[true, 0...2, true, true], [true, [0, 1], true, true]].each do |sel|
        row = deep[*sel]
        d = Cumo::Int32.new(2, 3, 4, 2, 8).fill(9)
        d.store([deep, row])
        assert_equal(deep.to_a, d[0, true, true, true, true].to_a)
        assert_equal(pad.call(row.to_a, [3, 4, 2, 8]), d[1, true, true, true, true].to_a)
      end
    end

    test "a sub-narray with no elements leaves the row zero" do
      zero3 = Array.new(3) { [0] * 4 }

      store_types.each do |dtype|
        src = dtype.new(3, 4).seq
        want = src.to_a

        [dtype.new(0), dtype.new(4).seq[[]]].each do |empty|
          d = dtype.new(2, 4).fill(9)
          d.store([dtype.new(4).seq, empty])
          assert_equal([[0, 1, 2, 3], [0, 0, 0, 0]], d.to_a)
        end

        [[0, 4], [3, 0], [0, 0]].each do |shape|
          plane = dtype.new(2, 3, 4).fill(9)
          plane.store([src, dtype.new(*shape)])
          assert_equal([want, zero3], plane.to_a)
        end
      end

      b = Cumo::Bit.new(2, 4).fill(1)
      b.store([Cumo::Int32.new(4).seq.gt(1), Cumo::Bit.new(0)])
      assert_equal([[0, 0, 1, 1], [0, 0, 0, 0]], b.to_a)

      bsrc = Cumo::Int32.new(3, 4).seq.gt(5)
      [[0, 4], [3, 0], [0, 0]].each do |shape|
        bp = Cumo::Bit.new(2, 3, 4).fill(1)
        bp.store([bsrc, Cumo::Bit.new(*shape)])
        assert_equal([bsrc.to_a, zero3], bp.to_a)
      end
    end

    test "a Ruby true or false in the array is still stored as a value" do
      r = Cumo::RObject.new(2, 4).fill(9)
      r.store([Cumo::RObject.new(4).seq, [true, false]])
      assert_equal([[0, 1, 2, 3], [true, false, 0, 0]], r.to_a)

      r2 = Cumo::RObject.new(2, 4).fill(9)
      r2.store([Cumo::RObject.new(4).seq, true])
      assert_equal([[0, 1, 2, 3], [true, 0, 0, 0]], r2.to_a)

      r3 = Cumo::RObject.new(2, 4).fill(9)
      r3.store([Cumo::RObject.cast([true, false, 1, 2]), Cumo::RObject.new(0)])
      assert_equal([[true, false, 1, 2], [0, 0, 0, 0]], r3.to_a)

      b = Cumo::Bit.new(2, 4).fill(0)
      b.store([Cumo::Bit.new(4).fill(1), true])
      assert_equal([[1, 1, 1, 1], [1, 0, 0, 0]], b.to_a)

      b2 = Cumo::Bit.new(2, 4).fill(1)
      b2.store([Cumo::Bit.new(4).fill(1), false])
      assert_equal([[1, 1, 1, 1], [0, 0, 0, 0]], b2.to_a)
    end

    test "a sub-narray shorter than the row leaves the rest of it zero" do
      want = [[1, 2, 3, 0, 0, 0, 0, 0], [4, 5, 6, 0, 0, 0, 0, 0]]
      rows = [Cumo::Int32[1, 2, 3], Cumo::Int32[4, 5, 6]]
      assert_equal(want, Cumo::Int32.new(2, 8).fill(9).store(rows).to_a)

      src = Cumo::Int32.new(2, 300).seq
      long = [src[0, (0...64).to_a.reverse], src[1, true]]
      d = Cumo::Int32.new(2, 300).fill(9)
      d.store(long)
      assert_equal(long[0].to_a + ([0] * 236), d[0, true].to_a)
      assert_equal(long[1].to_a, d[1, true].to_a)

      bsrc = Cumo::Int32.new(3, 300).seq.gt(100)
      brows = [bsrc[0, 0...64], bsrc[1, [3, 1, 2, 0]], bsrc[2, true]]
      b = Cumo::Bit.new(3, 300).fill(1)
      b.store(brows)
      assert_equal(brows[0].to_a + ([0] * 236), b[0, true].to_a)
      assert_equal(brows[1].to_a + ([0] * 296), b[1, true].to_a)
      assert_equal(brows[2].to_a, b[2, true].to_a)
    end
  end

  # Host reads go through a pinned staging copy of the range the loop walks,
  # so every layout has to land on the same elements it did through the
  # managed pointer.
  sub_test_case "host reads are staged" do
    def layouts(dtype)
      base = dtype.new(6, 8).seq
      {
        "whole" => base,
        "row slice" => base[1..4, 2..6],
        "column step" => base[true, (1..7).step(3)],
        "transposed" => base.transpose,
        "reversed rows" => base[(5..0).step(-1), true],
        "reversed both" => base[(5..0).step(-1), (7..0).step(-1)],
        "index rows" => base[[5, 0, 3, 3], true],
        "index both" => base[[4, 1], [7, 0, 2]],
        "index then slice" => base[[5, 0, 3], 1..4],
        "3-d" => dtype.new(2, 3, 4).seq,
        "3-d index middle" => dtype.new(2, 3, 4).seq[true, [2, 0], 1..3],
        "column" => base[true, 3],
        "0-dim" => base[2, 5],
        "one element" => base[2..2, 5..5],
        "flattened reversed" => base.reverse(0).flatten,
        "flattened transposed" => base.transpose.flatten,
        "flattened reversed both" => base[(5..0).step(-1), (7..0).step(-1)].flatten,
      }
    end

    def expected(view)
      # A device copy is made by a kernel and read back as one block.
      view.dup.to_binary.unpack("#{view.class == Cumo::DFloat ? 'd' : 'l'}*")
    end

    [Cumo::DFloat, Cumo::Int32].each do |dtype|
      test "#{dtype} to_a, each, each_with_index, map_with_index and inspect agree over every layout" do
        layouts(dtype).each do |label, view|
          want = expected(view)
          assert_equal(want, view.to_a.flatten, "#{label} to_a")
          got = []
          view.each { |x| got << x }
          assert_equal(want, got, "#{label} each")
          got = []
          view.each_with_index { |x, *i| got << [x, i] }
          assert_equal(want, got.map(&:first), "#{label} each_with_index values")
          assert_equal(want, got.map { |x, i| view[*i].to_a.flatten.first }, "#{label} each_with_index positions") if view.ndim > 0
          mapped = view.map_with_index { |x, *i| x * 2 }
          assert_equal(want.map { |x| x * 2 }, mapped.to_a.flatten, "#{label} map_with_index")
          assert_equal(want.map { |x| x.is_a?(Float) ? x.to_i : x }.map(&:to_s), view.inspect.split("\n", 2)[1].scan(/-?\d+/), "#{label} inspect") if view.size <= 24 && view.ndim > 0
          if view.ndim == 0
            assert_equal(want[0], view.extract_cpu, "#{label} extract_cpu")
          else
            assert_equal(want[0], view.aref_cpu(*Array.new(view.ndim, 0)), "#{label} aref_cpu")
          end
          assert_equal(want, view.to_binary.unpack("#{dtype == Cumo::DFloat ? 'd' : 'l'}*"), "#{label} to_binary")
        end
      end
    end

    test "Bit views read the words they land in" do
      base = (Cumo::Int32.new(6, 70).seq % 3).eq(0)
      want = base.to_a
      assert_equal(want.map { |row| row[3..68] }, base[true, 3..68].to_a)
      assert_equal(want.map { |row| row.each_slice(7).map(&:first) }, base[true, (0..69).step(7)].to_a)
      assert_equal(want.transpose, base.transpose.to_a)
      assert_equal([want[5], want[0], want[2]], base[[5, 0, 2], true].to_a)
      assert_equal(want.map { |row| row[66..69].reverse }, base[true, (69..66).step(-1)].to_a)
      got = []
      base[[5, 0, 2], 60..69].each { |x| got << x }
      assert_equal([want[5], want[0], want[2]].flat_map { |row| row[60..69] }, got)
      assert_equal(want[4][67], base[4, 67].to_a.flatten.first)
      assert_equal(want[4][67], base.aref_cpu(4, 67))
      assert_equal(want[5][69], base[5, 69].extract_cpu)
      assert_equal(want.map { |row| row[64..69] }, base[true, 64..69].to_a)
      assert_equal(want[2][35..69], base[2, 35..69].to_a)
    end

    def bit_layouts
      base = (Cumo::Int32.new(6, 70).seq % 3).eq(0)
      {
        "whole" => base,
        "rows from the middle of a word" => base[1..4, true],
        "part of a row" => base[2, 35..69],
        "0-dim" => base[4, 68],
        "column" => base[true, 40],
        "column step" => base[true, (1..69).step(7)],
        "transposed" => base.transpose,
        "reversed both" => base[(5..0).step(-1), (69..0).step(-1)],
        "index rows" => base[[5, 0, 3, 3], 3..66],
        "index both" => base[[4, 1], [67, 0, 32]]
      }
    end

    # A view is brought together on the device before it is staged. The rows of
    # an Array become RObject on their own, and are read where they are.
    [
      Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64,
      Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64,
      Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat,
      Cumo::SComplex, Cumo::DComplex, Cumo::Bit, Cumo::RObject
    ].each do |dtype|
      test "RObject takes the elements of #{dtype} over every layout" do
        (dtype == Cumo::Bit ? bit_layouts : layouts(dtype)).each do |label, view|
          want = view.to_a
          assert_equal(want, Cumo::RObject.cast(view).to_a, "#{label} cast")
          wide = Cumo::RObject.new(2, *view.shape).fill(nil).store(view)
          assert_equal(view.ndim == 0 ? want * 2 : [want, want], wide.to_a, "#{label} broadcast")
          next if view.ndim == 0

          turned = Cumo::RObject.new(*view.shape.reverse).fill(nil)
          turned.transpose.store(view)
          assert_equal(want, turned.transpose.to_a, "#{label} into a transposed view")
          gaps = Cumo::RObject.new(*view.shape.map { |n| n * 2 }).fill(nil)
          gaps[*view.shape.map { |n| (0...n).map { |i| (2 * i) + 1 } }] = view
          assert_equal(want.flatten, gaps.to_a.flatten.compact, "#{label} into an index view")
          rows = Cumo::RObject.new(2, *view.shape).store([view, view])
          assert_equal([want, want], rows.to_a, "#{label} as rows")
        end
      end
    end

    test "RObject takes what a redefined allocate of its own wrote to the source" do
      [Cumo::Int32, Cumo::Bit].each do |dtype|
        { "row" => [0, true], "column" => [true, 0] }.each do |label, at|
          source = dtype.new(2, 2).fill(0)[*at]
          a = Cumo::RObject.new(2)
          a.define_singleton_method(:allocate) do
            super()
            source.fill(1)
            self
          end
          assert_equal([1, 1], a.store(source).to_a, "#{dtype} #{label}")
        end
      end
    end

    test "RObject takes a large array of short rows into a slice" do
      n = 4_200_000
      source = Cumo::DFloat.new(n, 2).seq
      a = Cumo::RObject.new(n, 3).fill(nil)
      a[true, 0..1] = source
      assert_equal([[0.0, 1.0, nil], [2.0, 3.0, nil]], a[0..1, true].to_a)
      assert_equal([(2 * n) - 2.0, (2 * n) - 1.0, nil], a[-1, true].to_a)
      assert_equal((0...n).step(99_991).map { |i| (2 * i) + 1.0 }, a[(0...n).step(99_991), 1].to_a)
      assert_equal((0...n).step(99_991).map { |i| 2.0 * i }, Cumo::RObject.cast(source[true, 0])[(0...n).step(99_991)].to_a)
    end

    test "RObject reads its objects back" do
      a = Cumo::RObject.new(2, 3).store([[1, "b", :c], [4.5, nil, { k: 6 }]])
      assert_equal([[1, "b", :c], [4.5, nil, { k: 6 }]], a.to_a)
      assert_equal([[{ k: 6 }, nil, 4.5], [:c, "b", 1]], a[(1..0).step(-1), (2..0).step(-1)].to_a)
      assert_equal("b", a[0, 1].extract_cpu)
      got = []
      a.each { |x| got << x }
      assert_equal([1, "b", :c, 4.5, nil, { k: 6 }], got)
    end

    # The rows a loop yields are read again once anything wrote device memory
    # in between, so a block that changes the array sees the change from the
    # next row on.
    test "each reads a row the block rewrote" do
      a = Cumo::DFloat.new(3, 4).seq
      got = []
      a.each_with_index do |x, i, j|
        a[2, true] = 100 if i == 0 && j == 0
        got << x
      end
      assert_equal((0..7).map(&:to_f) + [100.0] * 4, got)

      b = Cumo::DFloat.new(3, 4).seq
      got = []
      b.each_with_index do |x, i, j|
        b[1, true] = [7, 7, 7, 7] if i == 0 && j == 0
        got << x
      end
      assert_equal((0..3).map(&:to_f) + [7.0] * 4 + (8..11).map(&:to_f), got)
    end

    # A range past what is copied at once is copied a block at a time, as far as
    # the loop gets. to_a has the device gather a view of few elements instead.
    sub_test_case "over a large array" do
      setup do
        @a = Cumo::DFloat.new(3000, 3000).seq
      end

      teardown do
        @a.free
      end

      def large_layouts
        {
          "rows apart" => @a[(0..2999).step(7), 0..99],
          "index columns" => @a[(0..2999).step(7), [5, 2, 99]],
          "column" => @a[true, 0],
          "reversed" => @a[(2999..0).step(-599), (2999..0).step(-7)],
          "transposed" => @a.transpose[[0, 2999, 5], (0..2999).step(11)],
          "both ends" => @a[[2999, 0, 2999], [2999, 0]],
          "last" => @a[2999, 2999]
        }
      end

      test "reads views" do
        large_layouts.each do |label, v|
          want = v.dup.to_binary.unpack("d*")
          assert_equal(want, v.to_a.flatten, "#{label} to_a")
          got = []
          v.each { |x| got << x }
          assert_equal(want, got, "#{label} each")
          got = []
          v.each_with_index { |x, *i| got << [x, i] }
          assert_equal(want, got.map(&:first), "#{label} each_with_index")
          %i[map map_with_index].each do |meth|
            assert_equal(want.map { |x| x + 1 }, v.public_send(meth) { |x, *_i| x + 1 }.to_binary.unpack("d*"), "#{label} #{meth}")
          end
          assert_equal(want.map { |x| format("%d", x) }, v.format_to_a("%d").flatten, "#{label} format_to_a")
          assert_equal(want, Cumo::RObject.cast(v).to_a.flatten, "#{label} RObject")
        end
        assert { @a[0..1, 0..2].inspect.include?("3001") }
        assert { @a.inspect.include?("3001") }
      end

      test "reads every element" do
        starts = (0...3000).map { |i| 3000.0 * i }
        rows = @a.to_a
        assert_equal(starts, rows.map(&:first))
        assert_equal(starts.map { |x| (3000 * x) + 4_498_500 }, rows.map(&:sum))
        rows = @a.transpose.to_a
        assert_equal((0...3000).to_a, rows.map(&:first))
        assert_equal((0...3000).map { |i| (3000 * i) + 13_495_500_000 }, rows.map(&:sum))
      end

      # Memory malloc hands out again may hold what an earlier loop copied, so the
      # values change in between.
      test "reads elements far apart" do
        v = @a[(0..2999).step(100), 5]
        [0, 1].each do |from|
          @a.seq(from)
          want = (0...30).map { |i| from + (300_000 * i) + 5 }
          assert_equal(want.map(&:to_s), v.format_to_a("%d"))
          assert_equal([from + 8_999_999, from].map(&:to_s), @a.flatten[[8_999_999, 0]].format_to_a("%d"))
          @a.seq(from + 2)
          got = []
          v.each { |x| got << x }
          assert_equal(want.map { |x| x + 2 }, got)
        end
      end

      test "reads Bit" do
        b = Cumo::Bit.zeros(9000, 64_000)
        b[(0..8999).step(1000), (0..63_999).step(6400)] = 1
        v = b[(0..8999).step(500), (0..63_999).step(3200)]
        want = Array.new(18) { |i| Array.new(20) { |j| i.even? && j.even? ? 1 : 0 } }
        assert_equal(want, v.to_a)
        got = []
        v.each { |x| got << x }
        assert_equal(want.flatten, got)
        got = []
        v.each_with_index { |x, i, j| got << i * j if x == 1 }
        assert_equal((0..17).step(2).flat_map { |i| (0..19).step(2).map { |j| i * j } }, got)
        assert_equal([[1, 0, 0], [0, 0, 0]], b[[8000, 8999], 57_600..57_602].format("%d").to_a.map { |row| row.map(&:to_i) })
      end

      test "each sees what the block wrote ahead of it" do
        v = @a[(0..2999).step(10), 0..1]
        [1, 2, 3].each do |period|
          @a.seq
          want = v.dup.to_a.flatten
          got = []
          k = 0
          v.each do |x|
            got << x
            k += 1
            next if k == 600 || k % period != 0

            v[k / 2, k % 2] = -k
            want[k] = -k.to_f
          end
          assert_equal(want, got, "every #{period}")
        end
        got = []
        @a.seq.each do |x|
          @a[0, 5..6] = -x if x == 3
          got << x
          break if x == 8
        end
        assert_equal([0.0, 1.0, 2.0, 3.0, 4.0, -3.0, -3.0, 7.0, 8.0], got)
      end

      test "map_with_index in place writes what a later element reads" do
        v = @a[[0, 0, 2999, 0], 0..1]
        v.inplace.map_with_index { |x, *_i| x + 1 }
        assert_equal([3.0, 4.0], @a[0, 0..1].to_a)
        assert_equal([8_997_001.0, 8_997_002.0], @a[2999, 0..1].to_a)
      end

      # Far more than the host has memory for, and hardly any of it is touched.
      test "reads a few elements of an array too large for the host" do
        n = 1 << 37
        begin
          a = Cumo::Int8.new(n).allocate
        rescue Cumo::CUDA::OutOfMemoryError
          omit("this device does not allocate that much")
        end
        a[[0, 1, n - 1]] = [1, 2, 3]
        got = []
        a[[0, n - 1]].each { |x| got << x }
        assert_equal([1, 3], got)
        assert_equal([1, 2, 3], a[[0, 1, n - 1]].to_a)
        assert_equal(2, a.each_with_index { |x, i| break x if i == 1 })
        assert { a.inspect.include?("[1, 2, ") }
      ensure
        a&.free
      end

      test "reads a class that has another meaning for ELEMENT_BYTE_SIZE" do
        dtype = Class.new(Cumo::DFloat)
        dtype.const_set(:ELEMENT_BYTE_SIZE, "8 bytes")
        assert_equal([1.0, 2.0], dtype.new(4).seq[1..2].to_a)
      end

      test "an Enumerator left behind does not leak" do
        omit "needs /proc/self/status" unless File.readable?("/proc/self/status")
        v = @a.flatten[(0...9_000_000).step(8192)]
        rss = -> { File.read("/proc/self/status")[/VmRSS:\s+(\d+)/, 1].to_i }
        leave = lambda do |times|
          times.times do
            e = v.to_enum(:each)
            v.size.times { e.next }
            GC.start
          end
        end
        leave.call(3)
        before = rss.call
        leave.call(10)
        assert_operator(rss.call - before, :<, 280_000)
      end

      test "a loop left early or nested reads the right elements" do
        assert_equal(5.0, @a.each { |x| break x if x == 5 })
        assert_raise(IndexError) { @a.each { |x| raise IndexError if x == 5 } }
        got = []
        @a[[0, 2999], 1].each do |x|
          @a[[1, 2998], 2].each { |y| got << [x, y] }
        end
        assert_equal([1.0, 8_997_001.0].product([3002.0, 8_994_002.0]), got)
      end
    end

    test "an Enumerator that is held goes on after the GC" do
      a = Cumo::DFloat.new(40_000).seq
      %i[each each_with_index map map_with_index].each do |meth|
        e = a.to_enum(meth)
        got = [e.next]
        3.times do |i|
          GC.start
          assert_equal([i, 39_999 + i], (a + i).to_a.values_at(0, -1))
          got << e.next
        end
        assert_equal([0, 1, 2, 3], got.map { |x| Array(x)[0] }, meth.to_s)
      end
    end

    test "an Enumerator left behind does not leak its copy, nor one of a thread that ended" do
      omit "needs /proc/self/status" unless File.readable?("/proc/self/status")
      a = Cumo::DFloat.new(1_000_000).seq
      rss = -> { File.read("/proc/self/status")[/VmRSS:\s+(\d+)/, 1].to_i }
      %i[each each_with_index map map_with_index].each do |meth|
        leave = lambda do |times|
          times.times do
            a.to_enum(meth).next
            a.inplace.to_enum(meth).next
            2.times { Thread.new { a.inplace.to_enum(meth).next }.join }
            GC.start
          end
        end
        leave.call(3)
        before = rss.call
        leave.call(10)
        assert_operator(rss.call - before, :<, 60_000, meth.to_s)
      end
      assert_equal([0.0, 999_999.0], a.to_a.values_at(0, -1))
    end

    test "each reads a row a pinned copy rewrote" do
      a = Cumo::DFloat.new(2, 4).seq
      pinned = Cumo::CUDA::PinnedMemory.new(8 * 8)
      pinned.write(([7.0] * 8).pack("d*"))
      got = []
      a.each_with_index do |x, i, j|
        if i == 0 && j == 0
          a.set(pinned)
          pinned.synchronize
        end
        got << x
      end
      assert_equal([0.0] + [7.0] * 7, got)
    end

    test "a host read inside another host read reads the right array" do
      a = Cumo::DFloat.new(2, 3).seq
      b = Cumo::DFloat.new(2, 3).seq(100)
      got = []
      a.each { |x| got << [x, b.to_a.flatten, b[1, 2].extract_cpu] }
      assert_equal((0..5).map { |x| [x.to_f, (100..105).map(&:to_f), 105.0] }, got)
    end

    test "to_binary and marshal read a large array back in one piece" do
      a = Cumo::DFloat.new(1 << 21).seq
      s = a.to_binary
      assert_equal(a.size * 8, s.bytesize)
      assert_equal([0.0, 1.0, (1 << 21) - 1.0], s.unpack("d*").values_at(0, 1, -1))
      assert_equal(a.to_a, Marshal.load(Marshal.dump(a)).to_a)
      assert_equal((1 << 21) - 1.0, a[-1].extract_cpu)
    end

    test "empty and zero-length views read as empty" do
      assert_equal([], Cumo::DFloat.new(0).to_a)
      assert_equal([[], []], Cumo::DFloat.new(2, 0).to_a)
      assert_equal([], Cumo::DFloat.new(0, 4).to_a)
      got = []
      Cumo::DFloat.new(0).each { |x| got << x }
      assert_equal([], got)
      assert { Cumo::DFloat.new(2, 0).inspect.include?("(empty)") }
    end

    # Reading a small block through the managed pointer faulted its page
    # over and back; staging it takes a copy of the block alone.
    test "reading a fresh reduction back takes tens of microseconds" do
      r = Cumo::DFloat.new(2000).rand
      time = lambda do
        3.times { Float(r.sum) }
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        5.times.map do
          t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          Float(r.sum)
          Process.clock_gettime(Process::CLOCK_MONOTONIC) - t
        end.min
      end
      assert_operator time.call, :<, 0.0003
      time2 = lambda do
        5.times.map do
          t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          Cumo::DFloat.new(8).fill(1.0).to_a
          Process.clock_gettime(Process::CLOCK_MONOTONIC) - t
        end.min
      end
      assert_operator time2.call, :<, 0.0003
    end
  end

  sub_test_case "a scalar stored into an array" do
    test "reserves nothing from the pool" do
      omit("needs the memory pool to count with") unless Cumo::CUDA::MemoryPool.enabled?
      omit_unless_total_bytes_counts_arrays
      grew = lambda do |work|
        GC.start
        Cumo::CUDA::MemoryPool.free_all_blocks
        before = Cumo::CUDA::MemoryPool.total_bytes
        work.call
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        Cumo::CUDA::MemoryPool.total_bytes - before
      end
      [Cumo::SFloat, Cumo::DFloat, Cumo::Int32, Cumo::UInt8, Cumo::DComplex, Cumo::HFloat, Cumo::Bit].each do |dtype|
        a = dtype.zeros(256, 256)
        assert_equal(0, grew.call(-> { a[1..3, true] = 1 }), "#{dtype} a[range, true] = 1")
        assert_equal(0, grew.call(-> { a[] = 1 }), "#{dtype} a[] = 1")
        assert_equal(0, grew.call(-> { a.store(1) }), "#{dtype} store(1)")
        rows = a[Cumo::Int32.new(128).seq(255, -2), true]
        assert_equal(0, grew.call(-> { rows.store(1) }), "#{dtype} index view store(1)")
        masked = a[(Cumo::Int32.new(256, 256).seq % 3).eq(0)]
        assert_equal(0, grew.call(-> { masked.store(1) }), "#{dtype} mask view store(1)")
      end
    end

    test "lands where the view reaches, converted as a store converts it" do
      {
        Cumo::SFloat => [2.5, 2.5], Cumo::Int32 => [3.7, 3], Cumo::UInt8 => [-1, 255],
        Cumo::DComplex => [Complex(1, 2), Complex(1, 2)], Cumo::HFloat => [70000.0, Float::INFINITY],
        Cumo::RObject => [4, 4],
      }.each do |dtype, (value, stored)|
        a = dtype.zeros(5, 4)
        a[(4..0).step(-2), 1..2] = value
        want = Array.new(5) { |i| Array.new(4) { |j| i.even? && (1..2).cover?(j) ? stored : 0 } }
        assert_equal(want, a.to_a, dtype.to_s)
        b = dtype.zeros(5, 4)
        b[[3, 0], [2, 1]] = value
        assert_equal([[0, stored, stored, 0], [0] * 4, [0] * 4, [0, stored, stored, 0], [0] * 4], b.to_a, "#{dtype} index")
      end
    end

    test "a Bit reads any number as a bit" do
      [[2, 1], [0.5, 1], [-1, 1], [0, 0], [0.0, 0]].each do |value, bit|
        a = Cumo::Bit.new(6).fill(1 - bit)
        a[1..3] = value
        assert_equal([1 - bit, bit, bit, bit, 1 - bit, 1 - bit], a.to_a, value.inspect)
      end
      assert_raise(Cumo::NArray::CastError) { Cumo::Bit.new(3)[] = true }
    end

    test "is refused on a frozen array and for a value that is not a number" do
      assert_raise(RuntimeError) { Cumo::SFloat.new(2).freeze[] = 1 }
      assert_raise(Cumo::NArray::CastError) { Cumo::SFloat.new(2)[] = nil }
      assert_raise(Cumo::NArray::CastError) { Cumo::SFloat.new(0)[] = "x" }
    end

    test "is refused when the number does not fit, even into an empty array" do
      [0, 3].each do |n|
        assert_raise(RangeError) { Cumo::Int32.new(n).store(2**40) }
        assert_raise(RangeError) { Cumo::Int32.new(n)[] = 2**40 }
        assert_raise(RangeError) { Cumo::SFloat.new(n).store(Complex(1, 2)) }
      end
    end

    test "fills an index or mask view where it reaches" do
      [Cumo::SFloat, Cumo::Int32, Cumo::DComplex].each do |dtype|
        a = dtype.zeros(6, 4)
        a[[5, 0, 3], [3, 1]].fill(7)
        want = Array.new(6) { |i| Array.new(4) { |j| [5, 0, 3].include?(i) && [3, 1].include?(j) ? 7 : 0 } }
        assert_equal(want, a.to_a, "#{dtype} index")
        b = dtype.zeros(3, 4)
        mask = (Cumo::Int32.new(3, 4).seq % 5).eq(0)
        b[mask] = 9
        assert_equal(Array.new(12) { |k| (k % 5).zero? ? 9 : 0 }.each_slice(4).to_a, b.to_a, "#{dtype} mask")
      end
    end
  end

  sub_test_case "a length-one axis and an index view" do
    test "a length-one axis reads and writes the right elements" do
      assert_equal((0...5).map { |i| [i.to_f] }, Cumo::SFloat.new(5, 1).seq.to_a)
      assert_equal([(0...5).map(&:to_f)], Cumo::SFloat.new(1, 5).seq.to_a)
      a = Cumo::DFloat.new(3, 1, 4).seq
      assert_equal((0...12).each_slice(4).map { |r| [r.map { |x| x * 2.0 }] }, (a * 2).to_a)
      assert_equal([[6.0], [22.0], [38.0]], a.sum(axis: 2).to_a)
      assert_equal([[12.0, 15.0, 18.0, 21.0]], a.sum(axis: 0).to_a)
      b = Cumo::DFloat.new(4, 6).seq[true, 2..2]
      assert_equal([[2.0], [8.0], [14.0], [20.0]], b.to_a)
      b.fill(-1)
      assert_equal([[-1.0]] * 4, b.to_a)
      c = Cumo::Int32.new(2, 1, 3, 1).seq
      assert_equal([[[[0], [1], [2]]], [[[3], [4], [5]]]], c.to_a)
      assert_equal([[[[1], [2], [3]]], [[[4], [5], [6]]]], (c + 1).to_a)
    end

    test "rand, rand_norm, seq, real= and imag= write an index view where it is" do
      omit("needs the memory pool to count with") unless Cumo::CUDA::MemoryPool.enabled?
      omit_unless_total_bytes_counts_arrays
      grew = lambda do |work|
        GC.start
        Cumo::CUDA::MemoryPool.free_all_blocks
        before = Cumo::CUDA::MemoryPool.total_bytes
        work.call
        Cumo::CUDA::Runtime.cudaDeviceSynchronize
        Cumo::CUDA::MemoryPool.total_bytes - before
      end
      a = Cumo::SFloat.zeros(512, 256)
      rows = a[Cumo::Int32.new(128).seq(511, -4), true]
      cols = a[true, Cumo::Int32.new(64).seq(0, 4)]
      [[:rand, []], [:rand_norm, []], [:seq, []]].each do |meth, args|
        assert_equal(0, grew.call(-> { rows.send(meth, *args) }), "#{meth} rows")
        assert_equal(0, grew.call(-> { cols.send(meth, *args) }), "#{meth} cols")
      end
      a[[5, 0, 3], true].seq
      assert_equal((0...256).map(&:to_f), a[5, true].to_a)
      assert_equal((256...512).map(&:to_f), a[0, true].to_a)
      assert_equal((512...768).map(&:to_f), a[3, true].to_a)
      Cumo::SFloat.srand(7)
      x = Cumo::SFloat.new(4, 8).rand
      Cumo::SFloat.srand(7)
      y = Cumo::SFloat.zeros(8, 8)
      y[[6, 4, 2, 0], true].rand
      assert_equal(x.to_a, y[[6, 4, 2, 0], true].to_a)
      Cumo::SFloat.srand(7)
      x = Cumo::SFloat.new(8, 4).rand_norm
      Cumo::SFloat.srand(7)
      y = Cumo::SFloat.zeros(8, 8)
      y[true, [1, 3, 5, 7]].rand_norm
      assert_equal(x.to_a, y[true, [1, 3, 5, 7]].to_a)
      z = Cumo::DComplex.zeros(512, 256)
      zrows = z[Cumo::Int32.new(128).seq(511, -4), true]
      part = Cumo::DFloat.new(128, 256).seq
      assert_equal(0, grew.call(-> { zrows.real = part }), "real= rows")
      assert_equal(0, grew.call(-> { zrows.imag = part }), "imag= rows")
      z = Cumo::DComplex.zeros(4, 3)
      z[[3, 0], true].real = Cumo::DFloat[[1, 2, 3], [4, 5, 6]]
      z[true, [2, 0]].imag = 7.0
      assert_equal([[4 + 7i, 5, 6 + 7i], [7i, 0, 7i], [7i, 0, 7i], [1 + 7i, 2, 3 + 7i]], z.to_a)
    end

    test "a DFloat logseq answers exp10 and exp2 of the sequence for a base of 10 and 2" do
      x = Cumo::DFloat.new(1000).seq(0.5, 0.013)
      [nil, 10, 10.0, Cumo::DFloat[10.0]].each do |base|
        got = base ? Cumo::DFloat.new(1000).logseq(0.5, 0.013, base) : Cumo::DFloat.new(1000).logseq(0.5, 0.013)
        assert_equal(Cumo::DFloat::Math.exp10(x).to_a, got.to_a, "base #{base.inspect}")
      end
      [2, 2.0].each do |base|
        assert_equal(Cumo::DFloat::Math.exp2(x).to_a, Cumo::DFloat.new(1000).logseq(0.5, 0.013, base).to_a, "base #{base}")
      end
      x.to_a.zip(Cumo::DFloat.new(1000).logseq(0.5, 0.013).to_a).each do |e, got|
        assert_in_delta(10.0**e, got, 10.0**e * 1e-15)
      end
    end

    test "logseq writes a strided, index or transposed view where it is" do
      tolerance = {
        Cumo::DFloat => 1e-12, Cumo::DComplex => 1e-12, Cumo::SFloat => 1e-5, Cumo::SComplex => 1e-5,
        Cumo::HFloat => 1e-2, Cumo::BFloat => 1e-2
      }
      tolerance.each do |dtype, tol|
        near = lambda do |want, view, msg|
          want.zip(view.to_a.flatten).each { |w, g| assert((w - g).abs <= w.abs * tol, "#{dtype} #{msg}: #{w} #{g}") }
        end
        seq = ->(n, step) { (0...n).map { |i| 2.0**(0.5 + step * i) } }

        a = dtype.zeros(4, 5)
        a[true, 1..3].logseq(0.5, 0.3, 2)
        near.call(seq.call(12, 0.3), a[true, 1..3], "columns")
        assert_equal([0.0] * 8, (a[true, 0].to_a + a[true, 4].to_a).map { |x| x.abs }, "#{dtype} columns outside")

        a = dtype.zeros(4, 3)
        a[[3, 0], true].logseq(0.5, 0.3, 2)
        near.call(seq.call(6, 0.3), a[[3, 0], true], "rows")
        assert_equal([0.0] * 6, a[1..2, true].to_a.flatten.map { |x| x.abs }, "#{dtype} rows outside")

        a = dtype.zeros(5, 6)
        a[[4, 0, 2], [5, 1, 3]].logseq(0.5, 0.3, 2)
        near.call(seq.call(9, 0.3), a[[4, 0, 2], [5, 1, 3]], "two index axes")
        assert_equal(21, a.eq(0).count_true.to_i, "#{dtype} two index axes outside")

        a = dtype.zeros(3, 4)
        a.transpose.logseq(0.5, 0.3, 2)
        near.call(seq.call(12, 0.3), a.transpose, "transposed")

        a = dtype.zeros(*([2] * 9), 3)
        t = a.transpose
        t.logseq(0.5, 0.001, 2)
        near.call(seq.call(1536, 0.001), t, "transposed past the specialised dims")
      end
    end
  end
  sub_test_case "a store between arrays of the same type" do
    def check_store(klass, dst_shape, src_shape, msg)
      wide = (klass == Cumo::Int16 ? Cumo::Int32 : Cumo::Int16)
      base = wide.new(*src_shape).seq % 100
      got = klass.zeros(*dst_shape)
      want = klass.zeros(*dst_shape)
      yield(got, klass.cast(base))
      yield(want, base)
      assert_equal(want.to_a, got.to_a, "#{klass} #{msg}")
    end

    test "lands every element where a store from another type does" do
      [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::UInt16, Cumo::UInt32,
       Cumo::UInt64, Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat, Cumo::SComplex,
       Cumo::DComplex].each do |klass|
        [1, 2, 3, 4, 6, 8, 16].each do |c|
          check_store(klass, [2, 4, 4, c * 9], [2, 6, 6, c], "unfold c=#{c}") do |dst, src|
            9.times do |t|
              i, j = t.divmod(3)
              dst[true, true, true, c * t...c * (t + 1)] = src[true, i...i + 4, j...j + 4, true]
            end
          end
          check_store(klass, [5, c + 2], [5, c + 2], "shifted c=#{c}") { |dst, src| dst[true, 1..] = src[true, 0...c + 1] }
          check_store(klass, [3, 4, c], [3, 4, c], "reversed c=#{c}") { |dst, src| dst[] = src.reverse(0) }
          check_store(klass, [3, 4, c], [4, c], "broadcast c=#{c}") { |dst, src| dst[] = src }
          check_store(klass, [7 * c], [7 * c], "flat c=#{c}") { |dst, src| dst[] = src }
        end
      end
    end

    test "a copy of a view reads every element where the view does" do
      [Cumo::Int8, Cumo::Int16, Cumo::HFloat, Cumo::SFloat, Cumo::DFloat, Cumo::DComplex].each do |klass|
        [1, 2, 3, 4, 8].each do |c|
          v = klass.cast(Cumo::Int16.new(2, 6, 6, c).seq % 100)[true, 1...5, 2...6, true]
          assert_equal(v.to_a, v.dup.to_a, "#{klass} c=#{c}")
        end
      end
    end
  end
  sub_test_case "a store whose source overlaps its destination" do
    def expect_store(a)
      want = a.dup
      yield(want, a.dup)
      yield(a, a)
      wrong = a.is_a?(Cumo::Bit) ? (a ^ want) : a.ne(want)
      assert_equal(0, wrong.count_true.to_i)
    end

    test "reads the source as it was before the store" do
      n = 10_000_000
      [Cumo::SFloat, Cumo::Int8].each do |klass|
        seq = klass.cast(Cumo::Int32.new(n).seq % 97)
        expect_store(seq.dup) { |dst, src| dst[0...n - 1024] = src[1024..] }
        expect_store(seq.dup) { |dst, src| dst[1024..] = src[0...n - 1024] }
        expect_store(seq.dup) { |dst, src| dst[Cumo::Int32.new(n - 3).seq(3)] = src[0...n - 3] }
        grid = seq.reshape(n / 1000, 1000)
        expect_store(grid.dup) { |dst, src| dst[1.., true] = src[0...-1, true] }
        expect_store(grid.dup) { |dst, src| dst[true, 1..] = src[true, 0...-1] }
      end
      bits = (Cumo::Int32.new(n).seq % 3).eq(0)
      expect_store(bits.dup) { |dst, src| dst[100_000..] = src[0...n - 100_000] }
      expect_store(bits.reshape(n / 1000, 1000)) { |dst, src| dst[true, 1..] = src[true, 0...-1] }
    end

    test "does not trust the source's own dup" do
      n = 10_000_000
      seq = Cumo::SFloat.cast(Cumo::Int32.new(n).seq % 97)
      want = seq.dup
      want[0...n - 1024] = seq[1024..]
      a = seq.dup
      src = a[1024..]
      def src.dup = self
      a[0...n - 1024] = src
      assert_equal(0, a.ne(want).count_true.to_i)
    end

    test "copies the source only when it shares an element with the destination" do
      omit_unless_total_bytes_counts_arrays
      # Measured in a child, or blocks another test left in the pool serve the
      # copy and total_bytes does not move.
      script = <<~'RUBY'
        require "cumo/narray"
        pool = Cumo::CUDA::MemoryPool
        unless pool.enabled?
          print "no-pool"
          exit
        end
        copied = lambda do |dst, src|
          Cumo::CUDA::Runtime.cudaDeviceSynchronize
          GC.start
          pool.free_all_blocks
          GC.disable
          before = pool.total_bytes
          dst[] = src
          Cumo::CUDA::Runtime.cudaDeviceSynchronize
          grew = pool.total_bytes > before
          GC.enable
          grew
        end
        axis = lambda do |rng, n, len|
          step = [1, 2, 3, -1, -2].select { |st| (len - 1) * st.abs < n }.sample(random: rng)
          start = rng.rand(n - (len - 1) * step.abs)
          stop = start + (len - 1) * step.abs
          step > 0 ? (start..stop).step(step) : (stop..start).step(step)
        end
        rng = Random.new(1)
        out = []
        a = Cumo::SFloat.new(512, 512).seq
        out << [:halves, copied.(a[true, 0...256], a[true, 256..])]
        out << [:even_odd, copied.(a[true, (0..).step(2)], a[true, (1..).step(2)])]
        out << [:shifted, copied.(a[true, 0...256], a[true, 1..256])]
        600.times do
          shape = [[6, 8], [5, 7, 4], [16], [3, 4, 5, 2]].sample(random: rng)
          klass = [Cumo::Int8, Cumo::SFloat, Cumo::DComplex].sample(random: rng)
          index = Cumo::Int32.new(*shape).seq
          data = klass.cast(index)
          data = data * Complex(1, 1) if klass == Cumo::DComplex
          lens = shape.map { |n| 1 + rng.rand(n) }
          at_d = shape.each_with_index.map { |n, k| axis.(rng, n, lens[k]) }
          at_s = shape.each_with_index.map { |n, k| axis.(rng, n, lens[k]) }
          turn = shape.size > 1 && lens.uniq.size == 1 && rng.rand < 0.3
          perm = (0...shape.size).to_a.shuffle(random: rng)
          flip = ->(v) { turn ? v.transpose(*perm) : v }
          d = index[*at_d].to_a.flatten
          s = flip.(index[*at_s]).to_a.flatten
          next if d == s
          dst = data[*at_d]
          src = flip.(data[*at_s])
          want = src.to_a
          got = copied.(dst, src)
          out << [(d & s).empty? ? :apart : :meet, got, dst.to_a == want]
        end
        print "\n", [Marshal.dump(out)].pack("m0")
      RUBY
      raw = run_child(script)
      omit("memory pool is disabled") if raw == "no-pool"
      out = Marshal.load(raw.lines.last.unpack1("m0"))
      assert_equal([[:halves, false], [:even_odd, false], [:shifted, true]], out.shift(3))
      assert_equal([], out.reject { |_, _, right| right })
      assert_equal([], out.select { |kind, got, _| got != (kind == :meet) })
      assert_operator(out.count { |kind, _, _| kind == :meet }, :>, 100)
      assert_operator(out.count { |kind, _, _| kind == :apart }, :>, 100)
    end

    test "stores the even bits of a row from its odd bits" do
      bits = (Cumo::Int32.new(64, 96).seq % 3).eq(0)
      expect_store(bits.dup) { |dst, src| dst[true, (0..).step(2)] = src[true, (1..).step(2)] }
      expect_store(bits.dup) { |dst, src| dst[true, 0...48] = src[true, 48..] }
    end

    test "leaves a store from itself and from another array alone" do
      a = Cumo::SFloat.new(4, 8).seq
      a[] = a
      assert_equal((0...32).map(&:to_f), a.flatten.to_a)
      a[true, 0...4] = a[true, 0...4]
      assert_equal((0...32).map(&:to_f), a.flatten.to_a)
      b = Cumo::SFloat.new(4, 8).seq(100)
      a[true, 0...4] = b[true, 4...8]
      assert_equal([104.0, 105.0, 106.0, 107.0, 4.0, 5.0, 6.0, 7.0], a[0, true].to_a)
    end
  end
end
