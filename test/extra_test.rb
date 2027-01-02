# frozen_string_literal: true

require "stringio"

require_relative "test_helper"

class NArrayExtraTest < CumoTestBase
  include CumoChildProcess

  # instance methods

  def test_new_narray
    TYPES.each do |dtype|
      a = dtype[[0, 1, 2], [3, 4, 5]]
      na = a.new_narray
      assert_equal(2, na.ndim)
      assert_equal(2, na.shape[0])
      assert_equal(3, na.shape[1])
    end
  end

  def test_new_zeros
    TYPES.each do |dtype|
      a = dtype[[1], [2]]
      na = a.new_zeros
      assert_equal(2, na.ndim)
      assert_equal(2, na.shape[0])
      assert_equal(1, na.shape[1])
      assert_equal(0, na[0, 0])
      assert_equal(0, na[1, 0])
    end
  end

  def test_new_ones
    TYPES.each do |dtype|
      a = dtype[[2, 3], [4, 5]]
      na = a.new_ones
      assert_equal(2, na.ndim)
      assert_equal(2, na.shape[0])
      assert_equal(2, na.shape[1])
      assert_equal(1, na[0, 0])
      assert_equal(1, na[0, 1])
      assert_equal(1, na[1, 0])
      assert_equal(1, na[1, 1])
    end
  end

  def test_new_fill
    TYPES.each do |dtype|
      a = dtype[[1], [2]]
      na = a.new_fill(5)
      assert_equal(2, na.ndim)
      assert_equal(2, na.shape[0])
      assert_equal(1, na.shape[1])
      assert_equal(5, na[0, 0])
      assert_equal(5, na[1, 0])
    end
  end

  def test_fliplr
    TYPES.each do |dtype|
      a = dtype[[2, 3], [4, 5]]
      na = a.fliplr
      assert_equal(3, na[0, 0])
      assert_equal(2, na[0, 1])
      assert_equal(5, na[1, 0])
      assert_equal(4, na[1, 1])
    end
  end

  def test_flipud
    TYPES.each do |dtype|
      a = dtype[[2, 3], [4, 5]]
      na = a.flipud
      assert_equal(4, na[0, 0])
      assert_equal(5, na[0, 1])
      assert_equal(2, na[1, 0])
      assert_equal(3, na[1, 1])
    end
  end

  def test_rot90
    TYPES.each do |dtype|
      a = dtype[[0, 1], [2, 3]]
      na = a.rot90(0)
      assert_equal(a[0, 0], na[0, 0])
      assert_equal(a[0, 1], na[0, 1])
      assert_equal(a[1, 0], na[1, 0])
      assert_equal(a[1, 1], na[1, 1])

      na = a.rot90
      assert_equal(a[0, 1], na[0, 0])
      assert_equal(a[1, 1], na[0, 1])
      assert_equal(a[0, 0], na[1, 0])
      assert_equal(a[1, 0], na[1, 1])

      na = a.rot90(2)
      assert_equal(a[1, 1], na[0, 0])
      assert_equal(a[1, 0], na[0, 1])
      assert_equal(a[0, 1], na[1, 0])
      assert_equal(a[0, 0], na[1, 1])

      na = a.rot90(3)
      assert_equal(a[1, 0], na[0, 0])
      assert_equal(a[0, 0], na[0, 1])
      assert_equal(a[1, 1], na[1, 0])
      assert_equal(a[0, 1], na[1, 1])
    end
  end

  def test_to_i
    TYPES.each do |dtype|
      a = dtype[1, 2, 3]
      assert_raise(TypeError) { a.to_i }
      a = dtype[5]
      if [Cumo::DComplex, Cumo::SComplex].include?(dtype)
        assert_raise(RangeError) { a.to_i }
      else
        ai = a.to_i
        assert_equal(5, ai)
        assert_kind_of(Integer, ai)
      end
    end
  end

  def test_to_f
    TYPES.each do |dtype|
      a = dtype[1, 2, 3]
      assert_raise(TypeError) { a.to_f }

      a = dtype[5]
      if [Cumo::DComplex, Cumo::SComplex].include?(dtype)
        assert_raise(RangeError) { a.to_f }
      else
        af = a.to_f
        assert_equal(5, af)
        assert_kind_of(Float, af)
      end
    end
  end

  def test_to_c
    TYPES.each do |dtype|
      a = dtype[1, 2, 3]
      assert_raise(TypeError) { a.to_c }

      a = dtype[5]
      ac = a.to_c
      assert_equal(5 + 0i, ac)
      assert_kind_of(Complex, ac)
    end
  end

  def test_each_over_axis
    TYPES.each do |dtype|
      a = dtype[[0, 1], [2, 3]]
      enm = a.each_over_axis
      assert_instance_of(Enumerator, enm)
      assert_equal(2, enm.to_a.size)
      assert_equal(dtype[0, 1], enm.next)
      assert_equal(dtype[2, 3], enm.next)

      enm = a.each_over_axis(1)
      assert_instance_of(Enumerator, enm)
      assert_equal(2, enm.to_a.size)
      assert_equal(dtype[0, 2], enm.next)
      assert_equal(dtype[1, 3], enm.next)

      a = dtype.new
      assert_raise(ArgumentError) { a.each_over_axis(1) { |_v| nil } }
    end
  end

  def test_each_over_axis_on_an_unallocated_array
    assert_raise(RuntimeError) { Cumo::DFloat.new.each_over_axis { |_v| nil } }

    # Above zero dimensions it yields slices, which stay views whether or not
    # the array is allocated.
    yielded = []
    Cumo::DFloat.new(2, 3).each_over_axis { |v| yielded << v.shape }
    assert_equal([[3], [3]], yielded)
  end

  def test_aref_on_an_unallocated_array
    # A numeric index reads an element, so it has to raise rather than hand back
    # a view of memory that was never allocated.
    assert_raise(RuntimeError) { Cumo::DFloat.new(3)[1] }
    assert_raise(RuntimeError) { Cumo::DFloat.new(4, 5)[1, 1] }
    assert_raise(RuntimeError) { Cumo::Bit.new(3)[1] }
    assert_raise(RuntimeError) { Cumo::RObject.new(3)[1] }

    # A slice stays a view, allocated or not.
    assert_equal([2], Cumo::DFloat.new(3)[0..1].shape)
    assert_equal(2.0, Cumo::DFloat.new(3).seq(1)[1].extract_cpu)
  end

  def test_append
    TYPES.each do |dtype|
      a = dtype[1, 2]
      na = a.append([[3, 4], [5, 6]])
      assert_equal(1, na.ndim)
      assert_equal(6, na.size)

      a = dtype[[1, 2]]
      na = a.append([[3, 4], [5, 6]], axis: 0)
      assert_equal(2, na.ndim)
      assert_equal(3, na.shape[0])
      assert_equal(2, na.shape[1])
      assert_raise(Cumo::NArray::DimensionError) { a.append([3, 4], axis: 0) }

      a = dtype[[1], [2]]
      na = a.append([[3, 4], [5, 6]], axis: 1)
      assert_equal(2, na.ndim)
      assert_equal(2, na.shape[0])
      assert_equal(3, na.shape[1])
    end
  end

  def test_delete
    TYPES.each do |dtype|
      a = dtype[[1, 2], [3, 4], [5, 6]]
      na = a.delete(1)
      assert_equal(1, na.ndim)
      assert_equal(5, na.size)

      na = a.delete(1, 0)
      assert_equal(2, na.ndim)
      assert_equal(2, na.shape[0])
      assert_equal(2, na.shape[1])

      na = a.delete(1, 1)
      assert_equal(2, na.ndim)
      assert_equal(3, na.shape[0])
      assert_equal(1, na.shape[1])

      na = a.delete([0, 2], 0)
      assert_equal(2, na.ndim)
      assert_equal(1, na.shape[0])
      assert_equal(2, na.shape[1])
    end
  end

  def test_delete_and_insert_at_a_number_answer_what_an_array_of_it_does
    sources = (TYPES + [Cumo::HFloat, Cumo::BFloat, Cumo::Bit, Cumo::RObject]).flat_map do |dtype|
      a = dtype == Cumo::Bit ? Cumo::Bit[1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0] : dtype.new(12).seq
      [a, a.reshape(3, 4), a.reshape(4, 3).transpose, a[(0..-1).step(3)], a[[5, 0, 1]], a.reshape(2, 3, 2)]
    end
    seen = ->(x) { [x.class, x.shape, x.to_a] }
    sources.each do |a|
      [nil, *(-a.ndim...a.ndim)].each do |axis|
        len = axis ? a.shape[axis] : a.size
        [0, 1, -1, -len, 0..1, 1.., ..-2, 1...1, 1...len, -2...(len - 1), 2..0].each do |indice|
          positions = (0...len).to_a[indice]
          assert_equal(seen[a.delete(Array(positions), axis)], seen[a.delete(indice, axis)], [a, axis, indice])
        end
        slice = axis ? a.split(len, axis: axis)[1] : [1, 0]
        [1, Cumo::Int8[1], slice].each do |values|
          [0, 1, len, -1, -2, -len - 1].each do |pos|
            assert_equal(seen[a.insert([pos], values, axis: axis)], seen[a.insert(pos, values, axis: axis)], [a, axis, pos, values])
          end
        end
      end
    end
  end

  def test_delete_and_insert_of_a_zero_dimensional_array
    a = Cumo::Int32.cast(7)
    assert_equal([[], [7], [9, 7], [7, 8, 9]], [a.delete(0), a.delete(0...0), a.insert(0, 9), a.insert(-1, [8, 9])].map(&:to_a))
  end

  def test_delete_out_of_range
    a = Cumo::Int32[1, 2, 3]
    [3, -4].each { |i| assert_raise(IndexError) { a.delete(i) } }
    [4.., 0..3, -4..1].each { |range| assert_raise(RangeError) { a.delete(range) } }
  end

  def test_delete_with_an_invalid_axis
    a = Cumo::Int32[[1, 2], [3, 4]]
    [2, -3].each { |axis| assert_raise(ArgumentError.new("axis=#{axis} is invalid")) { a.delete(0, axis) } }
    to_int = Object.new
    def to_int.to_int = 1
    [-1, 1.0, to_int].each { |axis| assert_equal([[2], [4]], a.delete(0, axis).to_a, axis) }
  end

  def test_insert
    TYPES.each do |dtype|
      a = dtype[[1, 2], [3, 4], [5, 6]]
      na = a.insert(1, 9)
      assert_equal(1, na.ndim)
      assert_equal(7, na.size)
      assert_equal(9, na[1])

      na = a.insert(1, 9, axis: 1)
      assert_equal(2, na.ndim)
      assert_equal(3, na.shape[0])
      assert_equal(3, na.shape[1])
      assert_equal(dtype[9, 9, 9], na[true, 1])

      na = a.insert(1, [7, 8], axis: 0)
      assert_equal(2, na.ndim)
      assert_equal(4, na.shape[0])
      assert_equal(2, na.shape[1])
      assert_equal(dtype[7, 8], na[1, true])

      na = a.insert([0, 2], [8, 9], axis: 1)
      assert_equal(2, na.ndim)
      assert_equal(3, na.shape[0])
      assert_equal(4, na.shape[1])
      assert_equal(dtype[8, 8, 8], na[true, 0])
      assert_equal(dtype[9, 9, 9], na[true, 3])
    end
  end

  def test_insert_counts_a_negative_index_as_array_does
    host = [10, 20, 30]
    a = Cumo::Int32[*host]
    [1, 2, 5].each do |n|
      values = (1..n).to_a
      (-4..3).each do |i|
        assert_equal(host.dup.insert(i, *values), a.insert(i, values).to_a, [i, n])
        assert_equal(host.dup.insert(i, *values), a.insert(Cumo::Int8[i], values).to_a, [i, n])
        want = host.map { |v| [v] * 2 }.insert(i, *values.map { |v| [v] * 2 })
        got = Cumo::Int32[*host.map { |v| [v] * 2 }].insert([i], values.map { |v| [v] * 2 }, axis: 0)
        assert_equal(want, got.to_a, [i, n])
      end
    end
  end

  def test_insert_with_several_negative_indices
    a = Cumo::Int32[10, 20, 30]
    [
      [[-1, 0], [9, 10, 20, 30, 8]],
      [[0, -1], [8, 10, 20, 30, 9]],
      [[-1, -2], [10, 20, 9, 30, 8]],
      [[-1, -1], [10, 20, 30, 8, 9]],
      [[3, -1], [10, 20, 30, 8, 9]],
      [[-4, 0], [8, 9, 10, 20, 30]],
      [-2..-1, [10, 20, 8, 30, 9]]
    ].each do |idx, want|
      assert_equal(want, a.insert(idx, [8, 9]).to_a, idx)
    end
    b = Cumo::Int32[[1, 2, 3], [4, 5, 6]]
    [1, -1].each do |axis|
      assert_equal([[8, 1, 2, 3, 7], [8, 4, 5, 6, 7]], b.insert([-1, 0], [7, 8], axis: axis).to_a)
    end
    assert_equal([298, 9, 299, 8], Cumo::Int32.new(300).seq.insert(Cumo::Int8[-1, -2], [8, 9])[-4..].to_a)
    assert_equal([[8, 9]] * 2, [-1, [0, -1]].map { |idx| Cumo::Int32[].insert(idx, [8, 9]).to_a })
  end

  def test_insert_of_an_object_that_is_not_a_number
    a = Cumo::RObject[[1, 2], [3, 4]]
    assert_equal([[1, 2], ["x", "x"], [3, 4]], a.insert(1, "x", axis: 0).to_a)
    assert_equal([[1, "x", 2], [3, "x", 4]], a.insert(1, "x", axis: 1).to_a)
    assert_equal([1, "x", 2, 3, 4], a.insert(1, "x").to_a)
    assert_equal([1, "x", 2], Cumo::RObject[1, 2].insert(1, "x", axis: 0).to_a)
  end

  def test_insert_with_an_axis_into_one_dimension
    a = Cumo::Int32[1, 2]
    [0, -1].each do |axis|
      assert_equal([1, 9, 2], a.insert(1, 9, axis: axis).to_a, axis)
      assert_equal([1, 8, 9, 2], a.insert(1, [8, 9], axis: axis).to_a, axis)
      assert_equal([1, 2, 9], a.insert(-1, 9, axis: axis).to_a, axis)
    end
  end

  def test_insert_with_an_axis_into_three_dimensions
    a = Cumo::Int32.new(2, 2, 2).seq
    assert_equal([[[0, 1], [2, 3]], [[9, 9], [9, 9]], [[4, 5], [6, 7]]], a.insert(1, 9, axis: 0).to_a)
    assert_equal([[[0, 1], [2, 3]], [[8, 9], [8, 9]], [[4, 5], [6, 7]]], a.insert(1, [8, 9], axis: 0).to_a)
    assert_equal([[[0, 1], [9, 9], [2, 3]], [[4, 5], [9, 9], [6, 7]]], a.insert(1, 9, axis: 1).to_a)
    assert_equal([[[0, 9, 1], [2, 9, 3]], [[4, 9, 5], [6, 9, 7]]], a.insert(1, 9, axis: -1).to_a)

    v = Cumo::Int32[[6, 7], [8, 9]]
    assert_equal([[[0, 1], [6, 7], [2, 3]], [[4, 5], [8, 9], [6, 7]]], a.insert(1, v, axis: -2).to_a)
    v = Cumo::Int32.new(2, 2, 2).seq(10)
    assert_equal(a.insert([1], v, axis: 1), a.insert(1, v, axis: 1))
  end

  def test_insert_of_an_empty_array_with_an_axis
    a = Cumo::Int32[[1], [2]]
    empty = Cumo::Int32.new(1, 0)
    [1, [1]].each do |i|
      assert_raise(Cumo::NArray::ShapeError) { a.insert(i, [], axis: 0) }
      assert_raise(Cumo::NArray::ShapeError) { a.insert(i, empty, axis: 0) }
      assert_raise(Cumo::NArray::ShapeError) { a[true, :new, true].insert(i, [], axis: 0) }
      assert_equal([1, 2], a.flatten.insert(i, [], axis: 0).to_a)
      assert_equal([3, 0], Cumo::Int32.new(2, 0).insert(i, [], axis: 0).shape)
    end
  end

  def test_insert_with_an_invalid_axis
    a = Cumo::Int32[[1, 2], [3, 4]]
    [1, [1]].each do |i|
      [2, -3].each { |axis| assert_raise(ArgumentError.new("axis=#{axis} is invalid")) { a.insert(i, 9, axis: axis) } }
      [-1, 1.0].each { |axis| assert_equal([[1, 9, 2], [3, 9, 4]], a.insert(i, 9, axis: axis).to_a, axis) }
      assert_raise(Cumo::NArray::DimensionError) { a.insert(i, [[[9]]], axis: 0) }
    end
  end

  def test_insert_of_no_values
    a = Cumo::Int32[10, 20, 30]
    [-5, -1, 0, 3, [], [-5]].each { |idx| assert_equal([10, 20, 30], a.insert(idx, []).to_a, idx) }
  end

  def test_insert_leaves_negative_indices_alone
    a = Cumo::Int32[10, 20, 30]
    base = Cumo::Int64[-1, 99, 0, 3]
    idx = base[[0, 2, 3]].inplace!
    2.times { assert_equal([9, 10, 20, 30, 8, 7], a.insert(idx, [8, 9, 7]).to_a) }
    assert_equal([[-1, 0, 3], true, [-1, 99, 0, 3]], [idx.to_a, idx.inplace?, base.to_a])
    assert_equal([9, 10, 20, 30, 8], a.insert(Cumo::Int64[-1, 0].inplace!.freeze, [8, 9]).to_a)
  end

  def test_insert_rejects_an_index_before_the_start
    a = Cumo::Int32[10, 20, 30]
    [-5, [-5], [-5, 0], [0, -5], [-5, -5], Cumo::DFloat[-Float::INFINITY]].each do |idx|
      assert_raise(IndexError) { a.insert(idx, [8, 9]) }
      assert_raise(IndexError) { a.insert(idx, 8) }
    end
    assert_raise(IndexError) { Cumo::Int32[[1, 2], [3, 4]].insert([-4, 0], [7, 8], axis: 1) }
  end

  def test_insert_leaves_the_index_array_alone
    a = Cumo::Int32[10, 20, 30]
    [Cumo::Int8, Cumo::Int32, Cumo::Int64, Cumo::UInt64].each do |dtype|
      idx = dtype[2, 0]
      2.times { assert_equal([9, 10, 20, 8, 30], a.insert(idx, [8, 9]).to_a, dtype) }
      assert_equal([2, 0], idx.to_a, dtype)
      assert_equal([9, 10, 20, 8, 30], a.insert(idx.freeze, [8, 9]).to_a, dtype)
    end

    base = Cumo::Int64[0, 7, 1, 7]
    x = Cumo::Int32[[1, 2], [3, 4]]
    assert_equal([[8, 8], [1, 2], [9, 9], [3, 4]], x.insert(base[[0, 2]], Cumo::Int32[[8, 8], [9, 9]], axis: 0).to_a)
    assert_equal([0, 7, 1, 7], base.to_a)
  end

  def test_insert_takes_an_index_of_a_narrow_type_past_its_range
    a = Cumo::Int32.new(256).seq
    want = (0..249).to_a + [-1, 250, 251, -2, 252, 253, 254, -3, 255]
    assert_equal(want, a.insert(Cumo::UInt8[250, 252, 255], [-1, -2, -3]).to_a)
  end

  def test_insert_takes_a_single_index_of_a_coarse_float
    a = Cumo::Int32.new(300).seq
    want = (0..255).to_a + [-1, -2, -3] + (256..299).to_a
    assert_equal(want, a.insert(Cumo::BFloat[256], [-1, -2, -3]).to_a)
  end

  def test_insert_takes_a_frozen_index_with_the_inplace_flag
    a = Cumo::Int32[10, 20, 30]
    [1, -3].each do |i|
      idx = Cumo::Int64[i].inplace!.freeze
      assert_equal([10, 9, 20, 30], a.insert(idx, [9]).to_a, i)
      assert_equal([[i], true], [idx.to_a, idx.inplace?])
    end
  end

  def test_insert_does_not_read_a_mask_as_positions
    a = Cumo::Int32[10, 20, 30]
    assert_raise(TypeError) { a.insert(Cumo::Bit[1, 0, 1], [7, 8, 9]) }
    assert_raise(TypeError) { a.insert(Cumo::Bit[], []) }
  end

  def test_instance_method_concatenate
    TYPES.each do |dtype|
      a = dtype[[1, 2], [3, 4]]
      b = dtype[[5, 6]]
      na = a.concatenate(b, axis: 0)
      assert_equal(2, na.ndim)
      assert_equal(3, na.shape[0])
      assert_equal(2, na.shape[1])
      assert_equal(na[2, true], b[0, true])

      na = a.concatenate(b.transpose, axis: 1)
      assert_equal(2, na.ndim)
      assert_equal(2, na.shape[0])
      assert_equal(3, na.shape[1])
      assert_equal(na[true, 2], b[0, true])

      a = dtype[1, 2]
      na = a.concatenate([3, 4])
      assert_equal(1, na.ndim)
      assert_equal(4, na.size)
      assert_equal(3, na[2])
      assert_equal(4, na[3])

      na = a.concatenate(3)
      assert_equal(1, na.ndim)
      assert_equal(3, na.size)
      assert_equal(3, na[2])
      assert_raise(TypeError) { a.concatenate('3') }
    end
  end

  def test_split
    TYPES.each do |dtype|
      a = dtype.new(6).seq
      na = a.split(2)
      assert_equal(2, na.size)
      assert_equal(dtype[0, 1, 2], na[0])
      assert_equal(dtype[3, 4, 5], na[1])

      na = a.split([2, 5])
      assert_equal(3, na.size)
      assert_equal(dtype[0, 1], na[0])
      assert_equal(dtype[2, 3, 4], na[1])
      assert_equal(dtype[5], na[2])

      na = a.split(Cumo::UInt8[2, 5])
      assert_equal(3, na.size)
      assert_equal(dtype[0, 1], na[0])
      assert_equal(dtype[2, 3, 4], na[1])
      assert_equal(dtype[5], na[2])

      a = dtype.new(2, 3).seq
      na = a.split(2, axis: 1)
      assert_equal(2, na.size)
      assert_equal(dtype[[0, 1], [3, 4]], na[0])
      assert_equal(dtype[[2], [5]], na[1])
      assert_raise(TypeError) { a.split('2') }
    end
  end

  def test_split_of_an_empty_array
    [*TYPES, Cumo::Bit, Cumo::RObject].each do |dtype|
      [[[], [[0]]],
       [[0], [[0], [0]]],
       [[1, 2], [[0], [0], [0]]]].each do |positions, shapes|
        pieces = dtype.new(0).split(positions)
        assert_equal(shapes, pieces.map(&:shape), "#{dtype} #{positions}")
        assert_equal([dtype], pieces.map(&:class).uniq)
      end
      assert_equal([[0, 2], [0, 2]], dtype.new(0, 2).split([1]).map(&:shape))
      assert_equal([[0, 1], [0, 1]], dtype.new(0, 2).split([1], axis: 1).map(&:shape))
      assert_equal([[2, 0], [2, 0]], dtype.new(2, 0).hsplit([1]).map(&:shape))
    end
  end

  def test_split_of_a_view_at_and_past_the_end
    a = Cumo::Int32[1, 2, 3]
    [a.reverse, a[[2, 1, 0]], Cumo::Int32[3, 0, 2, 0, 1][(0..).step(2)]].each do |v|
      assert_equal([[3, 2, 1], [], [2, 1]], v.split([3, 1]).map(&:to_a))
      pieces = v.split([3, 5])
      assert_equal([[3, 2, 1], [], []], pieces.map(&:to_a))
      assert_equal([[], [], [1, 2, 3]],
                   [pieces[1] + 1, pieces[2].split([1])[1].copy, pieces[1].concatenate(a)].map(&:to_a))
    end
  end

  def test_vsplit
    TYPES.each do |dtype|
      a = dtype.new(3, 2).seq
      na = a.vsplit(2)
      assert_equal(2, na.size)
      assert_equal(dtype[[0, 1], [2, 3]], na[0])
      assert_equal(dtype[[4, 5]], na[1])
    end
  end

  def test_hsplit
    TYPES.each do |dtype|
      a = dtype.new(3, 2).seq
      na = a.hsplit(2)
      assert_equal(2, na.size)
      assert_equal(dtype[[0], [2], [4]], na[0])
      assert_equal(dtype[[1], [3], [5]], na[1])
    end
  end

  def test_dsplit
    TYPES.each do |dtype|
      a = dtype.new(3, 2, 2).seq
      na = a.dsplit(2)
      assert_equal(2, na.size)
      assert_equal(dtype[[[0], [2]], [[4], [6]], [[8], [10]]], na[0])
      assert_equal(dtype[[[1], [3]], [[5], [7]], [[9], [11]]], na[1])
    end
  end

  def test_tile
    TYPES.each do |dtype|
      a = dtype.new(3).seq
      na = a.tile(2)
      assert_equal(dtype[0, 1, 2, 0, 1, 2], na)

      na = a.tile(2, 2)
      assert_equal(dtype[[0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2]], na)

      na = a.tile(2, 1, 2)
      assert_equal(dtype[[[0, 1, 2, 0, 1, 2]], [[0, 1, 2, 0, 1, 2]]], na)

      a = dtype.new(2, 2).seq
      na = a.tile(2)
      assert_equal(dtype[[0, 1, 0, 1], [2, 3, 2, 3]], na)

      na = a.tile(2, 2)
      assert_equal(dtype[[0, 1, 0, 1], [2, 3, 2, 3], [0, 1, 0, 1], [2, 3, 2, 3]], na)
    end
  end

  def test_tile_without_counts
    [Cumo::Int32, Cumo::Bit, Cumo::RObject].each do |dtype|
      a = dtype[[1, 0], [0, 0]]
      [a, a.transpose, a[[1, 0], true], a.inplace].each do |v|
        b = v.tile
        assert_equal([dtype, v.to_a, false], [b.class, b.to_a, b.inplace?])
        b.store(1)
        assert_equal([[1, 0], [0, 0]], a.to_a)
      end
    end
  end

  def test_tile_of_an_empty_array
    [*TYPES, Cumo::Bit, Cumo::RObject].each do |dtype|
      [[[0], [2], [0]],
       [[0], [3, 2], [3, 0]],
       [[0, 2], [2, 1], [0, 2]],
       [[0, 2], [3], [0, 6]],
       [[2, 0], [3, 1, 2], [3, 2, 0]],
       [[0, 1, 1, 1, 1, 1, 1], [2], [0, 1, 1, 1, 1, 1, 2]],
       [[0, 2], [], [0, 2]]].each do |shape, counts, expected|
        b = dtype.new(*shape).tile(*counts)
        assert_equal([dtype, expected], [b.class, b.shape], "#{shape} #{counts}")
      end
      assert_raise(ArgumentError) { dtype.new(0).tile(0) }
    end
  end

  def test_tile_of_a_zero_dimensional_array
    [*TYPES, Cumo::Bit, Cumo::RObject].each do |dtype|
      a = dtype.new.fill(1)
      b = a.tile
      assert_equal([dtype, [], [1]], [b.class, b.shape, b.to_a])
      b.store(0)
      assert_equal([1], a.to_a)
      assert_equal([[1, 1], [1, 1]], a.tile(2, 2).to_a)
    end
  end

  def test_zero_dimensional_array_of_an_array_under_compatible_mode
    orig = Cumo.compatible_mode_enabled?
    Cumo.enable_compatible_mode
    a = Cumo::RObject.new.fill([7, 8])
    assert_equal([[[7, 8]], [[7, 8]] * 2, [[7, 8]] * 2], [a.tile, a.tile(2), a.repeat(2)].map(&:to_a))
  ensure
    orig ? Cumo.enable_compatible_mode : Cumo.disable_compatible_mode
  end

  def test_repeat
    TYPES.each do |dtype|
      a = dtype.new(2, 3).seq
      na = a.repeat(2)
      assert_equal(dtype[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], na)

      na = a.repeat(2, axis: 0)
      assert_equal(dtype[[0, 1, 2], [0, 1, 2], [3, 4, 5], [3, 4, 5]], na)

      na = a.repeat(2, axis: 1)
      assert_equal(dtype[[0, 0, 1, 1, 2, 2], [3, 3, 4, 4, 5, 5]], na)
      assert_raise(ArgumentError) { a.repeat(2, axis: '0') }

      na = a.repeat([1, 2], axis: 0)
      assert_equal(dtype[[0, 1, 2], [3, 4, 5], [3, 4, 5]], na)
      assert_raise(ArgumentError) { a.repeat([1, 2], axis: 1) }
    end
  end

  def test_repeat_with_one_count_for_every_element
    repeated = lambda do |list, axis, count|
      next list.flat_map { |e| [e] * count } if axis == 0

      list.map { |e| repeated[e, axis - 1, count] }
    end
    [*TYPES, Cumo::Bit, Cumo::RObject].each do |dtype|
      kinds = dtype == Cumo::Bit ? 2 : 60
      a = dtype.cast(Array.new(60) { |i| (i * 7) % kinds }).reshape(4, 3, 5)
      views = [a, a[1..2, true, (0..4) % 2], a[true, [2, 0, 0], true], a.transpose, a.reverse(0), a.inplace]
      views.each do |v|
        before = v.to_a
        [-3, -2, -1, 0, 1, 2].product([1, 2, 3]) do |axis, count|
          b = v.repeat(count, axis:)
          shape = v.shape
          shape[axis] *= count
          assert_equal([dtype, shape, repeated[before, axis % 3, count]], [b.class, b.shape, b.to_a])
        end
        assert_equal(before.flatten.flat_map { |e| [e] * 2 }, v.repeat(2).to_a)
        assert_equal(before, v.to_a)
      end
    end
  end

  def test_repeat_of_an_empty_array
    a = Cumo::Int32.new(0, 3)
    assert_equal([[0], [0, 3], [0, 6]], [a.repeat(2), a.repeat(2, axis: 0), a.repeat(2, axis: 1)].map(&:shape))
    assert_equal([[0], [0, 3]], [a.repeat(2**64), a.repeat(2**64, axis: 0)].map(&:shape))
  end

  def test_repeat_at_the_limit_of_dimensions
    shape = [2, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 2]
    a = Cumo::Int32.new(*shape).seq
    assert_raise(ArgumentError) { Cumo::Int32.new(*shape, 1) }
    12.times do |axis|
      counts = [2] * shape[axis]
      assert_equal(a.repeat(counts, axis:), a.repeat(2, axis:))
      assert_equal(a.transpose.repeat(counts.map { 3 }, axis: 11 - axis), a.transpose.repeat(3, axis: 11 - axis))
    end
  end

  def test_repeat_keeps_a_subclass
    dtype = Class.new(Cumo::DFloat) do
      def initialize(width) = super(2, width)
      def store(other) = super(Cumo::DFloat.cast(other) * 2)
    end
    a = dtype.new(1).seq
    assert_equal([dtype, [0, 0, 1, 1]], [a.repeat(2).class, a.repeat(2).to_a])
    assert_equal([dtype, [[0, 0], [1, 1]]], [a.repeat(2, axis: 1).class, a.repeat(2, axis: 1).to_a])
    b = Class.new(Cumo::Bit).new(2).store([0, 1])
    assert_equal(b.repeat([2, 2]).class, b.repeat(2).class)
  end

  def test_repeat_of_a_column_major_array
    a = Cumo::Int32.allocate
    a.marshal_load([1, [2, 3], 2, Cumo::Int32.new(2, 3).seq.to_binary])
    assert_predicate(a, :column_major?)
    [nil, 0, 1].each do |axis|
      assert_equal(a.repeat([2] * (axis ? a.shape[axis] : 6), axis:), a.repeat(2, axis:))
    end
  end

  def test_repeat_refuses_a_result_too_large_to_hold
    [Cumo::Int8, Cumo::Bit].each do |dtype|
      a = dtype.new(4).fill(1)
      assert_raise(RangeError) { a.repeat(2**62) }
      assert_raise(RangeError) { a.repeat((2**62) - 1) }
      assert_raise(RangeError) { a.repeat(2**64) }
    end
  end

  def test_repeat_of_a_zero_dimensional_array
    [*TYPES, Cumo::Bit, Cumo::RObject].each do |dtype|
      a = dtype.new.fill(1)
      [[2, [1, 1]], [[3], [1, 1, 1]], [Cumo::Int32[1], [1]], [[0], []]].each do |count, expected|
        b = a.repeat(count)
        assert_equal([dtype, [expected.size], expected], [b.class, b.shape, b.to_a], count.to_s)
      end
      assert_raise(ArgumentError) { a.repeat([1, 2]) }
    end
  end

  def test_diff
    TYPES.each do |dtype|
      a = dtype[1, 3, 5, 7, 9]
      na = a.diff
      assert_equal(dtype[2, 2, 2, 2], na)

      a = dtype[1, 3, 5, 9]
      na = a.diff(2)
      assert_equal(dtype[0, 2], na)

      a = dtype[[0, 3, 6, 8], [1, 5, 6, 10]]
      na = a.diff(axis: 0)
      assert_equal(dtype[[1, 2, 0, 2]], na)

      na = a.diff(axis: 1)
      assert_equal(dtype[[3, 3, 2], [4, 1, 4]], na)
    end
  end

  def test_diff_complex_infinity
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      a = dtype[Complex(Float::INFINITY, 1), Complex(2, 5)]
      assert_equal([Complex(-Float::INFINITY, 4)], a.diff.to_a)
    end
  end

  def test_diff_keeps_subclass
    klass = Class.new(Cumo::DFloat)
    assert_equal(klass, klass.new(3).seq.diff.class)
  end

  def test_diff_robject_calls_times_and_plus
    x = Object.new
    def x.*(other)
      10 * other
    end
    assert_equal([-3], Cumo::RObject[x, 7].diff.to_a)
  end

  def test_triu
    TYPES.each do |dtype|
      a = dtype.new(3, 3).seq + 1
      na = a.triu
      assert_equal(dtype[[1, 2, 3], [0, 5, 6], [0, 0, 9]], na)

      na = a.triu(1)
      assert_equal(dtype[[0, 2, 3], [0, 0, 6], [0, 0, 0]], na)

      na = a.triu(-1)
      assert_equal(dtype[[1, 2, 3], [4, 5, 6], [0, 8, 9]], na)

      av = a[0...2, 0...2]
      refute_predicate(av, :contiguous?)

      av.triu!
      assert_equal(dtype[[1, 2, 3], [0, 5, 6], [7, 8, 9]], a)
    end
  end

  def test_tril
    TYPES.each do |dtype|
      a = dtype.new(3, 3).seq + 1
      na = a.tril
      assert_equal(dtype[[1, 0, 0], [4, 5, 0], [7, 8, 9]], na)

      na = a.tril(1)
      assert_equal(dtype[[1, 2, 0], [4, 5, 6], [7, 8, 9]], na)

      na = a.tril(-1)
      assert_equal(dtype[[0, 0, 0], [4, 0, 0], [7, 8, 0]], na)

      av = a[1...3, 1...3]
      refute_predicate(av, :contiguous?)

      av.tril!
      assert_equal(dtype[[1, 2, 3], [4, 5, 0], [7, 8, 9]], a)
    end
  end

  def test_triu_and_tril_of_a_stack_of_wide_and_tall_matrices
    TYPES.each do |dtype|
      [[2, 3, 4], [2, 4, 3]].each do |shape|
        a = dtype.new(*shape).seq + 1
        values = a.to_a
        [-1, 0, 2].each do |k|
          upper = values.map { |m| m.each_with_index.map { |row, i| row.each_with_index.map { |x, j| j - i >= k ? x : 0 } } }
          lower = values.map { |m| m.each_with_index.map { |row, i| row.each_with_index.map { |x, j| j - i <= k ? x : 0 } } }
          assert_equal(dtype[*upper], a.triu(k))
          assert_equal(dtype[*lower], a.tril(k))
        end
      end
    end
  end

  def test_triu_and_tril_through_a_contiguous_view
    TYPES.each do |dtype|
      a = dtype.new(4, 3).seq + 1
      av = a[1..2, true]
      assert_predicate(av, :contiguous?)

      av.triu!
      assert_equal(dtype[[1, 2, 3], [4, 5, 6], [0, 8, 9], [10, 11, 12]], a)

      b = dtype.new(4, 3).seq + 1
      b[1..2, true].tril!
      assert_equal(dtype[[1, 2, 3], [4, 0, 0], [7, 8, 0], [10, 11, 12]], b)
    end
  end

  def test_triu_and_tril_of_bit
    a = Cumo::Bit.cast(Cumo::Int32.ones(3, 3))
    assert_equal(Cumo::Bit[[1, 1, 1], [0, 1, 1], [0, 0, 1]], a.triu)
    assert_equal(Cumo::Bit[[0, 0, 0], [1, 0, 0], [1, 1, 0]], a.tril(-1))
  end

  def test_triu_and_tril_with_a_k_that_is_not_an_integer
    a = Cumo::DFloat.new(3, 3).seq + 1
    assert_equal(Cumo::DFloat[[1, 2, 3], [4, 5, 6], [0, 8, 9]], a.triu(-0.5))
    assert_equal(Cumo::DFloat[[1, 2, 0], [4, 5, 6], [7, 8, 9]], a.tril(0.5))
    assert_equal(a.triu(1), a.triu(Cumo::Int32[0, 1, 2][1]))
    assert_equal(a.tril(1), a.tril(Cumo::Int32[0, 1, 2][1]))
  end

  def test_triu_and_tril_beyond_one_launch_of_rows_and_columns
    assert_equal(3, Cumo::Int32.ones(70_000, 2).triu.sum.to_i)
    assert_equal(139_999, Cumo::Int32.ones(70_000, 2).tril.sum.to_i)
    assert_equal(105_000, Cumo::Int32.ones(35_000, 2, 2).triu.sum.to_i)
    assert_equal(50_000, Cumo::Int32.ones(1, 200_000).triu(150_000).sum.to_i)
    assert_equal(150_001, Cumo::Int32.ones(1, 200_000).tril(150_000).sum.to_i)
  end

  def test_triu_and_tril_of_an_empty_matrix
    [*TYPES, Cumo::Bit, Cumo::RObject].each do |dtype|
      [[0, 3], [3, 0], [2, 0, 3], [0, 3, 2]].each do |shape|
        [0, 1, -1.0].each do |k|
          assert_equal(shape, dtype.new(*shape).triu(k).shape)
          assert_equal(shape, dtype.new(*shape).tril(k).shape)
        end
      end
    end
  end

  def test_diag_indices
    TYPES.each do |dtype|
      a = dtype[1, 2, 3]
      assert_raise(Cumo::NArray::ShapeError) { a.diag_indices }

      a = dtype[[1, 2], [3, 4]]
      assert_equal(Cumo::Int32[0, 3], a.diag_indices)

      a = dtype[[1, 2, 3], [4, 5, 6]]
      assert_equal(Cumo::Int32[0, 4], a.diag_indices)

      a = dtype[[1, 2], [3, 4], [5, 6]]
      assert_equal(Cumo::Int32[0, 3], a.diag_indices)
    end
  end

  def test_diag
    TYPES.each do |dtype|
      a = dtype[1, 2]
      na = a.diag
      assert_equal(dtype[[1, 0], [0, 2]], na)

      na = a.diag(1)
      assert_equal(dtype[[0, 1, 0], [0, 0, 2], [0, 0, 0]], na)

      na = a.diag(-1)
      assert_equal(dtype[[0, 0, 0], [1, 0, 0], [0, 2, 0]], na)
    end
  end

  def test_diag_of_an_empty_array
    [*TYPES, Cumo::Bit, Cumo::RObject].each do |dtype|
      assert_equal([dtype, [0, 0]], dtype.new(0).diag.then { |a| [a.class, a.shape] })
      assert_equal(dtype.zeros(2, 2), dtype.new(0).diag(2))
      assert_equal(dtype.zeros(1, 1), dtype.new(0).diag(-1))
      assert_equal(dtype.zeros(3, 1, 1), dtype.new(3, 0).diag(1))
      assert_equal([3, 0, 0], dtype.new(3, 0).diag.shape)
      assert_equal([0, 3, 3], dtype.new(0, 2).diag(1).shape)
    end
  end

  def argsort_ref_3d(ary, axis)
    res = Cumo::Int32.zeros(*ary.shape)
    d0, d1 = [0, 1, 2] - [axis]
    ary.shape[d0].times do |i|
      ary.shape[d1].times do |j|
        slicer = Array.new(3, true)
        slicer[d0] = i
        slicer[d1] = j
        res[*slicer] = ary[*slicer].sort_index
      end
    end
    res
  end

  def test_argsort
    types = [Cumo::SFloat, Cumo::DFloat, Cumo::Int64, Cumo::Int32, Cumo::Int16, Cumo::Int8,
             Cumo::UInt64, Cumo::UInt32, Cumo::UInt16, Cumo::UInt8]
    types.each do |dtype|
      a = dtype.new(24).seq.reshape(2, 3, 4)
      s = a.argsort
      s0 = a.argsort(axis: 0)
      s1 = a.argsort(axis: 1)
      s2 = a.argsort(axis: 2)
      sn = a.argsort(axis: nil)

      assert_kind_of(Cumo::Int32, s)
      assert_kind_of(Cumo::Int32, s0)
      assert_kind_of(Cumo::Int32, s1)
      assert_kind_of(Cumo::Int32, s2)
      assert_kind_of(Cumo::Int32, sn)
      assert_equal(3, s.ndim)
      assert_equal(3, s0.ndim)
      assert_equal(3, s1.ndim)
      assert_equal(3, s2.ndim)
      assert_equal([2, 3, 4], s.shape)
      assert_equal([2, 3, 4], s0.shape)
      assert_equal([2, 3, 4], s1.shape)
      assert_equal([2, 3, 4], s2.shape)
      assert_equal(Cumo::Int32[[[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]],
                               [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]]], s)
      assert_equal(Cumo::Int32[[[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                               [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]], s0)
      assert_equal(Cumo::Int32[[[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2]],
                               [[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2]]], s1)
      assert_equal(Cumo::Int32[[[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]],
                               [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]]], s2)
      assert_equal(Cumo::Int32.new(24).seq, sn)
    end

    types = [Cumo::SFloat, Cumo::DFloat]
    types.each do |dtype|
      a = dtype.new(5).rand - 0.5
      s = a.argsort

      assert_kind_of(Cumo::Int32, s)
      assert_equal(1, s.ndim)
      assert_equal([5], s.shape)
      assert_equal(a.sort_index, s)

      shapes = [[3, 2], [2, 3], [3, 3]]
      shapes.each do |shape|
        a = dtype.new(*shape).rand - 0.5
        s0 = a.argsort(0)
        s1 = a.argsort(1)
        sn = a.argsort(nil)

        ex0 = Cumo::Int32.cast(Array.new(shape[1]) { |j| a[true, j].sort_index }).transpose.dup
        ex1 = Cumo::Int32.cast(Array.new(shape[0]) { |i| a[i, true].sort_index })
        exn = a.flatten.sort_index

        assert_kind_of(Cumo::Int32, s0)
        assert_kind_of(Cumo::Int32, s1)
        assert_kind_of(Cumo::Int32, sn)
        assert_equal(2, s0.ndim)
        assert_equal(2, s1.ndim)
        assert_equal(1, sn.ndim)
        assert_equal(shape, s0.shape)
        assert_equal(shape, s1.shape)
        assert_equal([shape.reduce(:*)], sn.shape)
        assert_equal(ex0, s0)
        assert_equal(ex1, s1)
        assert_equal(exn, sn)
        assert_equal(ex0, a.argsort(-2))
        assert_equal(ex1, a.argsort(-1))
        assert_equal(ex1, a.argsort)
      end

      shapes = [[2, 3, 4], [3, 2, 2]]
      shapes.each do |shape|
        a = dtype.new(*shape).rand - 0.5
        ex0 = argsort_ref_3d(a, 0)
        ex1 = argsort_ref_3d(a, 1)
        ex2 = argsort_ref_3d(a, 2)

        assert_equal(ex0, a.argsort(0))
        assert_equal(ex1, a.argsort(1))
        assert_equal(ex2, a.argsort(2))
        assert_equal(ex0, a.argsort(-3))
        assert_equal(ex2, a.argsort)
        assert_equal(a.flatten.sort_index, a.argsort(nil))
      end
    end
  end

  # The expected places are numpy.searchsorted's for the same arrays.
  def test_searchsorted
    [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64, Cumo::UInt8, Cumo::UInt16, Cumo::UInt32, Cumo::UInt64,
     Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat].each do |dtype|
      a = dtype[1, 2, 2, 3, 5]
      v = dtype[0, 1, 2, 4, 5, 6]
      assert_kind_of(Cumo::Int64, a.searchsorted(v))
      assert_equal([0, 0, 1, 4, 4, 5], a.searchsorted(v).to_a, dtype.name)
      assert_equal([0, 1, 3, 4, 5, 5], a.searchsorted(v, side: "right").to_a, dtype.name)
      assert_equal([0, 1, 3, 4, 5, 5], a.searchsorted(v, side: :right).to_a, dtype.name)
    end
  end

  def test_searchsorted_puts_nan_after_every_number
    inf = Float::INFINITY
    nan = Float::NAN
    [Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat].each do |dtype|
      a = dtype[-inf, -1, 0, 1, inf, nan, nan]
      v = dtype[nan, inf, -inf, -0.0, 0.5]
      assert_equal([5, 4, 0, 2, 3], a.searchsorted(v).to_a, dtype.name)
      assert_equal([7, 5, 1, 3, 3], a.searchsorted(v, side: "right").to_a, dtype.name)
    end
  end

  def test_searchsorted_against_a_host_search
    rng = Random.new(5)
    [Cumo::Int32, Cumo::DFloat].each do |dtype|
      sorted = Array.new(1000) { rng.rand(-300..300) }.sort
      queries = Array.new(1500) { rng.rand(-320..320) }
      left = queries.map { |q| sorted.bsearch_index { |x| x >= q } || sorted.size }
      right = queries.map { |q| sorted.bsearch_index { |x| x > q } || sorted.size }
      assert_equal(left, dtype.cast(sorted).searchsorted(dtype.cast(queries)).to_a, dtype.name)
      assert_equal(right, dtype.cast(sorted).searchsorted(dtype.cast(queries), side: "right").to_a, dtype.name)
    end
  end

  def test_searchsorted_takes_the_shape_of_v
    a = Cumo::DFloat[1, 100, 2, 100, 3][(0..4).step(2)]
    assert_equal([[0, 1], [2, 3]], a.searchsorted(Cumo::DFloat[[0, 2], [3, 4]]).to_a)
    assert_equal([0, 2], a.searchsorted(Cumo::DFloat[0, 9, 3, 9][(0..3).step(2)]).to_a)
    r = a.searchsorted(2.5)
    assert_equal(2, r.to_i)
    assert_equal([], r.shape) unless Cumo.compatible_mode_enabled?
    assert_equal([0, 0], Cumo::DFloat[].searchsorted([1, 2]).to_a)
    assert_equal([0], a.searchsorted(Cumo::DFloat[]).shape)
  end

  def test_searchsorted_compares_in_the_common_type
    a = Cumo::Int32[1, 2, 3]
    assert_equal(2, a.searchsorted(2.5).to_i)
    assert_equal([2, 0], a.searchsorted([2.5, 0.5]).to_a)
    assert_equal([2, 0], a.searchsorted(Cumo::DFloat[2.5, 0.5]).to_a)
    assert_equal([0, 1], Cumo::UInt8[1, 200].searchsorted(Cumo::Int8[-1, 100]).to_a)
  end

  # Pairs where UPCAST answers a type that cannot hold both operands, and Ruby
  # numbers, which numpy places by their value rather than in self's type.
  def test_searchsorted_promotes_as_numpy_does
    assert_equal([1], Cumo::UInt32[1, 3_000_000_000].searchsorted(Cumo::Int32[5]).to_a)
    assert_equal([0, 2], Cumo::UInt64[1, 2, 2**63].searchsorted(Cumo::Int64[-1, 2**62]).to_a)
    assert_equal([2], Cumo::Int16[-5, 1].searchsorted(Cumo::UInt16[40_000]).to_a)
    assert_equal([1], Cumo::SFloat[16_777_216].searchsorted(Cumo::Int64[16_777_217]).to_a)
    assert_equal([0], Cumo::Int32[2049].searchsorted(Cumo::HFloat[2048], side: "right").to_a)
    assert_equal(0, Cumo::UInt8[1, 2, 3].searchsorted(-1).to_i)
    assert_equal(3, Cumo::Int32[1, 2, 3].searchsorted(2**40).to_i)
    assert_equal(4, Cumo::Int8[1, 2, 3, 100].searchsorted(200).to_i)
    assert_equal(2, Cumo::SFloat[1, 2, 3].searchsorted(2.0000001).to_i)
    assert_equal(1, Cumo::HFloat[2048, 2050].searchsorted(2049.0).to_i)
  end

  def test_searchsorted_takes_ranges_and_bits
    assert_equal([0, 0, 1, 2], Cumo::DFloat[1, 2].searchsorted(0..3).to_a)
    assert_equal(1, Cumo::Bit[0, 1, 1].searchsorted(1).to_i)
    assert_equal([1], Cumo::Bit[0, 1, 1].searchsorted([1]).to_a)
    assert_equal([0, 1], Cumo::Bit[0, 1, 1].searchsorted(Cumo::Bit[0, 1]).to_a)
  end

  def test_searchsorted_takes_only_an_integer_sorter
    a = Cumo::DFloat[3, 1, 2]
    assert_raise(TypeError) { a.searchsorted(2.5, sorter: [1.5, 2.2, 0.1]) }
    assert_raise(TypeError) { a.searchsorted(2.5, sorter: Cumo::DFloat[1, 2, 0]) }
    assert_raise(TypeError) { a.searchsorted(2.5, sorter: Cumo::Bit[1, 0, 1]) }
    assert_equal(2, a.searchsorted(2.5, sorter: Cumo::UInt8[1, 2, 0]).to_i)
  end

  def test_searchsorted_with_sorter
    a = Cumo::DFloat[3, 1, 2]
    assert_equal([2, 0, 3], a.searchsorted([2.5, 0, 9], sorter: a.argsort).to_a)
    assert_equal([1], a.searchsorted([1], side: "right", sorter: [1, 2, 0]).to_a)
    assert_raise(IndexError) { a.searchsorted(2.5, sorter: [1, 5, 0]) }
    assert_raise(IndexError) { a.searchsorted(2.5, sorter: [1, -1, 0]) }
    assert_raise(Cumo::NArray::ShapeError) { a.searchsorted(2.5, sorter: [1, 2]) }
  end

  def test_searchsorted_refuses
    assert_raise(ArgumentError) { Cumo::DFloat[1, 2].searchsorted(1, side: "middle") }
    assert_raise(Cumo::NArray::ShapeError) { Cumo::DFloat[[1, 2], [3, 4]].searchsorted(1) }
    assert_raise(TypeError) { Cumo::DComplex[1, 2].searchsorted(1) }
    assert_raise(TypeError) { Cumo::DFloat[1, 2].searchsorted(Complex(1, 1)) }
    assert_raise(TypeError) { Cumo::RObject[1, 2].searchsorted(1) }
  end

  def test_trace
    TYPES.each do |dtype|
      a = dtype.new(3, 3).seq + 1
      tr = a.trace
      assert_equal(15, tr)
    end
  end

  def test_dot
    TYPES.each do |dtype|
      # vector.dot(vector)
      a = dtype[1..3]
      b = dtype[2..4]
      assert_equal((1 * 2) + (2 * 3) + (3 * 4), a.dot(b))
      # matrix.dot(vector)
      a = dtype[1..6].reshape(3, 2)
      b = dtype[1..2]
      assert_equal(dtype[5, 11, 17], a.dot(b))
      # vector.dot(matrix)
      a = dtype[1..2]
      b = dtype[1..6].reshape(2, 3)
      assert_equal(dtype[9, 12, 15], a.dot(b))
      # matrix.dot(matrix)
      a = dtype[1..6].reshape(3, 2)
      b = dtype[1..6].reshape(2, 3)
      assert_equal(dtype[[9, 12, 15], [19, 26, 33], [29, 40, 51]], a.dot(b))
      assert_equal(dtype[[22, 28], [49, 64]], b.dot(a))
      a = dtype[1..12].reshape(2, 2, 3)
      b = dtype[1..3]
      assert_equal([2, 2], a.dot(b).shape, dtype.name)
      assert_equal(dtype[[14, 32], [50, 68]], a.dot(b))
      a = dtype[1..2]
      b = dtype[1..12].reshape(2, 2, 3)
      assert_equal([2, 3], a.dot(b).shape, dtype.name)
      assert_equal(dtype[[9, 12, 15], [27, 30, 33]], a.dot(b))
      a = dtype[1..3]
      b = dtype[1..6].reshape(1, 3, 2)
      assert_equal([1, 2], a.dot(b).shape, dtype.name)
      assert_equal(dtype[[22, 28]], a.dot(b))
      assert_equal([1, 1, 2], a.dot(b.reshape(1, 1, 3, 2)).shape, dtype.name)
      assert_equal(dtype[[[22, 28]]], a.dot(b.reshape(1, 1, 3, 2)))
      assert_equal([1, 2], b.transpose(0, 2, 1).dot(a).shape, dtype.name)
      assert_equal(dtype[[22, 28]], b.transpose(0, 2, 1).dot(a))
      # matrix.dot(matrix) with incorrect shape
      a = dtype[1..6].reshape(3, 2)
      b = dtype[1..9].reshape(3, 3)
      assert_raise(Cumo::NArray::ShapeError) { a.dot(b) }
    end

    # view
    a = Cumo::DFloat[[1, 2], [3, 4]]
    b = a.transpose.dot(a)
    assert_equal(Cumo::DFloat[[10, 14], [14, 20]], b)
  end

  def test_dot_does_not_stretch_a_length_of_one
    [*TYPES, Cumo::RObject].each do |dtype|
      [
        [[3], [1]],
        [[1], [3]],
        [[2, 3], [1]],
        [[2, 1], [3]],
        [[3], [1, 2]],
        [[1], [3, 2]],
        [[2, 3], [1, 2]],
        [[2, 1], [3, 2]],
        [[3, 2, 3], [3, 1, 2]],
        [[2, 2, 1], [2, 3, 2]],
        [[], [3]],
        [[], [3, 2]],
        [[0], [1]],
        [[2, 1], [0, 2]]
      ].each do |shapes|
        a, b = shapes.map { |shape| dtype.ones(*shape) }
        assert_raise(Cumo::NArray::ShapeError, "#{dtype} #{shapes}") { a.dot(b) }
      end
      assert_raise(Cumo::NArray::ShapeError, dtype.name) { dtype.ones(3).dot(1) }
      assert_raise(Cumo::NArray::ShapeError, dtype.name) { dtype.ones(3).dot(dtype.cast(1)) }
      assert_raise(Cumo::NArray::ShapeError, dtype.name) { dtype.ones(3).dot([1]) }
      assert_raise(Cumo::NArray::ShapeError, dtype.name) { dtype.ones(3).dot(Cumo::DFloat.ones(1)) }
      assert_equal(2, dtype.ones(1).dot(2), dtype.name)
      assert_equal(3, dtype.ones(3).inner(dtype.ones(1)), dtype.name)

      # the axes that stack matrices still broadcast
      assert_equal([4, 2, 2], dtype.ones(1, 2, 3).dot(dtype.ones(4, 3, 2)).shape, dtype.name)
      assert_equal([2, 2], dtype.ones(2, 1).dot(dtype.ones(1, 2)).shape, dtype.name)
    end
  end

  def test_dot_treats_a_zero_dimensional_receiver_as_a_length_of_one
    [*TYPES, Cumo::RObject].each do |dtype|
      a = dtype.cast(2)
      [3, [3], dtype[3], dtype.cast(3)].each { |b| assert_equal(6, a.dot(b), -> { "#{dtype} #{b.inspect}" }) }
      [[[3, 4]], dtype[[3, 4]]].each { |b| assert_equal([6, 8], a.dot(b).to_a, -> { "#{dtype} #{b.inspect}" }) }
      assert_raise(Cumo::NArray::ShapeError, dtype.name) { a.dot([3, 4]) }
    end
    assert_equal(6.5, Float(Cumo::Int32.cast(2).dot(3.25)))

    a = Cumo::DFloat.cast(2).inplace!
    assert_equal(6, a.dot(3))
    assert_equal([2, true], [Float(a), a.inplace?])
  end

  def test_dot_of_robject_with_an_object_that_is_not_a_number
    b = Object.new
    def b.coerce(other) = [other, 3]
    [Cumo::RObject[2], Cumo::RObject.cast(2)].each { |a| assert_equal(6, a.dot(b)) }
    assert_equal([6, 12], Cumo::RObject[[2], [4]].dot(b).to_a)

    left = Object.new
    def left.*(_other) = 1
    right = Object.new
    def right.*(_other) = 2
    [[[right]], Cumo::RObject[[right]]].each { |m| assert_equal([1], Cumo::RObject.cast(left).dot(m).to_a) }
    e = assert_raise(Cumo::NArray::ShapeError) { Cumo::RObject[2, 4].dot(b) }
    assert_equal("shape1[0](=2) != shape2[0](=1)", e.message)
  end

  def test_dot_checks_the_shape_it_computes_with
    a = Cumo::Int32[1, 2, 3]
    b = Cumo::DFloat.cast(1)
    b.define_singleton_method(:[]) do |*args|
      a.reshape!(3, 1)
      super(*args)
    end
    assert_raise(Cumo::NArray::ShapeError) { a.dot(b) }
  end

  def test_dot_of_zero_dimensions_with_inplace_flag
    [[true, false], [false, true]].each do |flags|
      a, b = [2, 3].zip(flags).map { |v, flag| flag ? Cumo::DFloat.cast(v).inplace! : Cumo::DFloat.cast(v) }
      c = a.dot(b)
      assert_equal([Cumo::DFloat, [], 6.0], [c.class, c.shape, Float(c)], flags)
      assert_equal([[2.0, 3.0], flags], [[a, b].map { |v| Float(v) }, [a, b].map(&:inplace?)], flags)
    end
  end

  def test_dot_between_types
    a = Cumo::Int32[1, 2, 3]
    b = Cumo::DFloat[[4], [5], [6]]
    assert_equal(Cumo::DFloat[32], a.dot(b))
    assert_equal(Cumo::DFloat[32], Cumo::DFloat[1, 2, 3].dot(Cumo::Int32[[4], [5], [6]]))
  end

  def test_dot_of_bit_with_another_type
    [*TYPES, Cumo::RObject].each do |dtype|
      c = Cumo::Bit.cast(1).dot(dtype.cast(3))
      assert_equal([dtype, [], [3]], [c.class, c.shape, c.to_a])
      assert_equal(0, Cumo::Bit.cast(0).dot(dtype.cast(3)), dtype.name)
      assert_equal(5, Cumo::Bit[1, 0, 1].dot(dtype[2, 7, 3]), dtype.name)
      assert_equal([2, 7], Cumo::Bit.cast(1).dot(dtype[[2, 7]]).to_a, dtype.name)
      c = Cumo::Bit[[1, 0, 1], [0, 1, 1]].dot(dtype[[1, 2], [3, 4], [5, 6]])
      assert_equal([dtype, [[6, 8], [8, 10]]], [c.class, c.to_a])
    end
  end

  def test_dot_of_bit_with_numbers
    { 3 => Cumo::Int32, -2**31 => Cumo::Int32, 2**31 => Cumo::Int64, 2.5 => Cumo::DFloat, 2i => Cumo::DComplex }.each do |v, dtype|
      assert_equal(v, Cumo::Bit.cast(1).dot(v))
      c = Cumo::Bit[[1], [0]].dot(v)
      assert_equal([dtype, [v, 0]], [c.class, c.to_a])
    end
    c = Cumo::Bit[[1, 0], [1, 1]].dot([3, 4])
    assert_equal([Cumo::Int32, [3, 7]], [c.class, c.to_a])
    c = Cumo::Bit[[1, 0], [1, 1]].dot([1.5, 2])
    assert_equal([Cumo::DFloat, [1.5, 3.5]], [c.class, c.to_a])
    assert_raise(Cumo::NArray::ShapeError) { Cumo::Bit[1, 0].dot([1, 2, 3]) }
  end

  def test_dot_of_bit_with_inplace_flag
    a = Cumo::Bit.cast(1).inplace!
    b = Cumo::DFloat.cast(3).inplace!
    c = a.dot(b)
    assert_equal([true, true, false], [a, b, c].map(&:inplace?))
    c.store(5)
    assert_equal([[1], [3.0]], [a.to_a, b.to_a])
  end

  def test_dot_of_bit_with_a_subclass
    [Cumo::Int32, Cumo::DFloat].each do |dtype|
      klass = Class.new(dtype)
      b = klass.new(2).store([3, 4])
      assert_equal(3, Cumo::Bit[1, 0].dot(b))
      assert_equal([3, 7], Cumo::Bit[[1, 0], [1, 1]].dot(b).to_a)
      assert_equal(5, Cumo::Bit.cast(1).dot(klass.new.store(5)))
      assert_equal(3, Class.new(Cumo::Bit).new(2).store([1, 0]).dot(dtype[3, 4]))
    end
  end

  def test_dot_of_zero_dimensional_bit_is_a_product
    # A sum that starts from zero would lose the sign.
    assert_equal(-Float::INFINITY, 1 / Float(Cumo::Bit.cast(0).dot(Cumo::DFloat.cast(-1))))
  end

  def test_dot_of_two_bits_is_not_defined
    [Cumo::Bit[1, 0], [true, false]].each { |b| assert_raise(NoMethodError) { Cumo::Bit[1, 0].dot(b) } }
    assert_raise(NoMethodError) { Cumo::Bit.cast(1).dot(Cumo::Bit.cast(1)) }
  end

  def test_inner
    TYPES.each do |dtype|
      a = dtype[1, 2, 3]
      b = dtype[4, 5, 6]
      assert_equal(32, a.inner(b))
    end
  end

  def test_inner_of_zero_dimensional_arrays
    [*TYPES, Cumo::RObject].each do |dtype|
      c = dtype.cast(3).inner(dtype.cast(4))
      assert_equal([dtype, [], dtype.cast(12)], [c.class, c.shape, c])
    end

    a = Cumo::Int32.cast(3)
    b = Cumo::Int32.cast(4)
    assert_equal(12, a.inplace.inner(b.inplace))
    assert_equal([3, 4], [a, b])
    c = a.inner(Cumo::DFloat.cast(2.5))
    assert_equal([Cumo::DFloat, 7.5], [c.class, c])
    assert_equal(33, a.inner(Cumo::Int32[5, 6]))
    assert_raise(Cumo::NArray::DimensionError) { a.inner(a, axis: 1) }
  end

  def test_outer
    TYPES.each do |dtype|
      a = dtype[1, 2]
      b = dtype[3, 4]
      assert_equal(dtype[[3, 4], [6, 8]], a.outer(b))
      assert_equal(dtype[[3, 6], [4, 8]], b.outer(a, axis: 0))
      assert_raise(ArgumentError) { a.outer(b, axis: 1) }
    end
  end

  def test_outer_with_an_axis_and_fewer_axes_than_the_other
    a = Cumo::Int32.new(2, 3).seq(1)
    b = Cumo::Int32.new(4, 5, 3).seq(1)
    want = a[true, :new, true] * b[true, :new, true, true]
    [-2, 1].each { |axis| assert_equal(want, a.outer(b, axis: axis), axis) }

    b = Cumo::Int32.new(4, 2, 5).seq(1)
    want = a[true, true, :new] * b[true, true, :new, true]
    [-1, 2].each { |axis| assert_equal(want, a.outer(b, axis: axis), axis) }
    [-3, 0].each { |axis| assert_raise(ArgumentError.new("axis=#{axis} is out of range")) { a.outer(b, axis: axis) } }
    assert_raise(ArgumentError.new("axis=3 is invalid")) { a.outer(b, axis: 3) }

    assert_equal([[[[3, 4], [6, 8]]]], Cumo::Int32[1, 2].outer(Cumo::Int32[[[3, 4]]], axis: -1).to_a)
  end

  def test_outer_of_bit_with_another_type
    [*TYPES, Cumo::RObject].each do |dtype|
      c = Cumo::Bit[1, 0, 1].outer(dtype[2, 3])
      assert_equal([dtype, [[2, 3], [0, 0], [2, 3]]], [c.class, c.to_a])
      c = Cumo::Bit[[1, 0], [1, 1]].outer(dtype[[2, 3], [4, 5]], axis: 0)
      assert_equal([dtype, [[[2, 0], [4, 0]], [[2, 3], [4, 5]]]], [c.class, c.to_a])
      assert_equal([[3], [0]], Cumo::Bit[1, 0].outer(dtype.cast(3)).to_a, dtype.name)
    end

    c = Cumo::Bit[1, 0].outer([2.5, 3])
    assert_equal([Cumo::DFloat, [[2.5, 3], [0, 0]]], [c.class, c.to_a])
    assert_equal([[2, 3], [0, 0]], Cumo::Bit[1, 0].outer(Class.new(Cumo::Int32).new(2).store([2, 3])).to_a)
    assert_equal([[2, 3], [0, 0]], Class.new(Cumo::Bit).new(2).store([1, 0]).outer(Cumo::Int32[2, 3]).to_a)
    assert_raise(NoMethodError) { Cumo::Bit[1, 0].outer(Cumo::Bit[1, 1]) }
  end

  def test_percentile
    TYPES.each do |dtype|
      next if [Cumo::DComplex, Cumo::SComplex, Cumo::RObject].include?(dtype)

      a = dtype[[1, 2, 3], [5, 7, 11]]
      assert_in_delta(a.percentile(0), 1.0, 1e-14)
      assert_in_delta(a.percentile(50), 4.0, 1e-14)
      assert_in_delta(a.percentile(90), 9.0, 1e-14)
      assert_in_delta(a.percentile(100), 11.0, 1e-14)
      assert_equal(dtype[1, 2, 3],        a.percentile(0, axis: 0))
      assert_equal(dtype[5, 7, 11],       a.percentile(100, axis: 0))
      assert_equal(dtype[1, 5],           a.percentile(0, axis: 1))
      assert_equal(dtype[2, 7],           a.percentile(50, axis: 1))
      assert_equal(dtype[3, 11],          a.percentile(100, axis: 1))
      if [Cumo::DFloat, Cumo::SFloat, Cumo::HFloat, Cumo::BFloat].include?(dtype)
        assert_equal(dtype[3, 4.5, 7],      a.percentile(50, axis: 0))
        assert_equal(dtype[4.6, 6.5, 10.2], a.percentile(90, axis: 0))
        assert_equal(dtype[2.8, 10.2],      a.percentile(90, axis: 1))
      else
        assert_equal(Cumo::DFloat[3, 4.5, 7],      a.percentile(50, axis: 0))
        assert_equal(Cumo::DFloat[4.6, 6.5, 10.2], a.percentile(90, axis: 0))
        assert_equal(Cumo::DFloat[2.8, 10.2],      a.percentile(90, axis: 1))
      end
    end
  end

  def test_percentile_of_a_zero_dimensional_array
    [Cumo::DFloat, Cumo::SFloat, Cumo::Int32, Cumo::UInt8].each do |dtype|
      a = dtype.cast(5)
      [a, a.inplace, dtype[1, 5][1]].product([0, 33.3, 100]) do |x, q|
        b = x.percentile(q)
        assert_equal([dtype, [], [5]], [b.class, b.shape, b.to_a])
        b.store(7)
        assert_equal([5], x.to_a)
      end
      assert_raise(Cumo::NArray::DimensionError) { a.percentile(50, axis: 0) }
    end
  end

  def test_percentile_with_inplace_flag
    [Cumo::Int32, Cumo::DFloat].each do |type|
      a = type[[4, 1, 3], [2, 9, 5]]
      [nil, 0, 1].each do |axis|
        assert_equal(a.percentile(30, axis: axis), a.inplace.percentile(30, axis: axis), [type, axis])
        assert_equal([[4, 1, 3], [2, 9, 5]], a.to_a, [type, axis])
      end
    end
  end

  def test_percentile_of_integers_further_apart_than_their_type_holds
    [
      [Cumo::Int8, -128, 127],
      [Cumo::Int16, -20_000, 20_000],
      [Cumo::Int32, -2**31, 2**31 - 1],
      [Cumo::Int64, -2**63, 2**63 - 1],
      [Cumo::Int64, 2**53 - 3, 2**53 + 1],
      [Cumo::UInt8, 0, 255]
    ].each do |dtype, low, high|
      a = dtype[low, high]
      [25, 50, 75].each do |q|
        # what Ruby's Integer and Float arithmetic answers
        expected = low + (q / 100.0 * (high - low))
        assert_equal(expected, Float(a.percentile(q)), "#{dtype.name} at #{q}")
      end
      b = dtype[[low, 5], [high, 7]]
      by_axis = b.percentile(50, axis: 0)
      assert_instance_of(Cumo::DFloat, by_axis)
      assert_equal([low + (0.5 * (high - low)), 6.0], by_axis.to_a, dtype.name)
      assert_instance_of(Cumo::DFloat, b.percentile(0, axis: 0))
      assert_instance_of(dtype, b.percentile(100, axis: 0))
    end

    subclass = Class.new(Cumo::Int16)
    a = subclass.new(2).store([-20_000, 20_000])
    assert_instance_of(subclass, a.sort)
    assert_equal(0.0, Float(a.percentile(50)))
  end

  def test_kron
    TYPES.each do |dtype|
      a = dtype[1, 10, 100]
      assert_equal(dtype[5, 6, 7, 50, 60, 70, 500, 600, 700], a.kron(dtype[5, 6, 7]))
      assert_equal(dtype[[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]],
                   dtype.eye(2).kron(dtype.ones(2, 2)))
    end
  end

  def test_kron_of_bit_with_another_type
    [*TYPES, Cumo::RObject].each do |dtype|
      c = Cumo::Bit[1, 0, 1].kron(dtype[2, 3])
      assert_equal([dtype, [2, 3, 0, 0, 2, 3]], [c.class, c.to_a])
      c = Cumo::Bit[[1, 0], [1, 1]].kron(dtype[[2, 3]])
      assert_equal([dtype, [[2, 3, 0, 0], [2, 3, 2, 3]]], [c.class, c.to_a])
    end

    c = Cumo::Bit[1, 0].kron([2.5, 3])
    assert_equal([Cumo::DFloat, [2.5, 3, 0, 0]], [c.class, c.to_a])
    assert_equal([2, 3, 0, 0], Cumo::Bit[1, 0].kron(Class.new(Cumo::Int32).new(2).store([2, 3])).to_a)
    assert_equal([2, 3, 0, 0], Class.new(Cumo::Bit).new(2).store([1, 0]).kron(Cumo::Int32[2, 3]).to_a)
    assert_raise(NoMethodError) { Cumo::Bit[1, 0].kron(Cumo::Bit[1, 1]) }
  end

  def test_kron_of_an_empty_array
    [*TYPES, Cumo::RObject].each do |dtype|
      [[[0], [2], [0]],
       [[0], [0], [0]],
       [[], [0], [0]],
       [[0, 2], [3], [0, 6]],
       [[0, 2], [3, 0], [0, 0]],
       [[2, 0, 1], [2, 2], [2, 0, 2]]].each do |a, b, expected|
        [[a, b], [b, a]].each do |x, y|
          c = dtype.new(*x).store(1).kron(dtype.new(*y).store(1))
          assert_equal([dtype, expected], [c.class, c.shape], "#{x} #{y}")
        end
      end
      assert_equal(dtype, Cumo::Bit.new(0).kron(dtype[1]).class)
    end
    assert_equal(Cumo::DFloat, Cumo::Int32.new(0).kron([1.5]).class)
  end

  def test_kron_of_zero_dimensional_arrays
    orig = Cumo.compatible_mode_enabled?
    %i[disable_compatible_mode enable_compatible_mode].each do |mode|
      Cumo.public_send(mode)
      [*TYPES, Cumo::RObject].each do |dtype|
        a, b = [5, 3].map { |x| dtype.new.fill(x) }
        [a.kron(b), a.inplace.kron(b), a.kron(b.inplace)].each do |c|
          assert_equal([dtype, [], [15]], [c.class, c.shape, c.to_a], mode)
        end
        assert_equal([[5], [3]], [a.to_a, b.to_a])
        c = Cumo::Bit.new.fill(1).kron(b)
        assert_equal([dtype, [3]], [c.class, c.to_a])
      end
      c = Cumo::Int32.new.fill(5).kron(2.5)
      assert_equal([Cumo::DFloat, [12.5]], [c.class, c.to_a])
    end
  ensure
    orig ? Cumo.enable_compatible_mode : Cumo.disable_compatible_mode
  end

  def test_outer_and_kron_of_bit_with_inplace_flag
    %i[outer kron].each do |name|
      a = Cumo::Bit[1].inplace!
      b = Cumo::Int32[2, 3].inplace!
      c = a.public_send(name, b)
      assert_equal([2, 3], c.flatten.to_a, name)
      assert_equal([true, true, false], [a, b, c].map(&:inplace?), name)
      c.store(5)
      assert_equal([[1], [2, 3]], [a.to_a, b.to_a], name)
    end
  end

  def test_rad2deg
    FLOAT_TYPES.each do |dtype|
      a = dtype[Math::PI / 2, Math::PI / 4]
      na = a.rad2deg
      if [Cumo::DComplex, Cumo::SComplex].include?(dtype)
        assert_in_delta(90, na[0].real, 1e-6)
        assert_in_delta(0, na[0].imag, 1e-6)
        assert_in_delta(45, na[1].real, 1e-6)
        assert_in_delta(0, na[1].imag, 1e-6)
      else
        assert_in_delta(90, na[0], 1e-6)
        assert_in_delta(45, na[1], 1e-6)
      end
    end
  end

  def test_deg2rad
    FLOAT_TYPES.each do |dtype|
      a = dtype[90, 45]
      na = a.deg2rad
      if [Cumo::DComplex, Cumo::SComplex].include?(dtype)
        assert_in_delta(Math::PI / 2, na[0].real, 1e-6)
        assert_in_delta(0, na[0].imag, 1e-6)
        assert_in_delta(Math::PI / 4, na[1].real, 1e-6)
        assert_in_delta(0, na[1].imag, 1e-6)
      else
        assert_in_delta(Math::PI / 2, na[0], 1e-6)
        assert_in_delta(Math::PI / 4, na[1], 1e-6)
      end
    end
  end

  def test_cov
    TYPES.each do |dtype|
      a = dtype[1, 2, 3]
      if [Cumo::DComplex, Cumo::SComplex].include?(dtype)
        assert_equal(1.0 + 0.0i, a.cov)
      else
        assert_in_delta(1.0, a.cov.extract_cpu)
      end

      a = dtype[[1, 2], [3, 4]]
      assert_equal(Cumo::DFloat[[0.5, 0.5], [0.5, 0.5]], a.cov)
    end

    # xy
    x = Cumo::DFloat[[3, 2, 7], [4, 2, 3]]
    y = Cumo::DFloat[6, 5, 4]
    z = Cumo::NArray.vstack([x, y])
    assert_equal(z.cov, x.cov(y))
    x = Cumo::DFloat[[1, 2, 3]]
    y = Cumo::DComplex[[1i, 2i, 3i]]
    assert_equal(Cumo::DComplex[[1, -1i], [1i, 1]], x.cov(y))
    # ddof
    x = Cumo::DFloat[[3, 1, 2], [2, 5, 8]]
    assert_equal(Cumo::DFloat[[1, -1.5], [-1.5, 9]], x.cov(ddof: 1))
    assert_equal(Cumo::DFloat[[2.fdiv(3), -1], [-1, 6]], x.cov(ddof: 0))
    # fweights
    fw = Cumo::Int32[1, 4, 2]
    c = x.cov(fweights: fw)
    error = (Cumo::DFloat[[0.6190476, -0.2857143], [-0.2857143, 4.2857143]] - c).abs.max.extract_cpu
    assert_operator(error, :<, 1e-6)
    # aweights
    aw = Cumo::DFloat[2, 0.5, 0.25]
    c = x.cov(aweights: aw)
    error = (Cumo::DFloat[[1.4230769, -2.6538461], [-2.6538461, 8.6538461]] - c).abs.max.extract_cpu
    assert_operator(error, :<, 1e-6)
    # fweights and aweights
    c = x.cov(fweights: fw, aweights: aw)
    error = (Cumo::DFloat[[1.1900826, -1.7851240], [-1.7851240, 5.3553719]] - c).abs.max.extract_cpu
    assert_operator(error, :<, 1e-6)
    # weights given as a Ruby Array
    assert_equal(x.cov(fweights: fw), x.cov(fweights: [1, 4, 2]))
    assert_equal(x.cov(aweights: aw), x.cov(aweights: [2, 0.5, 0.25]))
  end

  def test_cov_integer_data_and_weights
    x = Cumo::Int32[[1, -1, 0, 0], [-1, 1, 0, 0]]
    c = x.cov(fweights: Cumo::Int32[1, 1, 1, 1])
    assert_equal(Cumo::DFloat, c.class)
    assert_equal([[2.fdiv(3), -2.fdiv(3)], [-2.fdiv(3), 2.fdiv(3)]], c.to_a)

    xi = Cumo::Int32[[3, -1, 2, 0], [-2, 5, 8, 1]]
    xf = Cumo::DFloat.cast(xi)
    fw = Cumo::Int32[1, 4, 2, 1]
    aw = Cumo::Int32[2, 1, 3, 1]
    [{ fweights: fw }, { aweights: aw }, { fweights: fw, aweights: aw }].each do |weights|
      [0, 1].each do |ddof|
        want = xf.cov(ddof: ddof, **weights.transform_values { |v| Cumo::DFloat.cast(v) })
        [xi, xf].each do |data|
          c = data.cov(ddof: ddof, **weights)
          label = "#{data.class} #{weights.keys} ddof: #{ddof}"
          assert_equal(Cumo::DFloat, c.class, label)
          assert_operator((want - c).abs.max.extract_cpu, :<, 1e-12, label)
        end
      end
    end
    assert_in_delta(53.fdiv(22), Cumo::DFloat[[1, 2, 4]].cov(aweights: Cumo::Int32[1, 2, 3]).to_a[0][0], 1e-12)
    # squaring the weights in their own class would wrap them to zero
    assert_in_delta(0.5, Cumo::DFloat[[0, 1]].cov(aweights: Cumo::UInt8[16, 16]).to_a[0][0], 1e-12)
    # object weights keep their exact arithmetic
    assert_equal([[Rational(1, 2)]], Cumo::RObject[[0r, 1r]].cov(aweights: Cumo::RObject[1r, 2r]).to_a)

    x = Cumo::SFloat[[3, -1, 2, 0]]
    c = x.cov(fweights: fw, aweights: aw)
    assert_equal(Cumo::SFloat, c.class)
    want = Cumo::DFloat.cast(x).cov(fweights: Cumo::DFloat.cast(fw), aweights: Cumo::DFloat.cast(aw))
    assert_in_delta(want.to_a[0][0], c.to_a[0][0], 1e-5)
  end

  def test_cov_of_complex_elements_in_robject
    z = Cumo::DComplex[[1 + 2i, 3, 1i], [2, -1i, 4 + 1i]]
    w = Cumo::Int32[1, 2, 1]
    a = Cumo::RObject.cast(z)
    [[z.cov, a.cov], [z.cov(aweights: w), a.cov(aweights: w)], [z.cov(aweights: w), z.cov(aweights: Cumo::RObject[1r, 2r, 1r])]].each do |expected, c|
      assert_kind_of(Cumo::RObject, c)
      assert_equal([2, 2], c.shape)
      assert_in_delta(0, Float((Cumo::DComplex.cast(c) - expected).abs.max), 1e-12)
    end
  end

  def test_cov_of_one_dimension_with_weights
    f = [1, 2, 1]
    a = [2, 0.5, 1]
    [Cumo::HFloat, Cumo::SFloat, Cumo::DFloat, Cumo::DComplex].each do |type|
      x = type[1, 2, 4]
      [{ fweights: f }, { aweights: a }, { fweights: f, aweights: a }, { fweights: f, ddof: 0 }].each do |opts|
        c = x.cov(**opts)
        expected = x.reshape(1, 3).cov(**opts)
        unless Cumo.compatible_mode_enabled?
          assert_equal([expected.class, []], [c.class, c.shape], [type, opts])
          c = c.extract_cpu
        end
        assert_in_delta(expected.to_a[0][0].real, c.real, 1e-3, [type, opts])
      end
    end
    assert_in_delta(2.fdiv(3), Float(Cumo::DFloat[1, 2, 3].cov(fweights: f)), 1e-12)
    assert_in_delta(0.8, Float(Cumo::DFloat[1, 2, 3].cov(aweights: f)), 1e-12)
  end

  def test_cov_of_one_dimension_with_weights_of_wrong_size
    %i[fweights aweights].each do |key|
      [[1, 2], [1, 2, 1, 1]].each do |w|
        assert_raise(ArgumentError.new("#{key} size is wrong")) { Cumo::DFloat[1, 2, 4].cov(key => w) }
      end
    end
  end

  def test_cov_with_inplace_data
    [[1, 2, 4], [[1, 2, 4], [3, 1, 1]]].each do |data|
      [{}, { fweights: [1, 2, 1] }, { aweights: [2, 0.5, 1] }].each do |opts|
        x = Cumo::DFloat[*data]
        want = x.cov(**opts)
        x.inplace!
        assert_equal(want, x.cov(**opts), [data, opts])
        assert_equal([data, true], [x.to_a, x.inplace?], [data, opts])
      end
    end
  end

  def test_cov_with_inplace_weights
    x = Cumo::DFloat[1, 2, 4]
    { fweights: [1, 2, 1], aweights: [2, 0.5, 1] }.each do |key, values|
      w = Cumo::DFloat[*values]
      want = x.cov(key => w)
      w.inplace!
      assert_equal(want, x.cov(key => w), key)
      assert_equal([values, true], [w.to_a, w.inplace?], key)
    end
    w = Cumo::DFloat[1.5, 2, 1].inplace!
    assert_raise(ArgumentError.new("fweights must be integer")) { x.cov(fweights: w) }
    assert_equal([1.5, 2, 1], w.to_a)
  end

  def test_cov_with_bit_weights
    [Cumo::SFloat[1, 2, 4], Cumo::DFloat[[1, 2, 4], [3, 1, 1]]].each do |x|
      %i[fweights aweights].each do |key|
        want = x.cov(key => Cumo::Int32[1, 0, 1])
        [Cumo::Bit[1, 0, 1], [true, false, true]].each do |w|
          c = x.cov(key => w)
          assert_equal([want.class, want], [c.class, c], [key, w])
        end
      end
    end
  end

  def test_cov_of_zero_dimension
    [Cumo::Int32, Cumo::HFloat, Cumo::DFloat].each do |type|
      x = type.cast(3)
      [{ ddof: 0 }, { fweights: [2] }].each do |opts|
        c = x.cov(**opts)
        assert_equal(type[3].cov(**opts).class, c.class, [type, opts])
        assert_equal(0.0, Float(c), [type, opts])
      end
      c = nil
      _, warning = capture_output { c = x.cov }
      assert_true(Float(c).nan?, type)
      assert_equal("Degrees of freedom <= 0 for slice\n", warning, type)
    end
  end

  def test_cov_product_of_narrow_weights
    data = [[0, 1, 3], [2, 5, 4]]
    weights = {
      Cumo::Int8 => 16,
      Cumo::UInt8 => 16,
      Cumo::Int32 => 65_536,
      Cumo::HFloat => 300,
      Cumo::BFloat => 129,
      Cumo::SFloat => 4097
    }
    results = {
      Cumo::Int32 => Cumo::DFloat,
      Cumo::HFloat => Cumo::HFloat,
      Cumo::BFloat => Cumo::BFloat,
      Cumo::SFloat => Cumo::SFloat,
      Cumo::DFloat => Cumo::DFloat,
      Cumo::SComplex => Cumo::SComplex
    }
    eps = { Cumo::HFloat => 0.005, Cumo::BFloat => 0.05, Cumo::SFloat => 1e-5, Cumo::DFloat => 1e-12, Cumo::SComplex => 1e-5 }
    weights.each do |wtype, n|
      wide = Cumo::DFloat[n, n, 1]
      [0, 1].each do |ddof|
        want = Cumo::DFloat[*data].cov(ddof: ddof, fweights: wide, aweights: wide)
        results.each do |dtype, result|
          c = dtype[*data].cov(ddof: ddof, fweights: wtype[n, n, 1], aweights: wtype[n, n, 1])
          label = "#{dtype} #{wtype} ddof: #{ddof}"
          expected = result.upcast(wtype)
          assert_equal(expected, c.class, label)
          assert_operator(Float((want - c).abs.max(nan: true)), :<, eps[expected], label)
        end
      end
    end
  end

  def test_cov_sum_of_narrow_weights
    { Cumo::BFloat => 256, Cumo::HFloat => 2048, Cumo::SFloat => 2**24 }.each do |wtype, n|
      x = Cumo::DFloat[[0, n]]
      assert_in_delta(n.pow(3).fdiv((n + 1)**2), x.cov(ddof: 0, fweights: wtype[n, 1]).to_a[0][0], 1e-9, wtype)
      assert_in_delta(0.5, Cumo::DFloat[[0, 1]].cov(aweights: wtype[n, 1]).to_a[0][0], 1e-6, wtype)
    end
    assert_in_delta(0.5, Cumo::DFloat[[0, 1]].cov(aweights: Cumo::SFloat[0.3, 1e-9]).to_a[0][0], 1e-6)

    a, b = [4097, 2048].map { |v| v**2 }
    c = Cumo::DFloat[[0, 1]].cov(ddof: 0, fweights: Cumo::Int32[4097, 2048], aweights: Cumo::SFloat[4097, 2048])
    assert_in_delta((a * b).fdiv((a + b)**2), c.to_a[0][0], 1e-12)
  end

  def test_cov_of_half_precision_past_its_range
    [Cumo::HFloat, Cumo::BFloat].each do |dtype|
      # the sum of the squares, then the divisor, does not fit in HFloat
      [[Cumo::DFloat[[0, 16] * 1000], 64], [Cumo::DFloat[[0, 1] * 40_000], 0.25]].each do |x, want|
        c = dtype.cast(x).cov(ddof: 0)
        assert_equal(dtype, c.class)
        assert_equal([[want]], c.to_a, dtype)
      end
    end
    # the means 2049 and 257 and the weight 289 do not fit in the type
    assert_equal([[1.0]], Cumo::HFloat[[2048, 2050]].cov(ddof: 0, fweights: [1, 1]).to_a)
    assert_equal([[1.0]], Cumo::BFloat[[256, 258]].cov(ddof: 0).to_a)
    w = Cumo::BFloat[17, 1]
    assert_equal([[225.0]], Cumo::BFloat[[0, 256]].cov(ddof: 0, fweights: w, aweights: w).to_a)
  end

  def test_cov_of_one_dimensional_half_precision
    orig = Cumo.compatible_mode_enabled?
    x = Cumo::HFloat[0, 65]
    Cumo.disable_compatible_mode
    assert_equal([Cumo::HFloat, 2112.0], [x.cov.class, x.cov.extract_cpu])
    Cumo.enable_compatible_mode
    assert_equal([Float, 2112.0], [x.cov.class, x.cov])
  ensure
    orig ? Cumo.enable_compatible_mode : Cumo.disable_compatible_mode
  end

  def test_cov_of_objects_keeps_rational
    x = Cumo::RObject[[0r, 1r]]
    narrow = Cumo::UInt8[16, 1]
    int = Cumo::Int32[1, 2]
    ratio = Cumo::RObject[1r, 1r]
    [
      [Rational(256, 257**2), 0, narrow, narrow],
      [Rational(1, 2), 1, ratio, int],
      [Rational(1, 3), 1, int, ratio],
      [Rational(1, 4), 0, nil, Class.new(Cumo::RObject).new(2).store([1r, 1r])]
    ].each do |want, ddof, fw, aw|
      v = x.cov(ddof: ddof, fweights: fw, aweights: aw).to_a[0][0]
      assert_instance_of(Rational, v)
      assert_equal(want, v)
    end
  end

  def test_cov_with_a_ruby_array
    [Cumo::DFloat, Cumo::SFloat, Cumo::Int32].each do |dtype|
      x = dtype[4, 5, 6]
      [Cumo::DFloat[7.5, 9, 8], Cumo::DFloat[[7.5, 9, 8], [1, 2, 4]], Cumo::Int32[7, 9, 8]].each do |y|
        want = x.cov(y)
        got = x.cov(y.to_a)
        assert_equal(want, got, dtype)
        assert_equal(want.class, got.class, dtype)
      end
      assert_raise(Cumo::NArray::ShapeError) { x.cov([7, 9]) }
      assert_raise(Cumo::NArray::ShapeError.new("y.ndim must be <= 2")) { x.cov([[[7, 9, 8]]]) }
    end
  end

  def test_cov_of_signed_and_unsigned_integers
    { Cumo::UInt16 => 2**15, Cumo::UInt32 => 2**31, Cumo::UInt64 => 2**63 }.each do |unsigned, large|
      [Cumo::Int8, Cumo::Int16, Cumo::Int32, Cumo::Int64].each do |signed|
        x = unsigned[0, large]
        y = signed[0, 1]
        [x.cov(y), y.cov(x).rot90(2)].each do |c|
          assert_instance_of(Cumo::DFloat, c)
          assert_equal([[large**2 / 2, large / 2], [large / 2, 0.5]], c.to_a, [unsigned, signed].inspect)
        end
      end
    end
  end

  def test_cov_of_a_narrow_float_and_integers_past_its_precision
    y = Cumo::Int32[2**24, 2**24 + 1]
    [Cumo::BFloat, Cumo::HFloat, Cumo::SFloat, Cumo::SComplex].each do |dtype|
      x = dtype[0, 1]
      { float_first: x.cov(y), integer_first: y.cov(x), array: x.cov(y.to_a) }.each do |name, c|
        assert_instance_of(dtype, c, name)
        assert_equal([[0.5, 0.5], [0.5, 0.5]], c.to_a, "#{dtype} #{name}")
      end

      c = x.cov(y, aweights: Cumo::DFloat[1, 1])
      assert_instance_of(dtype.upcast(Cumo::DFloat), c)
      assert_equal([[0.5, 0.5], [0.5, 0.5]], c.to_a, dtype.name)
    end

    c = Cumo::SComplex[0, 2i].cov(y, fweights: Cumo::Int32[1, 3])
    assert_instance_of(Cumo::SComplex, c)
    assert_equal([[1, 0.5i], [-0.5i, 0.25]], c.to_a)

    c = Cumo::Int32[0, 100000].cov(Cumo::HFloat[0, 1])
    assert_equal([[Float::INFINITY, 49984], [49984, 0.5]], c.to_a)
  end

  def test_cov_of_values_whose_mean_is_not_representable
    large = {
      Cumo::SFloat => 2.0**24,
      Cumo::SComplex => 2.0**24,
      Cumo::DFloat => 2.0**53,
      Cumo::DComplex => 2.0**53,
      Cumo::RObject => 2.0**53
    }
    large.each do |dtype, n|
      x = dtype[n, n + 2]
      y = dtype[n + 2, n]
      assert_equal(2, x.cov.to_a[0], dtype)
      assert_equal([[2, -2], [-2, 2]], x.cov(y).to_a, dtype)
      assert_equal([[2, -2], [-2, 2]], dtype[[n, n + 2], [n + 2, n]].cov.to_a, dtype)
      assert_equal(2, x.inplace.cov.to_a[0], dtype)
      assert_equal([n, n + 2], x.to_a, dtype)
    end
    assert_equal([[2, 2i], [-2i, 2]], Cumo::SComplex[Complex(0, 2**24), Complex(0, 2**24 + 2)].cov(Cumo::SComplex[0, 2]).to_a)
  end

  def test_cov_of_an_outlier_and_small_values
    { Cumo::SFloat => 2**24, Cumo::DFloat => 2**53 }.each do |dtype, big|
      # y is at its mean where x has the outlier, so the other values decide
      x = dtype[big, *([0, 0.25] * 500)]
      y = dtype[0.5, *([0, 1] * 500)]
      [[x, y], [x.reverse, y.reverse]].each do |a, b|
        assert_in_delta(62.5 / 1000, a.cov(b)[0, 1].to_f, 1e-4, dtype)
        assert_in_delta(62.5 / 1001, a.cov(b, ddof: 0, fweights: [1] * 1001)[0, 1].to_f, 1e-4, dtype)
      end
    end
  end

  def test_cov_past_the_range_of_the_type
    inf = Float::INFINITY
    { Cumo::SFloat => 3e38, Cumo::DFloat => 1.5e308 }.each do |dtype, big|
      # the sum of the values does not fit, then only their difference
      n = 2 / dtype::EPSILON.to_f
      c = dtype[[big, big, 0], [n, n + 2, n]].cov.to_a
      assert_equal(inf, c[0][0], dtype)
      assert_in_delta(4.0 / 3, c[1][1], 1e-6, dtype)
      assert_equal(inf, dtype[big, big, 0].cov(fweights: [1, 1, 1]).to_a[0], dtype)
      c = dtype[[-big, big], [0, 1]].cov.to_a
      assert_equal([inf, 0.5], [c[0][0], c[1][1]], dtype)
      assert_in_epsilon(big, c[0][1], 1e-6, dtype)
    end
  end

  def test_cov_with_weights_of_values_whose_mean_is_not_representable
    { Cumo::SFloat => 2**24, Cumo::DFloat => 2**53 }.each do |dtype, n|
      eps = dtype::EPSILON.to_f * 8
      assert_in_delta(0.75, dtype[n, n + 2].cov(ddof: 0, fweights: [1, 3]).to_a[0], eps, dtype)
      assert_in_delta(2, dtype[n, n + 2].cov(aweights: dtype[1, 3]).to_a[0], eps * 2, dtype)
      # an observation that counts little says nothing about where the others are
      assert_in_delta(2, dtype[0, n, n + 2].cov(fweights: [0, 1, 1]).to_a[0], eps * 2, dtype)
      assert_in_delta(2, dtype[n, n + 2, 0].cov(fweights: [1, 1, 0]).to_a[0], eps * 2, dtype)
    end
    # the weights are rounded as well
    assert_equal([[0]], Cumo::SFloat[[2**60, 2**60]].cov(ddof: 0, fweights: [2, 2**25 + 1]).to_a)
  end

  def test_cov_invalid_argument
    x = Cumo::DFloat[[3, 1, 2], [2, 5, 8]]
    a = Cumo::DFloat.new(2, 2, 3).seq

    assert_raise_message("ndim must be <= 2") { a.cov }
    assert_raise_message("y.ndim must be <= 2") { x.cov(a) }
    assert_raise_message("ddof must be 0 or 1") { x.cov(ddof: 2) }

    assert_raise_message("fweights must be 1-D array") { x.cov(fweights: Cumo::Int32[[1, 4, 2]]) }
    assert_raise_message("fweights size is wrong") { x.cov(fweights: Cumo::Int32[1, 4]) }
    assert_raise_message("fweights must be non-negative") { x.cov(fweights: Cumo::Int32[1, -4, 2]) }
    assert_raise_message("fweights must be integer") { x.cov(fweights: Cumo::DFloat[1.5, 4, 2]) }

    assert_raise_message("aweights must be 1-D array") { x.cov(aweights: Cumo::DFloat[[2, 0.5, 0.25]]) }
    assert_raise_message("aweights size is wrong") { x.cov(aweights: Cumo::DFloat[2, 0.5]) }
    assert_raise_message("aweights must be non-negative") { x.cov(aweights: Cumo::DFloat[2, -0.5, 0.25]) }
  end

  def test_cov_degenerate_degrees_of_freedom
    x = Cumo::DFloat[[3, 1, 2], [2, 5, 8]]

    c = nil
    stderr = $stderr
    $stderr = StringIO.new
    begin
      c = x.cov(fweights: Cumo::Int32[0, 0, 0])
      warning = $stderr.string
    ensure
      $stderr = stderr
    end

    assert_equal("Degrees of freedom <= 0 for slice\n", warning)
    assert_equal(true, c.isnan.all?)
  end

  # class methods

  def test_cast
    TYPES.each do |dtype|
      a = dtype.cast(dtype[1, 2, 3])
      assert_kind_of(dtype, a)
      assert_equal(1, a.ndim)
      assert_equal(3, a.size)

      a = dtype.cast([1, 2, 3])
      assert_kind_of(dtype, a)
      assert_equal(1, a.ndim)
      assert_equal(3, a.size)

      a = dtype.cast(1)
      assert_kind_of(dtype, a)
      assert_equal(0, a.ndim)
      assert_equal(1, a.size)
      if [Cumo::RObject].include?(dtype)
        a = dtype.cast('a')
        assert_kind_of(dtype, a)
        assert_equal(0, a.ndim)
        assert_equal(1, a.size)
      else
        assert_raise(Cumo::NArray::CastError) { dtype.cast('a') }
      end
    end
  end

  def test_asarray
    TYPES.each do |dtype|
      a = dtype.asarray(dtype[1, 2, 3])
      assert_equal(dtype[1, 2, 3], a)

      a = dtype.asarray([1, 2, 3])
      assert_equal(dtype[1, 2, 3], a)

      a = dtype.asarray(dtype.cast(1))
      assert_equal(dtype[1], a)

      a = dtype.asarray(1)
      assert_equal(dtype[1], a)

      a = dtype.asarray(1..3)
      assert_equal(dtype[1, 2, 3], a)
    end
  end

  def test_asarray_of_an_object_that_is_not_a_number
    a = Cumo::RObject.asarray("a")
    assert_equal([[1], ["a"]], [a.shape, a.to_a])
  end

  def test_parse
    TYPES.each do |dtype|
      a = dtype.parse('1 2 3')
      assert_equal(dtype[[1, 2, 3]], a)

      a = dtype.parse('1 2 3; 4 5 6')
      assert_equal(dtype[[1, 2, 3], [4, 5, 6]], a)

      a = dtype.parse('1 2; 3 4 & 5 6; 7 8', split3d: '&')
      assert_equal(dtype[[[1, 2], [3, 4]], [[5, 6], [7, 8]]], a)
    end
  end

  def test_parse_rejects_non_literal_token
    ['system("id")', '`id`', 'Kernel.exit', '$stdout', 'self', 'x', 'TRUE', 'True', '[1, 2]'].each do |src|
      assert_raise(ArgumentError) { Cumo::DFloat.parse(src) }
    end
  end

  def test_parse_rejects_expression
    ['1+1', '2*3', '3/4', '3r', '1/3r'].each do |src|
      assert_raise(ArgumentError) { Cumo::DFloat.parse(src) }
    end
  end

  def test_parse_error_names_the_token
    error = assert_raise(ArgumentError) { Cumo::DFloat.parse('1 2 oops 4') }
    assert_include(error.message, 'oops')
  end

  def test_parse_integer_literals
    actual = Cumo::Int64.parse('1 -3 +4 1_000')
    assert_kind_of(Cumo::Int64, actual)
    assert_equal(Cumo::Int64[[1, -3, 4, 1000]], actual)

    actual = Cumo::Int64.parse('0x1f -0x1f 0b101 0o17 017')
    assert_kind_of(Cumo::Int64, actual)
    assert_equal(Cumo::Int64[[31, -31, 5, 15, 15]], actual)
  end

  def test_parse_float_literals
    actual = Cumo::DFloat.parse('1.5 -2.5 1e5 1.2e-3')
    assert_kind_of(Cumo::DFloat, actual)
    assert_equal(Cumo::DFloat[[1.5, -2.5, 100_000.0, 0.0012]], actual)
  end

  def test_parse_complex_literals
    actual = Cumo::DComplex.parse('2i 2+3i -2i 1.5i')
    assert_kind_of(Cumo::DComplex, actual)
    assert_equal(Cumo::DComplex[[Complex(0, 2), Complex(2, 3), Complex(0, -2), Complex(0, 1.5)]], actual)
  end

  def test_parse_boolean_literals
    actual = Cumo::NArray.parse('true false nil')
    assert_kind_of(Cumo::Bit, actual)
    assert_equal(Cumo::Bit[[1, 0, 0]], actual)

    actual = Cumo::NArray.parse("true false\nfalse true")
    assert_kind_of(Cumo::Bit, actual)
    assert_equal(Cumo::Bit[[1, 0], [0, 1]], actual)
  end

  def test_class_method_concatenate
    TYPES.each do |dtype|
      a = dtype[[1, 2], [3, 4]]
      b = dtype[[5, 6]]
      na = dtype.concatenate([a, b], axis: 0)
      assert_equal(dtype[[1, 2], [3, 4], [5, 6]], na)

      na = dtype.concatenate([a, b.transpose], axis: 1)
      assert_equal(dtype[[1, 2, 5], [3, 4, 6]], na)

      a = dtype[1, 2]
      na = dtype.concatenate([a, [3, 4]])
      assert_equal(dtype[1, 2, 3, 4], na)

      na = dtype.concatenate([a, 3])
      assert_equal(dtype[1, 2, 3], na)
      assert_raise(TypeError) { dtype.concatenate([a, '3']) }
    end
  end

  # Contiguous parts of one class are written with one launch, and anything
  # else part by part. Both have to agree with the same join done on Ruby
  # arrays.
  def test_concatenate_matches_ruby_arrays
    join = lambda do |arys, axis|
      next arys.flatten(1) if axis == 0

      arys.first.each_index.map { |i| join.call(arys.map { |a| a[i] }, axis - 1) }
    end
    seq = lambda do |dtype, shape, from|
      n = shape.reduce(1, :*)
      n.zero? ? dtype.zeros(*shape) : dtype.cast(Array.new(n) { |i| (i + from) % 97 }).reshape(*shape)
    end
    TYPES.each do |dtype|
      [[[[5, 4]] * 6, 1],
       [[[2, 1, 4], [2, 3, 4], [2, 0, 4], [2, 2, 4]], 1],
       [[[3, 5], [3, 1], [3, 7]], 1],
       [[[1, 4], [3, 4], [2, 4]], 0]].each do |shapes, axis|
        parts = shapes.each_with_index.map { |s, i| seq.call(dtype, s, 10 * i) }
        expected = dtype.cast(join.call(parts.map(&:to_a), axis))
        assert_equal(expected, dtype.concatenate(parts, axis: axis))
        assert_equal(expected, parts.first.concatenate(*parts[1..], axis: axis))
      end

      parts = [seq.call(dtype, [2, 3], 0), seq.call(dtype, [4, 3], 7), seq.call(dtype, [3], 30)]
      assert_equal(dtype.cast(join.call(parts.map(&:to_a).map { |a| a.first.is_a?(Array) ? a : [a] }, 0)), dtype.concatenate(parts, axis: 0))

      parts = [seq.call(dtype, [2, 3, 4], 0), seq.call(dtype, [2, 3, 1], 50)]
      assert_equal(dtype.cast(join.call(parts.map(&:to_a), 2)), dtype.concatenate(parts, axis: 2))

      rows = seq.call(dtype, [4, 3], 0)[1..-1, true]
      parts = [rows, seq.call(dtype, [3, 5], 40)]
      assert_equal(dtype.cast(join.call(parts.map(&:to_a), 1)), dtype.hstack(parts))
      parts = [rows, seq.call(dtype, [3, 5], 40), seq.call(dtype, [5, 3], 60).transpose]
      assert_equal(dtype.cast(join.call(parts.map(&:to_a), 1)), dtype.hstack(parts))

      parts = Array.new(65) { |i| seq.call(dtype, [2, 1], i) }
      assert_equal(dtype.cast(join.call(parts.map(&:to_a), 1)), dtype.hstack(parts))

      parts = [seq.call(dtype, [1000], 0), *Array.new(20) { |i| seq.call(dtype, [4], i) }]
      assert_equal(dtype.cast(parts.flat_map(&:to_a)), dtype.concatenate(parts))

      assert_equal(dtype[1, 2, 3], dtype.concatenate([dtype[1, 2], dtype.cast(3)]))
    end
  end

  def test_vstack
    TYPES.each do |dtype|
      a = dtype[1, 2]
      b = dtype[3, 4]
      na = dtype.vstack([a, b])
      assert_equal(dtype[[1, 2], [3, 4]], na)
    end
  end

  def test_hstack
    TYPES.each do |dtype|
      a = dtype[1, 2]
      b = dtype[3, 4]
      na = dtype.hstack([a, b])
      assert_equal(dtype[1, 2, 3, 4], na)
    end
  end

  def test_hstack_of_zero_dimensional_arrays
    [*TYPES, Cumo::Bit, Cumo::RObject].each do |dtype|
      assert_equal(dtype[1, 0], dtype.hstack([dtype.cast(1), 0]))
      assert_equal(dtype[1, 0, 1], dtype.hstack([dtype.cast(1), dtype[0, 1]]))
    end
    a = Cumo::NArray.hstack([1, 2.5])
    assert_equal([Cumo::DFloat, [1, 2.5]], [a.class, a.to_a])
    b = Cumo::NArray.hstack([a[1]])
    assert_equal([2.5], b.to_a)
    b.store(7)
    assert_equal([1, 2.5], a.to_a)
    assert_raise(ArgumentError) { Cumo::NArray.hstack([]) }
  end

  def test_dstack
    TYPES.each do |dtype|
      a = dtype[1, 2]
      b = dtype[3, 4]
      na = dtype.dstack([a, b])
      assert_equal(dtype[[[1, 3], [2, 4]]], na)
    end
  end

  def test_column_stack
    TYPES.each do |dtype|
      a = dtype.column_stack([dtype[1, 2], dtype[3, 4]])
      assert_equal(dtype[[1, 3], [2, 4]], a)

      a = dtype.column_stack([dtype.cast(1), dtype.cast(2)])
      assert_equal(dtype[[1, 2]], a)

      a = dtype.column_stack([dtype[[1, 2], [3, 4]], dtype[[5, 6], [7, 8]]])
      assert_equal(dtype[[1, 2, 5, 6], [3, 4, 7, 8]], a)
    end
  end

  def test_narray_cast
    a = Cumo::NArray.cast([1, 2, 3])
    assert_kind_of(Cumo::Int32, a)
    assert_equal(1, a.ndim)
    assert_equal(3, a.size)

    a = Cumo::NArray.cast(1)
    assert_kind_of(Cumo::Int32, a)
    assert_equal(0, a.ndim)
    assert_equal(1, a.size)
    assert_raise(TypeError) { Cumo::NArray.cast('1') }

    a = Cumo::NArray.cast(Set[1, 2, 3])
    assert_equal(Cumo::Int32[1, 2, 3], a)
  end

  def test_no_type_for_an_array_of_nils
    [[nil], [nil, nil], [[nil], [nil]], Set[nil]].each do |nils|
      assert_raise(TypeError) { Cumo::NArray.cast(nils) }
      assert_raise(TypeError) { Cumo::NArray.asarray(nils) }
    end
    assert_raise(TypeError) { Cumo::NArray.parse('nil nil') }
    %i[concatenate hstack vstack dstack column_stack].each do |name|
      assert_raise(TypeError) { Cumo::NArray.send(name, [[nil], [nil]]) }
    end
    assert_raise(TypeError) { Cumo::DFloat[1, 2].searchsorted([nil]) }
    assert_raise(TypeError) { Cumo::DFloat[1, 2].searchsorted(1.0, sorter: [nil, nil]) }
    assert_raise(Cumo::NArray::CastError) { Cumo::NArray[nil] }

    # a class that is named, or an element that has one, settles the type
    assert_nil(Cumo::NArray.array_type([nil]))
    assert_equal([1], Cumo::DFloat.cast([nil]).isnan.to_a)
    assert_equal([1, 0], Cumo::NArray.cast([nil, 1.5]).isnan.to_a)
    assert_equal([1, 0], Cumo::NArray.concatenate([[nil], [1.5]]).isnan.to_a)
    assert_equal([nil], Cumo::RObject.cast([nil]).to_a)
  end

  def test_the_type_of_integers_at_the_ends_of_int32
    { -2**31 => Cumo::Int32, (2**31) - 1 => Cumo::Int32, (-2**31) - 1 => Cumo::Int64, 2**31 => Cumo::Int64 }.each do |v, dtype|
      assert_equal(dtype, Cumo::NArray.array_type([v]), v)
      a = Cumo::NArray[1, v]
      assert_equal([dtype, [1, v]], [a.class, a.to_a])
      assert_equal(dtype, Cumo::NArray[v..v].class, v)
    end
    assert_equal(Cumo::Int32, Cumo::NArray[-2**31, (2**31) - 1].class)
    assert_equal(Cumo::Int64, Cumo::NArray[-2**31, 2**31].class)
  end

  def test_triu_indices
    TYPES.each do |dtype|
      a = dtype.new(3, 3).seq + 1
      idx = a.triu_indices
      assert_equal(Cumo::Int32[0, 1, 2, 4, 5, 8], idx)

      idx = a.triu_indices(1)
      assert_equal(Cumo::Int32[1, 2, 5], idx)

      idx = a.triu_indices(-1)
      assert_equal(Cumo::Int32[0, 1, 2, 3, 4, 5, 7, 8], idx)
    end
  end

  def test_triu_indices_class_method
    idx = Cumo::NArray.triu_indices(3, 3)
    assert_equal(Cumo::Int32[0, 1, 2, 4, 5, 8], idx)

    idx = Cumo::NArray.triu_indices(3, 3, 1)
    assert_equal(Cumo::Int32[1, 2, 5], idx)

    idx = Cumo::NArray.triu_indices(2, 4)
    assert_equal(Cumo::Int32[0, 1, 2, 3, 5, 6, 7], idx)

    idx = Cumo::NArray.triu_indices(4, 2)
    assert_equal(Cumo::Int32[0, 1, 3], idx)
  end

  def test_tril_indices
    TYPES.each do |dtype|
      a = dtype.new(3, 3).seq + 1
      idx = a.tril_indices
      assert_equal(Cumo::Int32[0, 3, 4, 6, 7, 8], idx)

      idx = a.tril_indices(1)
      assert_equal(Cumo::Int32[0, 1, 3, 4, 5, 6, 7, 8], idx)

      idx = a.tril_indices(-1)
      assert_equal(Cumo::Int32[3, 6, 7], idx)
    end
  end

  def test_tril_indices_class_method
    idx = Cumo::NArray.tril_indices(3, 3)
    assert_equal(Cumo::Int32[0, 3, 4, 6, 7, 8], idx)

    idx = Cumo::NArray.tril_indices(3, 3, 1)
    assert_equal(Cumo::Int32[0, 1, 3, 4, 5, 6, 7, 8], idx)

    idx = Cumo::NArray.tril_indices(2, 4)
    assert_equal(Cumo::Int32[0, 4, 5], idx)

    idx = Cumo::NArray.tril_indices(4, 2)
    assert_equal(Cumo::Int32[0, 2, 3, 4, 5, 6, 7], idx)
  end

  def test_indices_of_diagonals_and_triangles
    shapes = [*(0..4).to_a.product((0..4).to_a), [2, 300], [300, 2], [130, 129]]
    shapes.each do |m, n|
      [-400, -m, -3, -2, -1, 0, 1, 2, 3, n - 1, n, 400].uniq.each do |k|
        offsets = Array.new(m * n) { |i| (i % n) - (i / n) }
        { diag_indices: :==, triu_indices: :>=, tril_indices: :<= }.each do |name, op|
          idx = Cumo::NArray.public_send(name, m, n, k)
          expected = offsets.each_index.select { |i| offsets[i].public_send(op, k) }
          assert_equal([Cumo::Int32, [expected.size], expected], [idx.class, idx.shape, idx.to_a], [name, m, n, k].to_s)
        end
      end
    end
  end

  def test_indices_of_rows_and_columns_beyond_one_launch
    idx = Cumo::NArray.triu_indices(2, 200_000, 1)
    assert_equal([*1..199_999, *200_002..399_999], idx.to_a)
    idx = Cumo::NArray.tril_indices(70_000, 2, -1)
    assert_equal([2, *4..139_999], idx.to_a)
  end

  def test_indices_of_a_matrix_too_large_to_hold
    max = (2**63) - 1
    [
      [:diag_indices, 1, max, max - 1, [max - 1]],
      [:diag_indices, max, 1, 1 - max, [max - 1]],
      [:diag_indices, 2, 2**61, 0, [0, (2**61) + 1]],
      [:triu_indices, 1, max, max - 2, [max - 2, max - 1]],
      [:triu_indices, 2**50, 1, 0, [0]],
      [:tril_indices, max, 1, 2 - max, [max - 2, max - 1]],
      [:tril_indices, 1, 2**50, 0, [0]]
    ].each do |name, m, n, k, expected|
      idx = Cumo::NArray.public_send(name, m, n, k)
      assert_equal([Cumo::Int64, expected], [idx.class, idx.to_a], [name, m, n, k].to_s)
    end
    [max - 1, max].each { |k| assert_raise(RangeError) { Cumo::NArray.tril_indices(1, max, k) } }
  end

  def test_indices_refuse_an_array_that_allocate_made_smaller
    %i[triu_indices tril_indices].each do |name|
      assert_child_raises("the index array no longer holds the 6 elements the call needs", <<~RUBY)
        Cumo::Int32.prepend(Reshaping)
        Cumo::NArray.#{name}(3, 3)
      RUBY
    end
  end

  def test_indices_past_the_range_of_int32
    { 32_768 => Cumo::Int32, 32_769 => Cumo::Int64 }.each do |n, dtype|
      idx = Cumo::NArray.triu_indices(65_536, n, n - 2)
      assert_equal([dtype, [n - 2, n - 1, n + n - 1]], [idx.class, idx.to_a])
      idx = Cumo::NArray.tril_indices(65_536, n, -65_534)
      assert_equal([dtype, [65_534 * n, 65_535 * n, (65_535 * n) + 1]], [idx.class, idx.to_a])
      idx = Cumo::NArray.diag_indices(65_536, n, -65_534)
      assert_equal([dtype, [65_534 * n, (65_535 * n) + 1]], [idx.class, idx.to_a])
    end
  end

  def test_indices_with_a_k_that_is_not_an_integer
    a = Cumo::NArray
    assert_equal([[1, 5], []], [1.0, 1.5].map { |k| a.diag_indices(3, 3, k).to_a })
    assert_equal([[1, 2, 5], [2]], [1.0, 1.5].map { |k| a.triu_indices(3, 3, k).to_a })
    assert_equal([[0, 3, 4, 6, 7, 8], [3, 6, 7]], [0.5, -0.5].map { |k| a.tril_indices(3, 3, k).to_a })
    k = Cumo::Int32[0, 1][1]
    %i[diag_indices triu_indices tril_indices].each do |name|
      assert_equal(a.public_send(name, 3, 3, 1), a.public_send(name, 3, 3, k))
    end
  end

  def test_indices_of_diagonals_and_triangles_refuse_what_is_not_a_size
    %i[diag_indices triu_indices tril_indices].each do |name|
      [[-1, 3], [3, -1]].each { |args| assert_raise(ArgumentError) { Cumo::NArray.public_send(name, *args) } }
      assert_raise(TypeError) { Cumo::NArray.public_send(name, nil, 3) }
      [[2**32, 2**32], [3, 3, 2**70]].each { |args| assert_raise(RangeError) { Cumo::NArray.public_send(name, *args) } }
    end
  end

  def test_triu_indices_error
    a = Cumo::DFloat[1, 2, 3]
    assert_raise(Cumo::NArray::ShapeError) { a.triu_indices }
  end

  def test_tril_indices_error
    a = Cumo::DFloat[1, 2, 3]
    assert_raise(Cumo::NArray::ShapeError) { a.tril_indices }
  end

  def test_triu_bang_with_k
    TYPES.each do |dtype|
      a = dtype.new(3, 3).seq + 1
      a.triu!(1)
      assert_equal(dtype[[0, 2, 3], [0, 0, 6], [0, 0, 0]], a)

      a = dtype.new(3, 3).seq + 1
      a.triu!(-1)
      assert_equal(dtype[[1, 2, 3], [4, 5, 6], [0, 8, 9]], a)
    end
  end

  def test_tril_bang_with_k
    TYPES.each do |dtype|
      a = dtype.new(3, 3).seq + 1
      a.tril!(1)
      assert_equal(dtype[[1, 2, 0], [4, 5, 6], [7, 8, 9]], a)

      a = dtype.new(3, 3).seq + 1
      a.tril!(-1)
      assert_equal(dtype[[0, 0, 0], [4, 0, 0], [7, 8, 0]], a)
    end
  end

  def test_triu_bang_and_tril_bang_keep_the_shape_when_they_raise
    [[Cumo::Bit, 0], [Cumo::RObject, 0], [Cumo::Int32, 0], [Cumo::Int32, -1.0]].each do |dtype, k|
      [[2, 3], [0, 3], [2, 0, 3]].each do |shape|
        view = dtype.new(*shape).fill(1).freeze.view
        %i[triu! tril!].each do |name|
          assert_raise(RuntimeError) { view.public_send(name, k) }
          assert_equal(shape, view.shape)
        end
      end
    end
  end

  def test_triu_bang_on_noncontiguous
    TYPES.each do |dtype|
      a = dtype.new(4, 4).seq + 1
      view = a[1..2, 1..2]
      refute_predicate(view, :contiguous?)
      view.triu!
      assert_equal(dtype[[6, 7], [0, 11]], view)
    end
  end

  def test_tril_bang_on_noncontiguous
    TYPES.each do |dtype|
      a = dtype.new(4, 4).seq + 1
      view = a[1..2, 1..2]
      refute_predicate(view, :contiguous?)
      view.tril!
      assert_equal(dtype[[6, 0], [10, 11]], view)
    end
  end

  def test_triu_error_on_1d
    TYPES.each do |dtype|
      a = dtype[1, 2, 3]
      assert_raise(Cumo::NArray::ShapeError) { a.triu! }
    end
  end

  def test_tril_error_on_1d
    TYPES.each do |dtype|
      a = dtype[1, 2, 3]
      assert_raise(Cumo::NArray::ShapeError) { a.tril! }
    end
  end

  def test_reshape_of_an_empty_array
    [*TYPES, Cumo::Bit, Cumo::RObject].each do |dtype|
      [[[2, 0], [2, 0]],
       [[0], [0]],
       [[3, 0, 5], [3, 0, 5]],
       [[nil], [0]],
       [[nil, 7], [0, 7]]].each do |sizes, expected|
        a = dtype.new(0, 2)
        b = a.reshape(*sizes)
        assert_equal([dtype, expected, [0, 2]], [b.class, b.shape, a.shape], sizes.to_s)
        assert_same(a, a.reshape!(*sizes))
        assert_equal(expected, a.shape)
        assert_equal(expected, a.copy.shape)
      end
      [[1], [0, nil], [0, -1], []].each do |sizes|
        a = dtype.new(0, 2)
        %i[reshape reshape!].each do |name|
          assert_raise(ArgumentError, sizes.to_s) { a.public_send(name, *sizes) }
        end
        assert_equal([0, 2], a.shape)
      end
    end
  end

  def test_reshape_bang_of_an_empty_view
    [Cumo::Int32, Cumo::Bit, Cumo::RObject].each do |dtype|
      a = dtype[[1, 0], [0, 1]]
      v = a[1...1, true]
      [[1, 0, 3], [0], [0, 2]].each do |sizes|
        assert_same(v, v.reshape!(*sizes))
        v.store(1)
        assert_equal([sizes, sizes], [v.shape, v.copy.shape])
      end
      assert_equal([[1, 1]], v.concatenate([[1, 1]]).to_a)
      assert_equal([[1, 0], [0, 1]], a.to_a)
      assert_raise(StandardError) { a[[1, 0], 1...1].reshape!(0) }
      assert_equal([0, 5], a[[1, 0], 1...1].reshape(0, 5).shape)
    end
  end

  def test_reshape_bang
    TYPES.each do |dtype|
      a = dtype.new(6).seq
      a.reshape!(2, 3)
      assert_equal([2, 3], a.shape)
      assert_equal(6, a.size)
      assert_equal(dtype[[0, 1, 2], [3, 4, 5]], a)
    end
  end

  def test_reshape_bang_3d
    TYPES.each do |dtype|
      a = dtype.new(24).seq
      a.reshape!(2, 3, 4)
      assert_equal([2, 3, 4], a.shape)
      assert_equal(24, a.size)
    end
  end

  def test_reshape_bang_preserves_data
    TYPES.each do |dtype|
      a = dtype.new(6).seq
      original_data = a.to_a
      a.reshape!(3, 2)
      assert_equal(original_data.flatten, a.to_a.flatten)
    end
  end

  def test_check_axis_valid
    a = Cumo::DFloat.new(2, 3, 4).seq
    assert_equal(0, a.send(:check_axis, 0))
    assert_equal(1, a.send(:check_axis, 1))
    assert_equal(2, a.send(:check_axis, 2))
    assert_equal(0, a.send(:check_axis, -3))
    assert_equal(1, a.send(:check_axis, -2))
    assert_equal(2, a.send(:check_axis, -1))
  end

  def test_check_axis_invalid
    a = Cumo::DFloat.new(2, 3, 4).seq
    assert_raise(ArgumentError) { a.send(:check_axis, 3) }
    assert_raise(ArgumentError) { a.send(:check_axis, -4) }
    assert_raise(ArgumentError) { a.send(:check_axis, '0') }
    assert_raise(ArgumentError) { a.send(:check_axis, 0.5) }
  end
end
