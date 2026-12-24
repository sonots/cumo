# frozen_string_literal: true

require_relative "test_helper"

# Ported from numo-narray-alt's test/test_narray.rb: the methods its suite
# covers that cumo's own narray_test.rb never touches.
class NArrayAltCoverageTest < CumoTestBase
  FLOAT_TYPES = [
    Cumo::HFloat,
    Cumo::BFloat,
    Cumo::SFloat,
    Cumo::SComplex,
    Cumo::DFloat,
    Cumo::DComplex,
  ]

  INTEGER_TYPES = [
    Cumo::Int64,
    Cumo::Int32,
    Cumo::Int16,
    Cumo::Int8,
  ]

  UNSIGNED_INTEGER_TYPES = [
    Cumo::UInt64,
    Cumo::UInt32,
    Cumo::UInt16,
    Cumo::UInt8,
  ]

  CUMO_NA_MAX_DIMENSION = 12

  def test_each
    TYPES.each do |dtype|
      a = dtype[1, 2, 3, 5, 7, 11]
      actual = []
      a.each { |e| actual << e }
      assert_equal([1, 2, 3, 5, 7, 11], actual)
      actual = []
      a[[0, 3, 5]].each { |e| actual << e }
      assert_equal([1, 5, 11], actual)
    end
  end

  def test_map
    TYPES.each do |dtype|
      a = dtype[1, 2, 3, 5, 7, 11]
      calls = 0
      actual = a.map do |e|
        calls += 1
        e * 2
      end
      assert_kind_of(dtype, actual)
      assert_equal(dtype[2, 4, 6, 10, 14, 22], actual)
      assert_equal(6, calls)
      calls = 0
      actual = a[[0, 3, 5]].map do |e|
        calls += 1
        e + 1
      end
      assert_kind_of(dtype, actual)
      assert_equal(dtype[2, 6, 12], actual)
      assert_equal(3, calls)
    end
  end

  def test_each_with_index
    TYPES.each do |dtype|
      a = dtype[1, 2, 3, 5, 7, 11]
      actual = []
      a.each_with_index { |e, i| actual << [i, e] }
      assert_equal([[0, 1], [1, 2], [2, 3], [3, 5], [4, 7], [5, 11]], actual)
      actual = []
      a[[0, 3, 5]].each_with_index { |e, i| actual << [i, e] }
      assert_equal([[0, 1], [1, 5], [2, 11]], actual)
      actual = []
      dtype.cast(1).each_with_index { |e, i| actual << [i, e] }
      assert_equal([[0, 1]], actual)
    end
  end

  def test_map_with_index
    TYPES.each do |dtype|
      a = dtype[1, 2, 3, 5, 7, 11]
      calls = 0
      actual = a.map_with_index do |e, i|
        calls += 1
        e + i
      end
      assert_kind_of(dtype, actual)
      assert_equal(dtype[1, 3, 5, 8, 11, 16], actual)
      assert_equal(6, calls)
      calls = 0
      actual = a[[0, 3, 5]].map_with_index do |e, i|
        calls += 1
        e * i
      end
      assert_kind_of(dtype, actual)
      assert_equal(dtype[0, 5, 22], actual)
      assert_equal(3, calls)
      yielded = []
      dtype.cast(1).map_with_index { |e, i| yielded << [i, e]; e }
      assert_equal([[0, 1]], yielded)
    end
  end

  def test_abs
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      actual = dtype[3.5, -2.1, 0.0, -0.7, -0.9].abs
      assert_kind_of(dtype, actual)
      assert_equal(dtype[3.5, 2.1, 0.0, 0.7, 0.9], actual)
    end
    INTEGER_TYPES.each do |dtype|
      actual = dtype[3, -2, 0, -7, -9].abs
      assert_kind_of(dtype, actual)
      assert_equal(dtype[3, 2, 0, 7, 9], actual)
    end
    UNSIGNED_INTEGER_TYPES.each do |dtype|
      actual = dtype[3, 0, 0, 7, 9].abs
      assert_kind_of(dtype, actual)
      assert_equal(dtype[3, 0, 0, 7, 9], actual)
    end
    actual = Cumo::DComplex[3 + 4i, -8 - 6i, 0 + 0i, 0 - 4i, -5 + 12i].abs
    assert_kind_of(Cumo::DFloat, actual)
    assert_equal(Cumo::DFloat[5, 10, 0, 4, 13], actual)
    actual = Cumo::SComplex[3 + 4i, -8 - 6i, 0 + 0i, 0 - 4i, -5 + 12i].abs
    assert_kind_of(Cumo::SFloat, actual)
    assert_equal(Cumo::SFloat[5, 10, 0, 4, 13], actual)
  end

  def test_reciprocal
    FLOAT_TYPES.each do |dtype|
      assert_equal(dtype[0.5, 0.25, 0.125, 0.1], dtype[2, 4, 8, 10].reciprocal)
    end
    INTEGER_TYPES.each do |dtype|
      assert_equal(dtype[1, -1, 0, 0], dtype[1, -1, 2, -2].reciprocal)
    end
    UNSIGNED_INTEGER_TYPES.each do |dtype|
      assert_equal(dtype[1, 0, 0], dtype[1, 2, 4].reciprocal)
    end
    assert_equal(Cumo::RObject[0.5, 0.25, 0.125, 0.1], Cumo::RObject[2.0, 4.0, 8.0, 10.0].reciprocal)
  end

  def test_sign
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      assert_equal(dtype[1, -1, 0, 1, -1], dtype[3.5, -2.1, 0.0, 0.7, -0.9].sign)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      assert_equal(dtype[1 + 1i, -1 - 1i, 0 + 0i, 0 - 1i, -1 + 0i],
                   dtype[3 + 2i, -2 - 3i, 0 + 0i, 0 - 4i, -5 + 0i].sign)
    end
    INTEGER_TYPES.each do |dtype|
      assert_equal(dtype[1, -1, 0, 1, -1], dtype[3, -2, 0, 7, -9].sign)
    end
    UNSIGNED_INTEGER_TYPES.each do |dtype|
      assert_equal(dtype[1, 0, 0, 1, 0], dtype[3, 0, 0, 7, 0].sign)
    end
  end

  def test_nearly_eq
    a = Cumo::SFloat[1.0, 1.0, 1.0, 1.0]
    b = Cumo::SFloat[1.0 + 1e-7, 1.0 - 1e-7, 1.0 + 1e-6, 1.0 - 1e-6]
    actual = a.nearly_eq(b)
    assert_kind_of(Cumo::Bit, actual)
    assert_equal(Cumo::Bit[1, 1, 0, 0], actual)
    a = Cumo::DFloat[1.0, 1.0, 1.0, 1.0]
    b = Cumo::DFloat[1.0 + 1e-16, 1.0 - 1e-16, 1.0 + 1e-15, 1.0 - 1e-15]
    actual = a.nearly_eq(b)
    assert_kind_of(Cumo::Bit, actual)
    assert_equal(Cumo::Bit[1, 1, 0, 0], actual)
    a = Cumo::RObject[1.0, 1.0, 1.0, 1.0]
    b = Cumo::RObject[1.0 + 1e-16, 1.0 - 1e-16, 1.0 + 1e-15, 1.0 - 1e-15]
    actual = a.nearly_eq(b)
    assert_kind_of(Cumo::Bit, actual)
    assert_equal(Cumo::Bit[1, 1, 0, 0], actual)
    a = Cumo::SComplex[1.0 + 1.0i, 1.0 + 1.0i, 1.0 + 1.0i, 1.0 + 1.0i]
    b = Cumo::SComplex[1.0 + 1.0i + (1e-7 + 1e-7i), 1.0 + 1.0i - (1e-7 + 1e-7i),
                       1.0 + 1.0i + (1e-6 + 1e-6i), 1.0 + 1.0i - (1e-6 + 1e-6i)]
    actual = a.nearly_eq(b)
    assert_kind_of(Cumo::Bit, actual)
    assert_equal(Cumo::Bit[1, 1, 0, 0], actual)
    a = Cumo::DComplex[1.0 + 1.0i, 1.0 + 1.0i, 1.0 + 1.0i, 1.0 + 1.0i]
    b = Cumo::DComplex[1.0 + 1.0i + (1e-16 + 1e-16i), 1.0 + 1.0i - (1e-16 + 1e-16i),
                       1.0 + 1.0i + (1e-15 + 1e-15i), 1.0 + 1.0i - (1e-15 + 1e-15i)]
    actual = a.nearly_eq(b)
    assert_kind_of(Cumo::Bit, actual)
    assert_equal(Cumo::Bit[1, 1, 0, 0], actual)
  end

  def test_floor
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      actual = dtype[1.5, -2.3, 3.0, -4.7, 5.9].floor
      assert_equal(dtype[1.0, -3.0, 3.0, -5.0, 5.0], actual)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype[1.5 + 2.3i, -2.3 - 3.7i, 3.0 + 4.0i].floor
      assert_equal(dtype[1.0 + 2.0i, -3.0 - 4.0i, 3.0 + 4.0i], actual)
    end
  end

  def test_round
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      actual = dtype[1.5, -2.3, 3.0, -4.7, 5.9].round
      assert_equal(dtype[2.0, -2.0, 3.0, -5.0, 6.0], actual)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype[1.5 + 2.3i, -2.3 - 3.7i, 3.0 + 4.0i].round
      assert_equal(dtype[2.0 + 2.0i, -2.0 - 4.0i, 3.0 + 4.0i], actual)
    end
  end

  def test_ceil
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      actual = dtype[1.5, -2.3, 3.0, -4.7, 5.9].ceil
      assert_equal(dtype[2.0, -2.0, 3.0, -4.0, 6.0], actual)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype[1.5 + 2.3i, -2.3 - 3.7i, 3.0 + 4.0i].ceil
      assert_equal(dtype[2.0 + 3.0i, -2.0 - 3.0i, 3.0 + 4.0i], actual)
    end
  end

  def test_trunc
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      actual = dtype[1.5, -2.3, 3.0, -4.7, 5.9].trunc
      assert_equal(dtype[1.0, -2.0, 3.0, -4.0, 5.0], actual)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype[1.5 + 2.3i, -2.3 - 3.7i, 3.0 + 4.0i].trunc
      assert_equal(dtype[1.0 + 2.0i, -2.0 - 3.0i, 3.0 + 4.0i], actual)
    end
  end

  def test_rint
    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      actual = dtype[1.5, -2.5, 3.0, -4.5, 5.9].rint
      assert_equal(dtype[2.0, -2.0, 3.0, -4.0, 6.0], actual)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype[1.5 + 2.5i, -2.5 - 3.5i, 3.0 + 4.0i].rint
      assert_equal(dtype[2.0 + 2.0i, -2.0 - 4.0i, 3.0 + 4.0i], actual)
    end
  end

  def test_copysign
    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      actual = dtype[1, -2, 3, -4, 5].copysign(dtype[-1, 1, -1, 1, 0])
      assert_kind_of(dtype, actual)
      assert_equal(dtype[-1, 2, -3, 4, 5], actual)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype[1 + 2i, -2 - 3i, 3 + 4i].copysign(dtype[-1 + 1i, 1 - 1i, -1 + 0i])
      assert_kind_of(dtype, actual)
      assert_equal(dtype[-1 + 2i, 2 - 3i, -3 + 4i], actual)
    end
  end

  def test_signbit
    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      actual = dtype[1.0, -2.0, 0.0, -0.0, 3.5].signbit
      assert_kind_of(Cumo::Bit, actual)
      assert_equal(Cumo::Bit[0, 1, 0, 1, 0], actual)
    end
  end

  def test_seq
    TYPES.each do |dtype|
      assert_equal(dtype[0, 1, 2, 3, 4], dtype.new(5).seq)
      assert_equal(dtype[2, 3, 4, 5, 6], dtype.new(5).seq(2))
      assert_equal(dtype[5, 8, 11, 14, 17], dtype.new(5).seq(5, 3))
    end
    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      assert_equal(dtype[1, 10, 100, 1000], dtype.new(4).logseq(0, 1))
      assert_equal(dtype[16, 8, 4, 2, 1], dtype.new(5).logseq(4, -1, 2))
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype.new(3).logseq(2, 1, 1 + 2i)
      assert_equal(3, actual.size)
      [-3 + 4i, -11 - 2i, -7 - 24i].each_with_index do |expected, i|
        assert_operator((expected - actual[i].extract_cpu).abs, :<, 1e-5)
      end
    end
  end

  # The generated values are cumo's own since rand moved onto the GPU, so this
  # checks the shape and the interval rather than the numbers numo produces.
  # Cumo::RObject still runs SFMT on the host and keeps its exact values.
  def test_rand
    (INTEGER_TYPES + UNSIGNED_INTEGER_TYPES).each do |dtype|
      Cumo::NArray.srand(1_234_567_890)
      low = UNSIGNED_INTEGER_TYPES.include?(dtype) ? 0 : -3
      actual1d = dtype.new(10).rand(low, 5)
      assert_equal([10], actual1d.shape)
      assert { actual1d.to_a.all? { |v| v >= low && v < 5 } }

      actual2d = dtype.new(2, 5).rand(10)
      assert_equal([2, 5], actual2d.shape)
      assert { actual2d.to_a.flatten.all? { |v| v >= 0 && v < 10 } }
    end

    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      Cumo::NArray.srand(1_234_567_890)
      actual1d = dtype.new(5).rand(-1, 1)
      actual2d = dtype.new(2, 3).rand(-1, 1)
      assert_equal([5], actual1d.shape)
      assert_equal([2, 3], actual2d.shape)
      assert { actual1d.to_a.all? { |v| v >= -1 && v < 1 } }
      assert { actual2d.to_a.flatten.all? { |v| v >= -1 && v < 1 } }
    end

    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      Cumo::NArray.srand(1_234_567_890)
      first = dtype.new(5).rand(-1, 1).to_a
      Cumo::NArray.srand(1_234_567_890)
      assert_equal(first, dtype.new(5).rand(-1, 1).to_a)
    end

    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      Cumo::NArray.srand(1_234_567_890)
      actual1d = dtype.new(5).rand(2 + 3i)
      assert_equal([5], actual1d.shape)
      assert { actual1d.to_a.all? { |v| v.real >= 0 && v.real < 2 && v.imag >= 0 && v.imag < 3 } }

      actual2d = dtype.new(2, 3).rand(-2 - 3i, 1 + 2i)
      assert_equal([2, 3], actual2d.shape)
      assert { actual2d.to_a.flatten.all? { |v| v.real >= -2 && v.real < 1 && v.imag >= -3 && v.imag < 2 } }

      actual = dtype.new(5).rand
      assert(actual.real.to_a.any? { |v| v != 0.0 })
      assert(actual.imag.to_a.any? { |v| v != 0.0 })
    end
  end

  def test_rand_norm
    [Cumo::DFloat, Cumo::SFloat].each do |dtype|
      Cumo::NArray.srand(1_234_567)
      actual = dtype.new(100_000).rand_norm
      assert_in_delta(0.0, actual.mean, 0.01)
      assert_in_delta(1.0, actual.var, 0.01)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      Cumo::NArray.srand(1_234_567)
      actual = dtype.new(100_000).rand_norm
      assert_in_delta(0.0, actual.mean.real, 0.01)
      assert_in_delta(0.0, actual.mean.imag, 0.01)
      assert_in_delta(1.0, actual.real.var, 0.01)
      assert_in_delta(1.0, actual.imag.var, 0.01)
    end
  end

  def test_isnan
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      actual = dtype[1.0, Float::NAN, 2.0, Float::NAN, 3.0].isnan
      assert_kind_of(Cumo::Bit, actual)
      assert_equal(Cumo::Bit[0, 1, 0, 1, 0], actual)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype[1.0 + 2.0i, Float::NAN - 2.0i, 4.0 + (Float::NAN * 1i), Float::NAN + (Float::NAN * 1i), 3.0 + 2.0i].isnan
      assert_kind_of(Cumo::Bit, actual)
      assert_equal(Cumo::Bit[0, 1, 1, 1, 0], actual)
    end
  end

  def test_isinf
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      actual = dtype[1.0, Float::INFINITY, -Float::INFINITY, 2.0, Float::NAN].isinf
      assert_kind_of(Cumo::Bit, actual)
      assert_equal(Cumo::Bit[0, 1, 1, 0, 0], actual)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype[1.0 + 2.0i, Float::INFINITY - 2.0i, 4.0 - (Float::INFINITY * 1i), Float::NAN + (Float::NAN * 1i),
                     3.0 + 2.0i].isinf
      assert_kind_of(Cumo::Bit, actual)
      assert_equal(Cumo::Bit[0, 1, 1, 0, 0], actual)
    end
  end

  def test_isposinf
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      actual = dtype[1.0, Float::INFINITY, -Float::INFINITY, 2.0, Float::NAN].isposinf
      assert_kind_of(Cumo::Bit, actual)
      assert_equal(Cumo::Bit[0, 1, 0, 0, 0], actual)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype[1.0 + 2.0i, Float::INFINITY - 2.0i, 4.0 - (Float::INFINITY * 1i), Float::NAN + (Float::NAN * 1i),
                     3.0 + 2.0i].isposinf
      assert_kind_of(Cumo::Bit, actual)
      assert_equal(Cumo::Bit[0, 1, 0, 0, 0], actual)
    end
  end

  def test_isneginf
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      actual = dtype[1.0, Float::INFINITY, -Float::INFINITY, 2.0, Float::NAN].isneginf
      assert_kind_of(Cumo::Bit, actual)
      assert_equal(Cumo::Bit[0, 0, 1, 0, 0], actual)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype[1.0 + 2.0i, Float::INFINITY - 2.0i, 4.0 - (Float::INFINITY * 1i), Float::NAN + (Float::NAN * 1i),
                     3.0 + 2.0i].isneginf
      assert_kind_of(Cumo::Bit, actual)
      assert_equal(Cumo::Bit[0, 0, 1, 0, 0], actual)
    end
  end

  def test_isfinite
    [Cumo::DFloat, Cumo::SFloat, Cumo::RObject].each do |dtype|
      actual = dtype[1.0, Float::INFINITY, -Float::INFINITY, 2.0, Float::NAN].isfinite
      assert_kind_of(Cumo::Bit, actual)
      assert_equal(Cumo::Bit[1, 0, 0, 1, 0], actual)
    end
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      actual = dtype[1.0 + 2.0i, Float::INFINITY - 2.0i, 4.0 - (Float::INFINITY * 1i), Float::NAN + (Float::NAN * 1i),
                     3.0 + 2.0i].isfinite
      assert_kind_of(Cumo::Bit, actual)
      assert_equal(Cumo::Bit[1, 0, 0, 0, 1], actual)
    end
  end

  def test_comparison_gt
    a = Cumo::DFloat[1, 2, 3, 4, 5]
    result = a.gt(3)
    assert_kind_of(Cumo::Bit, result)
    assert_equal(Cumo::Bit[0, 0, 0, 1, 1], result)

    result = a.gt(Cumo::DFloat[3, 3, 3, 3, 3])
    assert_kind_of(Cumo::Bit, result)
    assert_equal(Cumo::Bit[0, 0, 0, 1, 1], result)

    a = Cumo::Int32[-2, -1, 0, 1, 2]
    assert_equal(Cumo::Bit[0, 0, 0, 1, 1], a.gt(0))
    assert_equal(Cumo::Bit[0, 0, 1, 1, 1], a.gt(-1))

    a = Cumo::UInt8[0, 1, 2, 3, 4]
    assert_equal(Cumo::Bit[0, 0, 0, 1, 1], a.gt(2))
  end

  def test_comparison_ge
    a = Cumo::DFloat[1, 2, 3, 4, 5]
    result = a.ge(3)
    assert_kind_of(Cumo::Bit, result)
    assert_equal(Cumo::Bit[0, 0, 1, 1, 1], result)

    result = a.ge(Cumo::DFloat[3, 3, 3, 3, 3])
    assert_kind_of(Cumo::Bit, result)
    assert_equal(Cumo::Bit[0, 0, 1, 1, 1], result)

    a = Cumo::Int32[-2, -1, 0, 1, 2]
    assert_equal(Cumo::Bit[0, 0, 1, 1, 1], a.ge(0))
    assert_equal(Cumo::Bit[0, 1, 1, 1, 1], a.ge(-1))

    a = Cumo::UInt8[0, 1, 2, 3, 4]
    assert_equal(Cumo::Bit[0, 0, 1, 1, 1], a.ge(2))
  end

  def test_comparison_lt
    a = Cumo::DFloat[1, 2, 3, 4, 5]
    result = a.lt(3)
    assert_kind_of(Cumo::Bit, result)
    assert_equal(Cumo::Bit[1, 1, 0, 0, 0], result)

    result = a.lt(Cumo::DFloat[3, 3, 3, 3, 3])
    assert_kind_of(Cumo::Bit, result)
    assert_equal(Cumo::Bit[1, 1, 0, 0, 0], result)

    a = Cumo::Int32[-2, -1, 0, 1, 2]
    assert_equal(Cumo::Bit[1, 1, 0, 0, 0], a.lt(0))
    assert_equal(Cumo::Bit[1, 0, 0, 0, 0], a.lt(-1))

    a = Cumo::UInt8[0, 1, 2, 3, 4]
    assert_equal(Cumo::Bit[1, 1, 0, 0, 0], a.lt(2))
  end

  def test_comparison_le
    a = Cumo::DFloat[1, 2, 3, 4, 5]
    result = a.le(3)
    assert_kind_of(Cumo::Bit, result)
    assert_equal(Cumo::Bit[1, 1, 1, 0, 0], result)

    result = a.le(Cumo::DFloat[3, 3, 3, 3, 3])
    assert_kind_of(Cumo::Bit, result)
    assert_equal(Cumo::Bit[1, 1, 1, 0, 0], result)

    a = Cumo::Int32[-2, -1, 0, 1, 2]
    assert_equal(Cumo::Bit[1, 1, 1, 0, 0], a.le(0))
    assert_equal(Cumo::Bit[1, 1, 0, 0, 0], a.le(-1))

    a = Cumo::UInt8[0, 1, 2, 3, 4]
    assert_equal(Cumo::Bit[1, 1, 1, 0, 0], a.le(2))
  end

  def test_empty?
    TYPES.each do |dtype|
      assert_predicate(dtype[], :empty?)
      refute_predicate(dtype[1, 2, 3], :empty?)
    end
  end

  def test_contiguous
    TYPES.each do |dtype|
      a = dtype[1, 2, 3, 4, 5]
      assert_predicate(a, :contiguous?)
      assert_predicate(a, :row_major?)
      refute_predicate(a, :column_major?)
    end
  end

  def test_fortran_contiguous
    TYPES.each do |dtype|
      a = dtype[1, 2, 3, 4, 5]
      refute_predicate(a, :fortran_contiguous?)
    end
  end

  def test_inplace
    a = Cumo::DFloat[1, 2, 3]
    refute_predicate(a, :inplace?)
    view = a.inplace
    assert_kind_of(Cumo::DFloat, view)
    assert_equal(a, view)
  end

  def test_inplace_bang
    a = Cumo::DFloat[1, 2, 3]
    refute_predicate(a, :inplace?)
    a.inplace!
    assert_predicate(a, :inplace?)
    a.out_of_place!
    refute_predicate(a, :inplace?)
  end

  def test_byte_size
    assert_equal(24, Cumo::DFloat[1, 2, 3].byte_size)
    assert_equal(12, Cumo::SFloat[1, 2, 3].byte_size)
    assert_equal(12, Cumo::Int32[1, 2, 3].byte_size)
    assert_equal(6, Cumo::Int16[1, 2, 3].byte_size)
    assert_equal(3, Cumo::Int8[1, 2, 3].byte_size)
  end

  def test_upcast
    assert_equal(Cumo::DFloat, Cumo::DFloat.upcast(Cumo::SFloat))
    assert_equal(Cumo::DComplex, Cumo::DComplex.upcast(Cumo::DFloat))
    assert_equal(Cumo::DFloat, Cumo::DFloat.upcast(Cumo::Int32))
    assert_equal(Cumo::SFloat, Cumo::SFloat.upcast(Cumo::Int16))
  end

  def test_equality
    TYPES.each do |dtype|
      a = dtype[1, 2, 3]
      b = dtype[1, 2, 3]
      c = dtype[1, 2, 4]
      assert_equal(a, b)
      refute_equal(a, c)
    end
  end

  def test_diagonal
    a = Cumo::DFloat[[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert_equal(Cumo::DFloat[1, 5, 9], a.diagonal)
    a = Cumo::Int32[[1, 2, 3, 4], [5, 6, 7, 8]]
    assert_equal(Cumo::Int32[1, 6], a.diagonal)
  end

  def test_linspace
    a = Cumo::DFloat.linspace(0, 1, 5)
    assert_equal(5, a.size)
    assert_in_delta(0.0, a[0], 1e-10)
    assert_in_delta(1.0, a[-1], 1e-10)
    assert_in_delta(0.25, a[1], 1e-10)
  end

  def test_logspace
    a = Cumo::DFloat.logspace(0, 3, 4)
    assert_equal(4, a.size)
    assert_in_delta(1.0, a[0], 1e-10)
    assert_in_delta(1000.0, a[-1], 1e-10)
    assert_in_delta(10.0, a[1], 1e-10)
  end

  def test_complex_conj
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      a = dtype[1 + 2i, 3 - 4i, 0 + 0i, -5 + 6i]
      conj_a = a.conj
      assert_kind_of(dtype, conj_a)
      assert_equal(dtype[1 - 2i, 3 + 4i, 0 - 0i, -5 - 6i], conj_a)
      assert_equal(a, a.conj.conj)
    end
  end

  def test_complex_real
    a = Cumo::DComplex[1 + 2i, 3 - 4i, 0 + 0i, -5 + 6i]
    real_a = a.real
    assert_kind_of(Cumo::DFloat, real_a)
    assert_equal(Cumo::DFloat[1, 3, 0, -5], real_a)

    a = Cumo::SComplex[1 + 2i, 3 - 4i, 0 + 0i, -5 + 6i]
    real_a = a.real
    assert_kind_of(Cumo::SFloat, real_a)
    assert_equal(Cumo::SFloat[1, 3, 0, -5], real_a)
  end

  def test_complex_imag
    a = Cumo::DComplex[1 + 2i, 3 - 4i, 0 + 0i, -5 + 6i]
    imag_a = a.imag
    assert_kind_of(Cumo::DFloat, imag_a)
    assert_equal(Cumo::DFloat[2, -4, 0, 6], imag_a)

    a = Cumo::SComplex[1 + 2i, 3 - 4i, 0 + 0i, -5 + 6i]
    imag_a = a.imag
    assert_kind_of(Cumo::SFloat, imag_a)
    assert_equal(Cumo::SFloat[2, -4, 0, 6], imag_a)
  end

  def test_complex_real_setter
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      a = dtype[1 + 2i, 3 + 4i]
      a.real = 10
      assert_equal(dtype[10 + 2i, 10 + 4i], a)

      a = dtype[1 + 2i, 3 + 4i]
      a.real = [10, 20]
      assert_equal(dtype[10 + 2i, 20 + 4i], a)
    end
  end

  def test_complex_imag_setter
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      a = dtype[1 + 2i, 3 + 4i]
      a.imag = 10
      assert_equal(dtype[1 + 10i, 3 + 10i], a)

      a = dtype[1 + 2i, 3 + 4i]
      a.imag = [10, 20]
      assert_equal(dtype[1 + 10i, 3 + 20i], a)
    end
  end

  def test_complex_im
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      a = dtype[1 + 2i, 3 - 4i]
      result = a.im
      assert_kind_of(dtype, result)
      assert_equal(dtype[-2 + 1i, 4 + 3i], result)
    end
  end

  def test_complex_angle
    a = Cumo::DComplex[1 + 0i, 0 + 1i, -1 + 0i, 0 - 1i]
    angle = a.angle
    assert_kind_of(Cumo::DFloat, angle)
    assert_in_delta(0.0, angle[0], 1e-10)
    assert_in_delta(Math::PI / 2, angle[1], 1e-10)
    assert_in_delta(Math::PI, angle[2], 1e-10)
    assert_in_delta(-Math::PI / 2, angle[3], 1e-10)

    a = Cumo::SComplex[1 + 0i, 0 + 1i, -1 + 0i, 0 - 1i]
    angle = a.angle
    assert_kind_of(Cumo::SFloat, angle)
    assert_in_delta(0.0, angle[0], 1e-6)
    assert_in_delta(Math::PI / 2, angle[1], 1e-6)
  end

  def test_complex_conj_of_purely_real
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      a = dtype[1 + 0i, 2 + 0i, 3 + 0i]
      assert_equal(a, a.conj)
    end
  end

  def test_complex_conj_of_purely_imaginary
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      a = dtype[0 + 1i, 0 + 2i, 0 + 3i]
      conj_a = a.conj
      assert_equal(dtype[0 - 1i, 0 - 2i, 0 - 3i], conj_a)
      assert_equal(-a, conj_a)
    end
  end

  def test_complex_conj_preserves_operations
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      a = dtype[1 + 2i, 3 + 4i]
      b = dtype[5 + 6i, 7 + 8i]
      assert_equal((a + b).conj, a.conj + b.conj)
      assert_equal((a * b).conj, a.conj * b.conj)
    end
  end

  def test_complex_2d_real_imag
    a = Cumo::DComplex[[1 + 2i, 3 + 4i], [5 + 6i, 7 + 8i]]
    assert_equal(Cumo::DFloat[[1, 3], [5, 7]], a.real)
    assert_equal(Cumo::DFloat[[2, 4], [6, 8]], a.imag)
    assert_equal(Cumo::DComplex[[1 - 2i, 3 - 4i], [5 - 6i, 7 - 8i]], a.conj)
  end

  def test_complex_real_imag_of_zero
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      a = dtype[0 + 0i, 0 + 0i]
      assert_equal(0, a.real.sum)
      assert_equal(0, a.imag.sum)
    end
  end

  def test_complex_abs_angle_roundtrip
    [Cumo::DComplex, Cumo::SComplex].each do |dtype|
      a = dtype[1 + 2i, 3 - 4i, -5 + 6i]
      mag = a.abs
      angle = a.angle
      reconstructed = mag * (Cumo::NMath.cos(angle) + (Cumo::NMath.sin(angle) * 1i))
      a.each_with_index do |expected, i|
        assert_in_delta(expected.real, reconstructed[i].real, 1e-6)
        assert_in_delta(expected.imag, reconstructed[i].imag, 1e-6)
      end
    end
  end
  def test_integer_division_by_zero
    (INTEGER_TYPES + UNSIGNED_INTEGER_TYPES).each do |dtype|
      assert_raise(ZeroDivisionError) { dtype[1, 0].reciprocal }
      assert_raise(ZeroDivisionError) { dtype[1] / dtype[0] }
      assert_raise(ZeroDivisionError) { dtype[1, 2, 3] / dtype[1, 0, 3] }
      assert_raise(ZeroDivisionError) { dtype[1, 2, 3] / 0 }
      assert_raise(ZeroDivisionError) { dtype[1, 2, 3] % dtype[1, 0, 3] }
      assert_raise(ZeroDivisionError) { dtype[1, 2, 3].divmod(dtype[1, 0, 3]) }
      assert_raise(ZeroDivisionError) { dtype[1, 2, 3].inplace / dtype[1, 0, 3] }
    end
  end

  def test_integer_division_by_zero_through_a_view
    (INTEGER_TYPES + UNSIGNED_INTEGER_TYPES).each do |dtype|
      divisor = dtype[1, 9, 0, 9, 3, 9][(0..5).step(2)]

      assert_raise(ZeroDivisionError) { dtype[1, 2, 3] / divisor }
      assert_raise(ZeroDivisionError) { dtype[1, 2, 3] % divisor }
      assert_raise(ZeroDivisionError) { dtype[1, 0, 3][[0, 1, 2]].reciprocal }
    end
  end

  def test_integer_division_without_a_zero_divisor
    (INTEGER_TYPES + UNSIGNED_INTEGER_TYPES).each do |dtype|
      a = dtype[10, 20, 30]
      b = dtype[3, 4, 5]

      assert_equal([3, 5, 6], (a / b).to_a)
      assert_equal([1, 0, 0], (a % b).to_a)
      assert_equal([[3, 5, 6], [1, 0, 0]], a.divmod(b).map(&:to_a))
      assert_equal([1, 0, 0], dtype[1, 2, 3].reciprocal.to_a)
      assert_equal([3, 6, 10], (a / dtype[3, 3, 3]).to_a)
    end
  end

  def test_robject_logseq
    assert_equal(Cumo::RObject[1, 10, 100, 1000], Cumo::RObject.new(4).logseq(0, 1))
    assert_equal(Cumo::RObject[16, 8, 4, 2, 1], Cumo::RObject.new(5).logseq(4, -1, 2))
  end
  def test_zero_dimensional_view_is_contiguous
    a = Cumo::DFloat.cast(3.5)
    bin = [3.5].pack("d")

    assert_predicate(a.view, :contiguous?)
    assert_equal(bin, a.view.to_binary)
    assert_equal(bin, a.transpose.to_binary)
    assert_equal(bin, a.flatten.to_binary)
    assert_equal([1, [], 0, bin], a.view.marshal_dump)
    assert_equal(a, Marshal.load(Marshal.dump(a.view)))

    assert_equal([1, [], 0, [:sym]], Cumo::RObject.cast(:sym).view.marshal_dump)
  end

  def test_reshape_bang_of_a_view_with_fewer_as_many_and_more_dimensions
    [[24], [6, 4], [2, 3, 4]].each do |shape|
      a = Cumo::Int32.new(3, 4, 6).seq
      view = a[1, true, true]
      assert_same(view, view.reshape!(*shape))
      assert_equal(shape, view.shape)
      assert_equal((24...48).to_a, view.to_a.flatten)
      view.store(0)
      assert_equal([*0...24, *[0] * 24, *48...72], a.to_a.flatten)
    end
  end

  def test_reshape_bang_on_a_zero_dimensional_view
    a = Cumo::DFloat.cast(3.5)

    assert_equal([3.5], a.view.reshape!(1).to_a)
    assert_equal([[3.5]], a.view.reshape!(1, 1).to_a)
  end

  class BitSubclass < Cumo::Bit; end

  class RObjectSubclass < Cumo::RObject; end
  class Int32Subclass < Cumo::Int32; end

  # RObject holds Ruby objects, so its buffer is addresses and to_binary is
  # undefined for it. marshal_dump asked for the exact class, which sent a
  # subclass down the other branch and wrote those addresses out.
  def test_marshal_of_a_robject_subclass_carries_its_elements
    a = RObjectSubclass.new(2)
    a.store(Cumo::RObject.cast(%w[hello world]))

    assert_equal([1, [2], 0, %w[hello world]], a.marshal_dump)
    assert_include(Marshal.dump(a), "hello")

    b = Marshal.load(Marshal.dump(a))
    assert_equal(RObjectSubclass, b.class)
    assert_equal(%w[hello world], b.to_a)
  end

  def test_robject_rejects_binary_io
    a = Cumo::RObject[1, 2, 3]
    bytes = "\x00" * 24

    assert_raise(NoMethodError) { a.store_binary(bytes) }
    assert_raise(NoMethodError) { a.to_binary }
    assert_raise(NoMethodError) { a.to_string }
    assert_raise(NoMethodError) { a.hton }
    assert_raise(NoMethodError) { a.set(bytes) }
    assert_raise(NoMethodError) { RObjectSubclass.new(3).store_binary(bytes) }
    assert_raise(NoMethodError) { Cumo::RObject.from_binary(bytes) }
    assert_raise(NoMethodError) { Cumo::RObject.from_string(bytes) }
    assert_raise(NoMethodError) { RObjectSubclass.from_binary(bytes) }

    assert_raise(TypeError) { Cumo::NArray.instance_method(:store_binary).bind_call(a, bytes) }
    assert_raise(TypeError) { Cumo::NArray.instance_method(:to_binary).bind_call(a) }
    assert_raise(TypeError) { Cumo::NArray.instance_method(:swap_byte).bind_call(a) }
    assert_raise(NoMethodError) { Cumo::NArray.instance_method(:to_swapped).bind_call(a) }
    assert_raise(TypeError) do
      Cumo::NArray.singleton_class.instance_method(:from_binary).bind_call(RObjectSubclass, bytes)
    end
    assert_equal([1, 2, 3], a.to_a)
  end

  def test_marshal_of_a_subclass_of_another_dtype_still_goes_through_bytes
    a = Int32Subclass.new(3)
    a.store(Cumo::Int32[1, 2, 3])

    assert_equal([1, 2, 3].pack("l*"), a.marshal_dump[3])

    b = Marshal.load(Marshal.dump(a))
    assert_equal(Int32Subclass, b.class)
    assert_equal([1, 2, 3], b.to_a)
  end

  def test_marshal_dump_of_a_robject_view_with_an_offset
    a = Cumo::RObject.cast(%i[a b c d e f g h])

    (0..5).each do |i|
      v = a[i..(i + 2)]
      assert_equal([1, [3], 0, v.to_a], v.marshal_dump)
      assert_equal(v.to_a, Marshal.load(Marshal.dump(v)).to_a)
    end
  end

  def test_marshal_dump_of_a_non_contiguous_robject_view
    a = Cumo::RObject.cast(%i[a b c d e f g h])

    [a[[6, 1, 4, 0]], a[(0...8).step(3)], a[[2, 2, 2]]].each do |v|
      assert_not_predicate(v, :contiguous?)
      assert_equal([1, [v.size], 0, v.to_a], v.marshal_dump)
      assert_equal(v.to_a, Marshal.load(Marshal.dump(v)).to_a)
    end
  end

  # A view that cannot be read in place is replaced by its dup, and dup is
  # Ruby: a singleton method defined on the object itself reaches the branch.
  # The words are handed back as Ruby objects, so an answer of another shape,
  # class or layout used to be read out of bounds or read from the wrong place.
  data("shorter",   [->(a) { Cumo::RObject.cast(["only"]) },        Cumo::NArray::ShapeError])
  data("longer",    [->(a) { a },                                   Cumo::NArray::ShapeError])
  data("other type", [->(a) { Cumo::DFloat.cast([1.0] * 5) },       TypeError])
  data("still a view", [->(a) { a[[1, 3, 5, 7, 9]] },               RuntimeError])
  def test_marshal_dump_of_a_robject_view_whose_dup_answers_wrongly(data)
    answer, error = data
    a = Cumo::RObject.cast((0...64).map { |i| "obj#{i}" })
    v = a[[0, 2, 4, 6, 8]]
    replacement = answer.call(a)
    v.define_singleton_method(:dup) { replacement }

    assert_raise(error) { v.marshal_dump }
  end

  # to_binary replaces the receiver the same way, and the bytes go into a
  # String the caller reads, so a dup reaching past its own buffer used to
  # hand out whatever lay beyond it.
  def test_to_binary_of_a_view_whose_dup_reaches_past_its_buffer
    short = Cumo::DFloat.cast([7.5])
    a = Cumo::DFloat.cast([1.0, 2.0, 3.0, 4.0])
    v = a[[3, 2, 1, 0]]
    big = short[Array.new(4096, 0)]
    v.define_singleton_method(:dup) { big }

    assert_raise(Cumo::NArray::ShapeError) { v.to_binary }
    assert_raise(Cumo::NArray::ShapeError) { Marshal.dump(v) }
  end

  def test_to_binary_of_a_bit_view_with_an_offset
    bits = Array.new(200) { |i| (i * 7 % 5).zero? ? 1 : 0 }
    a = Cumo::Bit.cast(bits)

    [0, 1, 3, 8, 11, 16, 63, 64, 65, 100].each do |i|
      v = a[i..(i + 20)]
      assert_equal(bits[i, 21], v.to_a)
      assert_equal(v.to_a, Marshal.load(Marshal.dump(v)).to_a)
      assert_equal(v.to_a.join, v.to_binary.unpack1("b*")[0, 21])
    end
  end

  def test_to_binary_of_a_bit_subclass_view_with_an_offset
    bits = Array.new(32) { |i| (i % 3).zero? ? 1 : 0 }
    a = BitSubclass.new(32).store(Cumo::Bit.cast(bits))

    assert_equal(bits, a.to_a)
    assert_equal(bits.join, a.to_binary.unpack1("b*"))
    assert_equal(bits[8, 8], a[8..15].to_a)
    # The dup a view takes here answers the subclass, and the store that reads
    # it used to look for its exact class and find no branch. It now takes the
    # class it is a kind of, so the bytes come back rather than a CastError.
    assert_equal(bits[8, 8].join, a[8..15].to_binary.unpack1("b*"))
  end

  # reshape writes the shape it checked straight over what dup answered, and
  # dup is Ruby. An answer holding fewer elements used to leave a shape
  # claiming more than the buffer has, on an object the caller already holds.
  def test_reshape_rejects_a_dup_that_does_not_answer_the_same_array
    shorter = Cumo::SFloat.new(100).seq
    small = Cumo::SFloat.new(1).seq
    shorter.define_singleton_method(:dup) { small }
    assert_raise(Cumo::NArray::ShapeError) { shorter.reshape(10, 10) }
    assert_equal([1], small.shape)

    other_type = Cumo::SFloat.new(100).seq
    ints = Cumo::Int32.new(100).seq
    other_type.define_singleton_method(:dup) { ints }
    assert_raise(TypeError) { other_type.reshape(10, 10) }

    # setup_shape rewrites the shape without the strides beside it, so a view
    # would be left describing more dimensions than it has entries for
    a_view = Cumo::SFloat.new(100).seq
    view = Cumo::SFloat.new(200).seq[0...100]
    a_view.define_singleton_method(:dup) { view }
    assert_raise(RuntimeError) { a_view.reshape(10, 10) }

    # reshape! refuses the same write, so the two no longer disagree about it
    a_frozen = Cumo::SFloat.new(100).seq
    frozen = Cumo::SFloat.new(100).seq.freeze
    a_frozen.define_singleton_method(:dup) { frozen }
    assert_raise(RuntimeError) { a_frozen.reshape(10, 10) }
    assert_equal([100], frozen.shape)
  end

  # The count is checked against the shape asked for rather than against the
  # receiver, which the dup itself may have left holding something else.
  def test_reshape_rejects_a_dup_that_shrank_the_receiver
    a = Cumo::SFloat.new(100).seq
    a.define_singleton_method(:dup) do
      marshal_load([1, [1], 0, [1.5].pack("f")])
      Cumo::SFloat.new(1).seq
    end

    assert_raise(Cumo::NArray::ShapeError) { a.reshape(10, 10) }
  end

  def test_reshape_bang_leaves_the_array_untouched_when_it_raises
    ones = [1] * (CUMO_NA_MAX_DIMENSION + 1)
    a = Cumo::DFloat.new(1).seq

    assert_raise(Cumo::NArray::DimensionError) { a.reshape!(*ones) }
    assert_equal([1], a.shape)
    assert_equal([0.0], a.to_a)
  end

  def test_reshape_bang_leaves_a_view_untouched_when_it_raises
    ones = [1] * (CUMO_NA_MAX_DIMENSION - 1)
    v = Cumo::DFloat.new(6).seq[0..5]

    assert_raise(Cumo::NArray::DimensionError) { v.reshape!(2, 3, *ones) }
    assert_equal([6], v.shape)
    assert_equal([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], v.to_a)
  end

  def test_marshal_load_leaves_the_array_untouched_on_an_overflowing_shape
    a = Cumo::DFloat.new(2).seq

    assert_raise(RangeError) { a.marshal_load([1, [2**40, 2**40, 8], 0, ""]) }
    assert_equal([2], a.shape)
    assert_equal([0.0, 1.0], a.to_a)
  end

  def test_marshal_load_rejects_a_frozen_narray
    a = Cumo::DFloat.new(2).seq.freeze
    payload = Cumo::DFloat.new(4, 5).seq.marshal_dump

    assert_raise(RuntimeError) { a.marshal_load(payload) }
    assert_equal([2], a.shape)
    assert_equal([0.0, 1.0], a.to_a)
  end

  def test_reshape_bang_rejects_a_frozen_narray
    a = Cumo::DFloat.new(2, 3).seq.freeze

    assert_raise(RuntimeError) { a.reshape!(6) }
    assert_equal([2, 3], a.shape)
  end

  def test_reshape_keeps_the_shape_buffer_off_the_machine_stack
    ones = [1] * 1000
    a = Cumo::DFloat.new(1).seq

    assert_raise(Cumo::NArray::DimensionError) { a.reshape(*ones) }
    assert_raise(Cumo::NArray::DimensionError) { a.reshape!(*ones) }
    assert_equal([1], a.shape)
  end
end
