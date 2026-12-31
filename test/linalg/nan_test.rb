# frozen_string_literal: true

require_relative "linalg_test_helper"

class LinalgNaNTest < Test::Unit::TestCase
  include LinalgTestHelper

  setup do
    omit("built without cuSOLVER") unless Cumo::CUDA::Cusolver.available?
  end

  TYPES = [Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex].freeze
  PLAIN = %i[lu_fact lu inv det slogdet cond svd svdvals matrix_rank pinv orth null_space eig eigvals].freeze
  RAISING = PLAIN.to_h { |method| [method, ->(a) { Cumo::Linalg.public_send(method, a) }] }.merge(
    solve: ->(a) { Cumo::Linalg.solve(a, a.class.ones(a.shape[0])) },
    lstsq: ->(a) { Cumo::Linalg.lstsq(a, a.class.ones(a.shape[0])) },
    cond_of_the_1_norm: ->(a) { Cumo::Linalg.cond(a, 1) },
    expm_of_an_order: ->(a) { Cumo::Linalg.expm(a, 3) },
    matrix_power_to_minus_one: ->(a) { Cumo::Linalg.matrix_power(a, -1) }
  ).freeze

  def matrix_with(type, size, value, *index)
    a = (type.eye(size) * (size + 1)) + (type.ones(size, size) / 2)
    a[*index] = value
    a
  end

  def positions(size)
    [[0, 0], [size / 2, size - 1], [size - 1, 0], [size - 1, size - 1]].uniq
  end

  def assert_refuses_nan(message, &)
    error = assert_raise(Cumo::Linalg::LapackError, message, &)
    assert_equal('input array a must not contain NaN', error.message, message)
  end

  def nan?(x)
    x.respond_to?(:isnan) && x.isnan.any?
  end

  RAISING.each do |name, call|
    test "#{name} raises for a matrix with a NaN" do
      omit("cuSOLVER has no cusolverDnXgeev") if name.start_with?('eig') && !Cumo::CUDA::Cusolver.respond_to?(:geev, true)
      TYPES.each do |type|
        [1, 2, 3, 40].each do |size|
          positions(size).each do |index|
            assert_refuses_nan("#{type} #{size} #{index}") { call.call(matrix_with(type, size, Float::NAN, *index)) }
          end
        end
      end
    end
  end

  test "a NaN in a matrix that is not square" do
    [[2, 5], [5, 2]].each do |m, n|
      [[0, 0], [1, 1], [m - 1, n - 1]].each do |index|
        a = Cumo::DFloat.new(m, n).seq
        a[*index] = Float::NAN
        %i[lu_fact lu svd svdvals matrix_rank pinv orth null_space].each do |method|
          assert_refuses_nan("#{method} #{[m, n]} #{index}") { Cumo::Linalg.public_send(method, a) }
        end
        assert_refuses_nan("lstsq #{[m, n]} #{index}") { Cumo::Linalg.lstsq(a, Cumo::DFloat.ones(m)) }
      end
    end
  end

  test "a NaN in the imaginary part alone" do
    [Cumo::SComplex, Cumo::DComplex].each do |type|
      [[1, 2], [1, 1]].each do |index|
        a = matrix_with(type, 3, Complex(1, Float::NAN), *index)
        %i[inv det svdvals cho_fact].each do |method|
          assert_refuses_nan("#{method} #{type} #{index}") { Cumo::Linalg.public_send(method, a) }
        end
      end
    end
  end

  test "cho_fact and ldl raise for a NaN on the diagonal" do
    TYPES.each do |type|
      [1, 2, 40].each do |size|
        a = matrix_with(type, size, Float::NAN, size - 1, size - 1)
        %w[U L].each do |uplo|
          assert_refuses_nan("#{type} #{size}") { Cumo::Linalg.cho_fact(a, uplo: uplo) }
          assert_refuses_nan("#{type} #{size}") { Cumo::Linalg.ldl(a, uplo: uplo, hermitian: false) }
        end
      end
    end
  end

  test "cho_fact and ldl look at the uplo triangle only" do
    TYPES.each do |type|
      [2, 3, 40, 900].each do |size|
        good = matrix_with(type, size, size + 2, 0, 0)
        [['U', [0, size - 1], [size - 1, 0]], ['L', [size - 1, 0], [0, size - 1]]].each do |uplo, used, unused|
          bad = good.dup
          bad[*used] = Float::NAN
          assert_refuses_nan("#{type} #{size} #{uplo}") { Cumo::Linalg.cho_fact(bad, uplo: uplo) }
          assert_refuses_nan("#{type} #{size} #{uplo}") { Cumo::Linalg.ldl(bad, uplo: uplo, hermitian: false) }

          fine = good.dup
          fine[*unused] = Float::NAN
          factor, expected = [fine, good].map { |a| Cumo::Linalg.cho_fact(a, uplo: uplo) }.map { |c| uplo == 'U' ? c.triu : c.tril }
          assert_true(factor.eq(expected).all?, "#{type} #{size} #{uplo}")
          next if size > 40

          assert_true(Cumo::Linalg.ldl(fine, uplo: uplo, hermitian: false).none? { |x| nan?(x) }, "#{type} #{size} #{uplo}")
        end
      end
    end
  end

  test "ldl of a Hermitian matrix" do
    a = matrix_with(Cumo::DComplex, 3, 1i, 0, 2)
    a[2, 0] = -1i
    begin
      Cumo::Linalg.ldl(a)
    rescue NotImplementedError
      omit("cuSOLVER has no cusolverDnXhetrf")
    end
    [[0, 2], [1, 1]].each do |index|
      [Float::NAN, Complex(1, Float::NAN)].each do |value|
        bad = a.dup
        bad[*index] = value
        assert_refuses_nan("#{index} #{value}") { Cumo::Linalg.ldl(bad) }
      end
    end
    a[2, 0] = Float::NAN
    assert_true(Cumo::Linalg.ldl(a).none? { |x| nan?(x) })
  end

  test "a matrix without a NaN is computed after one with a NaN" do
    good = Cumo::DFloat[[2, 0], [0, 4]]
    bad = Cumo::DFloat[[2, Float::NAN], [0, 4]]
    methods = %i[inv det cho_fact svdvals ldl]
    methods << :eigvals if Cumo::CUDA::Cusolver.respond_to?(:geev, true)
    methods.each do |method|
      assert_refuses_nan(method.to_s) { Cumo::Linalg.public_send(method, bad) }
      assert_nothing_raised(method.to_s) { Cumo::Linalg.public_send(method, good) }
    end
    assert_equal([[0.5, 0.0], [0.0, 0.25]], Cumo::Linalg.inv(good).to_a)
  end

  test "an infinite element is no NaN" do
    a = Cumo::DFloat[[Float::INFINITY, 0], [0, 2]]
    assert_nothing_raised { Cumo::Linalg.cho_fact(a) }
    assert_equal(Float::INFINITY, Cumo::Linalg.det(a))
  end

  test "norm answers NaN where svdvals raises" do
    TYPES.each do |type|
      [1, 2, 3, 40].each do |size|
        positions(size).each do |index|
          a = matrix_with(type, size, Float::NAN, *index)
          [2, -2, 'nuc', 1, -1, 'inf', '-inf', 'fro', nil].each do |ord|
            assert_true(Cumo::Linalg.norm(a, ord).nan?, "#{type} #{size} #{index} #{ord}")
          end
        end
      end
    end
  end

  test "a NaN in the right-hand side or in the factors goes on into the answer" do
    a = Cumo::DFloat[[4, 1], [1, 3]]
    b = Cumo::DFloat[1, Float::NAN]
    lu, piv = Cumo::Linalg.lu_fact(a)
    factor = Cumo::Linalg.cho_fact(a)
    assert_true(nan?(Cumo::Linalg.solve(a, b)))
    assert_true(nan?(Cumo::Linalg.lstsq(a, b)[0]))
    assert_true(nan?(Cumo::Linalg.lu_solve(lu, piv, b)))
    assert_true(nan?(Cumo::Linalg.cho_solve(factor, b)))
    lu[0, 1] = Float::NAN
    assert_true(nan?(Cumo::Linalg.lu_solve(lu, piv, Cumo::DFloat[1, 2])))
    assert_true(nan?(Cumo::Linalg.lu_inv(lu, piv)))
    factor[0, 1] = Float::NAN
    assert_true(nan?(Cumo::Linalg.cho_solve(factor, Cumo::DFloat[1, 2])))
    assert_true(nan?(Cumo::Linalg.cho_inv(factor)))
  end

  test "cholesky, qr, eigh and expm answer NaN for a matrix with a NaN" do
    a = Cumo::DFloat[[4, Float::NAN], [Float::NAN, 3]]
    assert_true(nan?(Cumo::Linalg.cholesky(a)))
    assert_true(nan?(Cumo::Linalg.qr(a)[1]))
    assert_true(nan?(Cumo::Linalg.eigh(a)[0]))
    assert_true(nan?(Cumo::Linalg.expm(a)))
  end
end
