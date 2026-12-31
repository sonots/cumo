# frozen_string_literal: true

require 'cumo'

# Provide compatibility layers with numo/linalg
module Cumo
  # Blas.gemm for code that calls it, defined by requiring cumo/linalg. Its
  # options are those of NArray#gemm, not those of Numo::Linalg::Blas.
  module Blas
    class << self
      # Calls a.gemm with the rest of the arguments.
      def gemm(a, *, **)
        a.gemm(*, **)
      end
    end
  end

  # Linear algebra on the GPU, with 32 of the functions of Numo::Linalg from
  # numo-linalg-alt under the same names and arguments. The README lists the
  # main differences.
  module Linalg
    # Raised where Numo::Linalg raises Numo::Linalg::LapackError.
    class LapackError < StandardError; end

    BLAS_CLASSES = { s: SFloat, d: DFloat, c: SComplex, z: DComplex }.freeze
    INTEGER_CLASSES = [Bit, Int64, Int32, Int16, Int8, UInt64, UInt32, UInt16, UInt8].freeze
    COMPLEX_CHARS = %w[c z].freeze
    SINGLE_CHARS = %w[n s].freeze
    PADE_COEFFICIENTS = {
      3 => [
        120.0,
        60.0,
        12.0,
        1.0
      ],
      5 => [
        30240.0,
        15120.0,
        3360.0,
        420.0,
        30.0,
        1.0
      ],
      7 => [
        17297280.0,
        8648640.0,
        1995840.0,
        277200.0,
        25200.0,
        1512.0,
        56.0,
        1.0
      ],
      9 => [
        17643225600.0,
        8821612800.0,
        2075673600.0,
        302702400.0,
        30270240.0,
        2162160.0,
        110880.0,
        3960.0,
        90.0,
        1.0
      ],
      13 => [
        64764752532480000.0,
        32382376266240000.0,
        7771770303897600.0,
        1187353796428800.0,
        129060195264000.0,
        10559470521600.0,
        670442572800.0,
        33522128640.0,
        1323241920.0,
        40840800.0,
        960960.0,
        16380.0,
        182.0,
        1.0
      ]
    }.freeze
    PADE_THETAS = {
      3 => 1.495585217958292e-2,
      5 => 2.539398330063230e-1,
      7 => 9.504178996162932e-1,
      9 => 2.097847961257068,
      13 => 4.25
    }.freeze
    PADE_ERROR_COEFFICIENTS = {
      3 => 100800.0,
      5 => 10059033600.0,
      7 => 4487938430976000.0,
      9 => 5_914_384_781_877_411_840_000.0,
      13 => 113_250_775_606_021_113_483_283_660_800_000_000.0
    }.freeze
    POTRF_UPPER_FILL_BELOW = 32
    DFLOAT_POTRF_UPPER_FILL_BELOW = 800
    private_constant :BLAS_CLASSES, :INTEGER_CLASSES, :COMPLEX_CHARS, :SINGLE_CHARS, :PADE_COEFFICIENTS, :PADE_THETAS, :PADE_ERROR_COEFFICIENTS
    private_constant :POTRF_UPPER_FILL_BELOW, :DFLOAT_POTRF_UPPER_FILL_BELOW

    module_function

    # Returns the BLAS and LAPACK type the arrays are computed in: 's' for
    # SFloat, 'd' for DFloat, 'c' for SComplex and 'z' for DComplex. Integers
    # and Bit are computed in DFloat.
    #
    # @param args [Array<Cumo::NArray, Array>]
    # @return [String]
    # @raise [TypeError] if none of the arrays has such a type, or one is
    #   HFloat or BFloat
    def blas_char(*args)
      type = 'n'
      args.each do |arg|
        arg = NArray.asarray(arg) if arg.is_a?(Array)
        klass = arg.class
        raise TypeError, 'invalid data type for BLAS/LAPACK' if [HFloat, BFloat].include?(klass)

        if INTEGER_CLASSES.include?(klass)
          type = 'd' if type == 'n'
        elsif klass == DFloat
          type = COMPLEX_CHARS.include?(type) ? 'z' : 'd'
        elsif klass == SFloat
          type = 's' if type == 'n'
        elsif klass == DComplex
          type = 'z'
        elsif klass == SComplex
          if SINGLE_CHARS.include?(type)
            type = 'c'
          elsif type == 'd'
            type = 'z'
          end
        end
      end
      raise TypeError, 'invalid data type for BLAS/LAPACK' if type == 'n'

      type
    end

    # Returns the dot product of two vectors, a matrix and a vector, or two
    # matrices. The dot product of two vectors is a Float or a Complex, which
    # waits for the GPU.
    #
    # @param a [Cumo::NArray, Array] 1- or 2-dimensional
    # @param b [Cumo::NArray, Array] 1- or 2-dimensional
    # @return [Cumo::NArray, Float, Complex]
    def dot(a, b)
      a, b = cast_to_blas_class(a, b)
      if a.ndim == 1
        if b.ndim == 1
          check_dot(a, b)
          return to_ruby(a.mulsum(b))
        end
        check_gemv(b, a, trans: true)
      elsif b.ndim == 1
        check_gemv(a, b)
      else
        check_gemm(a, b)
      end
      a.dot(b)
    end

    # Returns the product of two matrices.
    #
    # @param a [Cumo::NArray, Array] 2-dimensional
    # @param b [Cumo::NArray, Array] 2-dimensional
    # @return [Cumo::NArray]
    def matmul(a, b)
      a, b = cast_to_blas_class(a, b)
      check_gemm(a, b)
      a.dot(b)
    end

    # Computes the LU factorization of a matrix with partial pivoting,
    # A = P L U, as LAPACK's getrf does.
    #
    # @param a [Cumo::NArray] 2-dimensional
    # @return [Array<Cumo::NArray, Cumo::Int32>] the factors L and U in one
    #   matrix, the unit diagonal of L left out, and the 1-based pivot indices
    # @raise [LapackError] if the matrix has a NaN
    def lu_fact(a)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2

      lu, ipiv, info = getrf(BLAS_CLASSES[blas_char(a).to_sym], a)
      warn_singular_factor(info) if info.positive?

      [from_column_major(lu), Int32.cast(ipiv)]
    end

    # Solves A X = B, A^T X = B or A^H X = B from the LU factorization of A
    # that lu_fact returns.
    #
    # @param lu [Cumo::NArray] the square matrix of factors
    # @param ipiv [Cumo::NArray] the 1-based pivot indices
    # @param b [Cumo::NArray] 1- or 2-dimensional
    # @param trans [String] 'N', 'T' or 'C'
    # @return [Cumo::NArray] X, of the shape of b
    def lu_solve(lu, ipiv, b, trans: 'N')
      raise NArray::ShapeError, 'input array lu must be 2-dimensional' if lu.ndim != 2
      raise NArray::ShapeError, 'input array lu must be square' if lu.shape[0] != lu.shape[1]
      raise NArray::ShapeError, "incompatible dimensions: lu.shape[0] = #{lu.shape[0]} != b.shape[0] = #{b.shape[0]}" if lu.shape[0] != b.shape[0]
      raise ArgumentError, 'trans must be "N", "T", or "C"' unless %w[N T C].include?(trans)

      klass = BLAS_CLASSES[blas_char(lu).to_sym]
      n = lu.shape[0]
      ipiv = pivots(ipiv, n)
      raise ArgumentError, 'input array b must be 1 or 2-dimensional' unless [1, 2].include?(b.ndim)

      factors = to_column_major(klass, lu)
      x = getrs(klass, factors, ipiv, b, trans)
      release(factors)
      x
    end

    # Computes the LU factorization of a matrix and returns its separate
    # factors, as scipy.linalg.lu does.
    #
    # @param a [Cumo::NArray] 2-dimensional, of shape [m, n]
    # @param permute_l [Boolean] whether to return P L in place of P and L
    # @return [Array<Cumo::NArray>] P, L and U, or P L and U
    # @raise [LapackError] if the matrix has a NaN
    def lu(a, permute_l: false)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2

      m, n = a.shape
      k = [m, n].min
      if k.zero?
        klass = BLAS_CLASSES[blas_char(a).to_sym]
        l = klass.new(m, k)
        u = klass.new(k, n)
        return permute_l ? [l, u] : [identity(a.class, m), l, u]
      end

      lu, piv = lu_fact(a)
      l = lu[true, 0...k].tril.tap { |x| x[x.diag_indices] = 1 }
      u = lu[0...k, true].triu
      release(lu)
      columns = (0...m).to_a
      piv.to_a.each_with_index { |i, j| columns[i - 1], columns[j] = columns[j], columns[i - 1] }
      eye = identity(a.class, m)
      perm = eye[true, columns].dup
      release(eye)
      return [perm, l, u] unless permute_l

      pl = perm.dot(l)
      release(perm, l)
      [pl, u]
    end

    # Computes the inverse of a matrix from the LU factorization lu_fact
    # returns.
    #
    # @param lu [Cumo::NArray] the square matrix of factors
    # @param ipiv [Cumo::NArray] the 1-based pivot indices
    # @return [Cumo::NArray]
    # @raise [LapackError] if the matrix is singular
    def lu_inv(lu, ipiv)
      lu = NArray.asarray(lu) unless lu.is_a?(NArray)
      bchr = blas_char(lu)
      klass = BLAS_CLASSES[bchr.to_sym]
      raise ArgumentError, 'input array a must be 2-dimensional' if lu.ndim != 2
      raise ArgumentError, 'input array a must be square' if lu.shape[0] != lu.shape[1]

      n = lu.shape[0]
      ipiv = pivots(ipiv, n)
      return klass.new(0, 0) if n.zero?

      lu = to_column_major(klass, lu)
      raise LapackError, 'the matrix is singular and its inverse could not be computed' if singular?(lu)

      x = invert(klass, lu, ipiv)
      release(lu)
      x
    end

    # Solves A X = B for a square matrix A.
    #
    # @param a [Cumo::NArray] the square matrix
    # @param b [Cumo::NArray] 1- or 2-dimensional
    # @param driver [String] accepted and ignored, as numo-linalg-alt does
    # @param uplo [String] accepted and ignored, as numo-linalg-alt does
    # @return [Cumo::NArray] X, of the shape of b
    # @raise [LapackError] if a has a NaN
    def solve(a, b, driver: 'gen', uplo: 'U')
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, 'input array a must be square' if a.shape[0] != a.shape[1]

      klass = BLAS_CLASSES[blas_char(a, b).to_sym]
      b = NArray.asarray(b) unless b.is_a?(NArray)
      raise ArgumentError, 'input array b must be 1- or 2-dimensional' unless [1, 2].include?(b.ndim)

      n = a.shape[0]
      raise NArray::ShapeError, "shape1[1](=#{n}) != shape2[0](=#{b.shape[0]})" if b.shape[0] != n

      gesv(klass, a, b)
    end

    # Computes the inverse of a square matrix.
    #
    # @param a [Cumo::NArray] the square matrix
    # @param driver [String] accepted and ignored, as numo-linalg-alt does
    # @param uplo [String] accepted and ignored, as numo-linalg-alt does
    # @return [Cumo::NArray]
    # @raise [LapackError] if the matrix is singular or has a NaN
    def inv(a, driver: 'getrf', uplo: 'U')
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, 'input array a must be square' if a.shape[0] != a.shape[1]

      klass = BLAS_CLASSES[blas_char(a).to_sym]
      lu, ipiv, info = getrf(klass, a)
      raise LapackError, 'The matrix is singular, and the inverse matrix could not be computed.' if info.positive?

      x = invert(klass, lu, ipiv, check_pivots: false)
      release(lu)
      x
    end

    # Computes the Cholesky factorization of a Hermitian positive definite
    # matrix, A = U^H U or A = L L^H.
    #
    # @param a [Cumo::NArray] the square matrix
    # @param uplo [String] 'U' for the upper factor, 'L' for the lower
    # @return [Cumo::NArray] the factor, with zeros in the other triangle
    def cholesky(a, uplo: 'U')
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, 'input array a must be square' if a.shape[0] != a.shape[1]

      klass = BLAS_CLASSES[blas_char(a).to_sym]
      fill = lapack_uplo(uplo)
      raise ArgumentError, "invalid uplo: #{uplo}" unless %w[U L].include?(uplo)

      c, _info, transposed = potrf(klass, a, fill, read_info: false)
      factor = transposed ? c.transpose : c
      x = fill == 'U' ? factor.triu : factor.tril
      release(c)
      x
    end

    # Computes the Cholesky factorization of a Hermitian positive definite
    # matrix as LAPACK's potrf does, leaving the other triangle as it was.
    #
    # @param a [Cumo::NArray] the square matrix
    # @param uplo [String] 'U' for the upper factor, 'L' for the lower
    # @return [Cumo::NArray]
    # @raise [LapackError] if the matrix is not positive definite, or has a NaN
    #   in the uplo triangle
    def cho_fact(a, uplo: 'U')
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, 'input array a must be square' if a.shape[0] != a.shape[1]
      raise ArgumentError, 'uplo must be "U" or "L"' unless %w[U L].include?(uplo)

      bchr = blas_char(a)
      c, info, transposed = potrf(BLAS_CLASSES[bchr.to_sym], a, uplo)
      check_info(info, "#{bchr}potrf")
      if info.positive?
        raise LapackError,
              "the leading principal minor of order #{info} is not positive, " \
              'and the factorization could not be completed.'
      end

      transposed ? from_column_major(c) : c
    end

    # Computes the inverse of a Hermitian positive definite matrix from the
    # factor cho_fact returns, as LAPACK's potri does: only the uplo triangle
    # holds the inverse.
    #
    # @param a [Cumo::NArray] the factor
    # @param uplo [String] the triangle the factor is in
    # @return [Cumo::NArray]
    # @raise [LapackError] if the factor has a zero on its diagonal
    def cho_inv(a, uplo: 'U')
      a = NArray.asarray(a) unless a.is_a?(NArray)
      bchr = blas_char(a)
      klass = BLAS_CLASSES[bchr.to_sym]
      fill = lapack_uplo(uplo)
      raise ArgumentError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise ArgumentError, 'input array a must be square' if a.shape[0] != a.shape[1]

      return klass.new(0, 0) if a.empty?

      inv = to_column_major(klass, a)
      zero = inv.diagonal.eq(0).where.to_a.first
      unless zero.nil?
        raise LapackError,
              "the (#{zero}, #{zero})-th element of the factor U or L is zero, " \
              'and the inverse could not be computed.'
      end

      info = cusolver(:potri, inv, fill)
      check_info(info, "#{bchr}potri")

      from_column_major(inv)
    end

    # Solves A X = B from the Cholesky factor of A that cho_fact returns.
    #
    # @param a [Cumo::NArray] the factor
    # @param b [Cumo::NArray] 1- or 2-dimensional
    # @param uplo [String] the triangle the factor is in
    # @return [Cumo::NArray] X, of the shape of b
    def cho_solve(a, b, uplo: 'U')
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, 'input array a must be square' if a.shape[0] != a.shape[1]
      raise NArray::ShapeError, "incompatible dimensions: a.shape[0] = #{a.shape[0]} != b.shape[0] = #{b.shape[0]}" if a.shape[0] != b.shape[0]

      klass = BLAS_CLASSES[blas_char(a, b).to_sym]
      fill = lapack_uplo(uplo)
      raise ArgumentError, 'input array b must be 1- or 2-dimensional' unless [1, 2].include?(b.ndim)

      x = to_column_major(klass, b)
      factor = to_column_major(klass, a)
      cusolver(:potrs, factor, x, fill)
      release(factor)

      from_column_major(x)
    end

    # Computes the eigenvalues and eigenvectors of a Hermitian matrix, or of
    # the generalized problem A x = lambda B x with B positive definite. The
    # upper triangles are read. uplo: is accepted and ignored, as
    # numo-linalg-alt does. turbo: is ignored too, since syevd and sygvd of
    # cuSOLVER are used either way.
    #
    # @param a [Cumo::NArray] the square matrix
    # @param b [Cumo::NArray, nil] the square matrix B, or nil
    # @param vals_only [Boolean] whether to leave the eigenvectors out
    # @param vals_range [Range, Array, nil] the first and the last index of the
    #   eigenvalues to return, 0-based, in ascending order of the eigenvalues.
    #   Only the first and the last element of an Array are read.
    # @return [Array] the eigenvalues in ascending order, and the eigenvectors
    #   in the columns of a matrix, or nil
    def eigh(a, b = nil, vals_only: false, vals_range: nil, uplo: 'U', turbo: false)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, 'input array a must be square' if a.shape[0] != a.shape[1]

      b_given = !b.nil?
      raise NArray::ShapeError, 'input array b must be 2-dimensional' if b_given && b.ndim != 2
      raise NArray::ShapeError, 'input array b must be square' if b_given && b.shape[0] != b.shape[1]

      blas_char(b) if b_given
      klass = BLAS_CLASSES[blas_char(a).to_sym]
      n = a.shape[0]
      raise NArray::ShapeError, 'input array b must have the shape of a' if b_given && b.shape != a.shape

      il, iu = eigen_range(vals_range, n)
      w = ([SFloat, SComplex].include?(klass) ? SFloat : DFloat).new(n).fill(Float::NAN)
      v = to_column_major(klass, a)
      meig, info = if b_given
                     metric = to_column_major(klass, b)
                     cusolver(:sygvd, v, metric, w, !vals_only, il, iu).tap { release(metric) }
                   else
                     cusolver(:syevd, v, w, !vals_only, il, iu)
                   end
      check_info(info, b_given ? 'sygvd' : 'syevd')

      vals = il ? w[0...meig].dup : w
      return [vals, from_column_major(v)] unless vals_only || il

      vecs = vals_only ? nil : v.transpose[true, 0...meig].dup
      release(v)
      [vals, vecs]
    end

    # Computes the eigenvalues of a Hermitian matrix, or of the generalized
    # problem A x = lambda B x.
    #
    # @return [Cumo::NArray] the eigenvalues in ascending order
    def eigvalsh(a, b = nil, vals_range: nil, uplo: 'U', turbo: false)
      eigh(a, b, vals_only: true, vals_range: vals_range, uplo: uplo, turbo: turbo)[0]
    end

    # Computes the eigenvalues and the right and left eigenvectors of a
    # general square matrix with cuSOLVER's geev. cuSOLVER has no left
    # eigenvectors, so they are the right eigenvectors of the conjugate
    # transpose, whose eigenvalues are matched to the eigenvalues of the
    # matrix. For an eigenvalue that is ill-conditioned, as in a defective
    # matrix, the left eigenvector then belongs to an eigenvalue that
    # differs from the one returned by about its rounding error.
    #
    # @param a [Cumo::NArray] the square matrix
    # @param left [Boolean] whether to compute the left eigenvectors
    # @param right [Boolean] whether to compute the right eigenvectors
    # @return [Array] the eigenvalues, which are complex, and the left and
    #   the right eigenvectors, each nil when not computed and complex only
    #   when an eigenvalue is
    # @raise [LapackError] if the matrix has a NaN, or the eigenvalues do not
    #   converge
    # @raise [NotImplementedError] if the cuSOLVER Cumo is built with has no
    #   cusolverDnXgeev, which CUDA has from 12.6 Update 2
    def eig(a, left: false, right: true)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise ArgumentError, 'input array a must be square' if a.shape[0] != a.shape[1]

      w, vr = geev(a, right)
      [w, left ? left_eigenvectors(a, w) : nil, vr]
    end

    # Computes the Bunch-Kaufman decomposition of a symmetric or Hermitian
    # matrix, A = U D U^T or A = L D L^T, with U^H and L^H for a Hermitian
    # one, where U or L is a permuted unit triangular matrix and D is block
    # diagonal with blocks of order 1 and 2.
    #
    # @param a [Cumo::NArray] the square matrix, of which only the uplo
    #   triangle is read
    # @param uplo [String] 'U' or 'L'
    # @param hermitian [Boolean] whether a complex matrix is Hermitian rather
    #   than symmetric
    # @return [Array] the permuted triangular factor, D, and the
    #   permutation, a Cumo::Int32, that makes the factor triangular
    # @raise [LapackError] if the matrix has a NaN in the uplo triangle
    # @raise [NotImplementedError] for a Hermitian complex matrix if the
    #   cuSOLVER Cumo is built with has no cusolverDnXhetrf, which CUDA has
    #   from 13.4
    def ldl(a, uplo: 'U', hermitian: true)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, 'input array a must be square' if a.shape[0] != a.shape[1]

      bchr = blas_char(a)
      klass = BLAS_CLASSES[bchr.to_sym]
      uplo = lapack_uplo(uplo)
      return [klass.new(0, 0), klass.new(0, 0), Int32.new(0)] if a.shape[0].zero?

      lud = to_column_major(klass, a)
      ipiv, info = cusolver(:sytrf, lud, uplo, hermitian)
      fnc = %w[c z].include?(bchr) && hermitian ? "#{bchr}hetrf" : "#{bchr}sytrf"
      check_info(info, fnc)
      if info.positive?
        warn("the factorization has been completed, but the D[#{info - 1}, #{info - 1}] is " \
             'exactly zero, indicating that the block diagonal matrix is singular.')
      end
      ldl_factors(from_column_major(lud), ipiv.to_a, uplo, hermitian)
    end

    # Computes the eigenvalues of a general square matrix.
    #
    # @param a [Cumo::NArray] the square matrix
    # @return [Cumo::SComplex, Cumo::DComplex]
    # @raise [LapackError] if the matrix has a NaN, or the eigenvalues do not
    #   converge
    # @raise [NotImplementedError] if the cuSOLVER Cumo is built with has no
    #   cusolverDnXgeev, which CUDA has from 12.6 Update 2
    def eigvals(a)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, 'input array a must be square' if a.shape[0] != a.shape[1]

      geev(a, false)[0]
    end

    # Computes the singular value decomposition A = U S V^H.
    #
    # @param a [Cumo::NArray] 2-dimensional, of shape [m, n]
    # @param driver [String] 'svd' or 'sdd', which both run cuSOLVER's gesvd
    # @param job [String] 'A' for U of shape [m, m] and V^H of [n, n], 'S' for
    #   [m, k] and [k, n] with k = min(m, n), 'N' for neither
    # @return [Array] the singular values in descending order, U and V^H, or
    #   nil in place of U and V^H for job 'N'
    # @raise [LapackError] if the matrix has a NaN, or the decomposition does not
    #   converge
    def svd(a, driver: 'svd', job: 'A')
      raise ArgumentError, "invalid job: #{job}" unless /^[ASN]/i.match?(job.to_s)

      svd_call(a, driver, job, 'the did not converge')
    end

    # Computes the singular values of a matrix.
    #
    # @param a [Cumo::NArray] 2-dimensional
    # @param driver [String] 'sdd' or 'svd', which both run cuSOLVER's gesvd
    # @return [Cumo::NArray] the singular values in descending order
    # @raise [LapackError] if the matrix has a NaN, or the decomposition does not
    #   converge
    def svdvals(a, driver: 'sdd')
      svd_call(a, driver, 'N', 'the decomposition did not converge')[0]
    end

    # Computes the rank of a matrix, the number of its singular values above
    # tol.
    #
    # @param a [Cumo::NArray]
    # @param tol [Float, nil] by default the largest singular value times the
    #   larger dimension times the machine epsilon
    # @param driver [String] passed to svdvals
    # @return [Integer]
    # @raise [LapackError] if the matrix has a NaN
    def matrix_rank(a, tol: nil, driver: 'svd')
      return to_ruby(a.ne(0).count_true).positive? ? 1 : 0 if a.ndim < 2

      s = svdvals(a, driver: driver)
      tol ||= s.max(axis: -1, keepdims: true) * (a.shape[-2..].max * s.class::EPSILON)
      to_ruby(s.gt(tol).count_true(axis: -1))
    end

    # Computes the Moore-Penrose pseudoinverse of a matrix from its singular
    # value decomposition.
    #
    # @param a [Cumo::NArray] 2-dimensional, of shape [m, n]
    # @param driver [String] passed to svd
    # @param rcond [Float, nil] singular values below rcond times the largest
    #   count as zero
    # @return [Cumo::NArray] of shape [n, m]
    # @raise [LapackError] if the matrix has a NaN, or the decomposition does not
    #   converge
    def pinv(a, driver: 'svd', rcond: nil)
      s, u, vh = svd(a, driver: driver, job: 'S')
      rcond = a.shape.max * s.class::EPSILON if rcond.nil?
      rank = count_above(s, rcond)
      return u.class.zeros(*a.shape.reverse) if rank.zero?

      u = u[true, 0...rank] / s[0...rank]
      u.dot(vh[0...rank, true]).conj.transpose.dup
    end

    # Computes an orthonormal basis of the range of a matrix.
    #
    # @param a [Cumo::NArray] 2-dimensional, of shape [m, n]
    # @param rcond [Float, nil] singular values below rcond times the largest
    #   count as zero
    # @return [Cumo::NArray] of shape [m, rank]
    # @raise [LapackError] if the matrix has a NaN, or the decomposition does not
    #   converge
    def orth(a, rcond: nil)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2

      s, u, = svd(a, driver: 'sdd', job: 'S')
      rank = numerical_rank(s, a, rcond)
      rank.zero? ? u.class.new(a.shape[0], 0) : u[true, 0...rank].dup
    end

    # Computes an orthonormal basis of the null space of a matrix.
    #
    # @param a [Cumo::NArray] 2-dimensional, of shape [m, n]
    # @param rcond [Float, nil] singular values below rcond times the largest
    #   count as zero
    # @return [Cumo::NArray] of shape [n, n - rank]
    # @raise [LapackError] if the matrix has a NaN, or the decomposition does not
    #   converge
    def null_space(a, rcond: nil)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2

      s, _u, vt = svd(a, driver: 'sdd', job: a.shape[0] >= a.shape[1] ? 'S' : 'A')
      rank = numerical_rank(s, a, rcond)
      n = vt.shape[0]
      rank == n ? vt.class.new(n, 0) : vt[rank...n, true].conj.transpose.dup
    end

    # Computes the norm of a vector or a matrix, or the norms of the vectors or
    # the matrices along the given axes.
    #
    #   |  ord  |  matrix norm           | vector norm                 |
    #   | ----- | ---------------------- | --------------------------- |
    #   |  nil  | Frobenius norm         | 2-norm                      |
    #   | 'fro' | Frobenius norm         |  -                          |
    #   | 'nuc' | nuclear norm           |  -                          |
    #   | 'inf' | x.abs.sum(axis:-1).max | x.abs.max                   |
    #   |    0  |  -                     | (x.ne 0).sum                |
    #   |    1  | x.abs.sum(axis:-2).max | same as below               |
    #   |    2  | 2-norm (max sing_vals) | same as below               |
    #   | other |  -                     | (x.abs**ord).sum**(1.0/ord) |
    #
    # An array with a NaN has a norm of NaN, except for ord 0, which counts a NaN
    # as one.
    #
    # Along an axis, the vector norms 1, 'inf' and '-inf' of an Int8, Int16 or
    # Int32 array are an Int64 array.
    #
    # @param a [Cumo::NArray, Array]
    # @param ord [String, Numeric, nil] the order of the norm
    # @param axis [Integer, Array, nil] one axis for vector norms or two for
    #   matrix norms; by default the whole array, which must be 1- or
    #   2-dimensional unless ord is nil
    # @param keepdims [Boolean] whether the normed axes are left with size one
    # @return [Float, Integer, Complex, Cumo::NArray] a scalar, which waits for
    #   the GPU, where numo-linalg-alt returns one
    def norm(a, ord = nil, axis: nil, keepdims: false)
      a = NArray.asarray(a) unless a.is_a?(NArray)
      return 0.0 if a.empty?

      blas_char(a)
      a = a.ndim.zero? ? a.reshape(1) : without_inplace(a)
      ord = norm_ord(ord)
      if axis.nil?
        norm = whole_norm(a, ord)
        return keepdims ? NArray.asarray(norm).reshape(*([1] * a.ndim)) : norm unless norm.nil?

        axis = Array.new(a.ndim) { |d| d }
      else
        axis = norm_axes(axis)
      end
      raise ArgumentError, "the number of dimensions of axis is inappropriate for the norm: #{axis.size}" unless [1, 2].include?(axis.size)
      raise ArgumentError, "axis is out of range: #{axis}" unless axis.all? { |ax| (-a.ndim...a.ndim).cover?(ax) }

      a = DFloat.cast(a) if a.is_a?(Bit)
      return vector_norm(a, ord || 2, axis[0], keepdims) if axis.size == 1

      axes = axis.map { |ax| ax.negative? ? ax + a.ndim : ax }
      raise ArgumentError, "invalid axis: #{axis}" if axes.uniq.size == 1

      norm = matrix_norm(a, ord || 'fro', *axes)
      return norm unless keepdims

      shape = a.shape.dup
      axes.each { |ax| shape[ax] = 1 }
      NArray.asarray(norm).reshape(*shape)
    end

    # Computes the condition number of a matrix, the norm of the matrix times
    # the norm of its inverse. For nil and 2, the ratio of its largest
    # singular value to its smallest.
    #
    # @param a [Cumo::NArray] 2-dimensional
    # @param ord [String, Numeric, nil] nil or 2, or -2 for the inverse ratio,
    #   or an ord of the matrix norm: 'fro', 'nuc', 1, -1, 'inf', '-inf' or
    #   an infinite Numeric
    # @return [Cumo::NArray, Float] zero-dimensional for nil, 2, -2 and 'fro',
    #   as numo-linalg-alt returns, and a Float for the others
    # @raise [LapackError] if the matrix has a NaN, or is singular and the ord needs
    #   its inverse
    def cond(a, ord = nil)
      if ord.nil? || ord == 2 || ord == -2
        svals = svdvals(a)
        return ord == -2 ? svals[false, -1] / svals[false, 0] : svals[false, 0] / svals[false, -1]
      end

      ord = norm_ord(ord)
      raise ArgumentError, "invalid ord: #{ord}" unless matrix_ord?(ord)

      inv_a = inv(a)
      value = norm(a, ord, axis: [-2, -1]) * norm(inv_a, ord, axis: [-2, -1])
      # inv raises for a NaN in a, so one here comes from an inverse that overflowed.
      value.is_a?(Float) && value.nan? ? Float::INFINITY : value
    end

    # Computes the least-squares solution to A x = b, the one of least norm
    # when A has less than full rank, from the singular value decomposition of
    # A, as LAPACK's gelsd does.
    #
    # @param a [Cumo::NArray] 2-dimensional, of shape [m, n]
    # @param b [Cumo::NArray] 1- or 2-dimensional, with m rows
    # @param driver [String] accepted and ignored, as numo-linalg-alt does
    # @param rcond [Float, nil] singular values not above rcond times the
    #   largest count as zero. nil, zero, a negative value and 1 or more give
    #   EPSILON / 2 of the class, the machine precision LAPACK's gelsd uses
    # @return [Array] x, the squared residuals when m > n and A has rank n,
    #   the rank, and the singular values
    # @raise [LapackError] if a has a NaN, or its decomposition does not converge
    def lstsq(a, b, driver: 'lsd', rcond: nil)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, "incompatible dimensions: a.shape[0] = #{a.shape[0]} != b.shape[0] = #{b.shape[0]}" if a.shape[0] != b.shape[0]

      bchr = blas_char(a)
      klass = BLAS_CLASSES[bchr.to_sym]
      raise ArgumentError, 'input array b must be 1 or 2-dimensional' unless [1, 2].include?(b.ndim)

      m, n = a.shape
      resid_class = m < n ? DFloat : b.class
      b = klass.cast(without_inplace(b))
      s, u, vt, info = gesvd(klass, a, 'S')
      check_info(info, "#{bchr}gelsd")
      raise LapackError, 'the algorithm for computing the SVD failed to converge' if info.positive?

      rcond = s.class::EPSILON / 2 if rcond.nil? || rcond <= 0 || rcond >= 1
      rank = count_above(s, rcond)
      x = if rank.zero?
            klass.zeros(n, *b.shape.drop(1))
          else
            c = u[true, 0...rank].conj.transpose.dot(b)
            c /= b.ndim == 1 ? s[0...rank] : s[0...rank][true, :new]
            vt[0...rank, true].conj.transpose.dot(c)
          end

      resids = if m > n && rank == n
                 r = klass.cast(a).dot(x) - b
                 to_ruby((r.abs**2).sum(axis: 0))
               else
                 resid_class[]
               end
      [x, resids, rank, s]
    end

    # Computes the QR factorization A = Q R.
    #
    # @param a [Cumo::NArray] 2-dimensional, of shape [m, n]
    # @param mode [String] 'reduce' for Q of shape [m, m] and R of [m, n],
    #   'r' for R alone, 'economic' for [m, k] and [k, n] with k = min(m, n),
    #   'raw' for the Householder vectors and their factors as LAPACK's geqrf
    #   returns them
    # @return [Array<Cumo::NArray>, Cumo::NArray] Q and R, R, or the vectors
    #   and the factors
    def qr(a, mode: 'reduce')
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise ArgumentError, "invalid mode: #{mode}" unless %w[reduce r economic raw].include?(mode)

      bchr = blas_char(a)
      klass = BLAS_CLASSES[bchr.to_sym]
      m, n = a.shape
      k = [m, n].min
      return empty_qr(klass, m, n, mode) if k.zero?

      buf = to_column_major(klass, a)
      tau = klass.new(k)
      cusolver(:geqrf, buf, tau)

      return [from_column_major(buf), tau] if mode == 'raw'

      r = m > n && mode == 'economic' ? buf.transpose[0...n, true].triu : buf.transpose.dup.triu!
      if mode == 'r'
        release(buf)
        return r
      end

      q = if m < n
            buf[0...m, true].dup
          elsif mode == 'economic'
            buf
          else
            klass.zeros(m, m).tap { |x| x[0...n, true] = buf }
          end
      cusolver(:orgqr, q, tau)
      release(buf) unless q.equal?(buf)
      release(tau)
      [from_column_major(q), r]
    end

    # Computes the determinant of a square matrix from its LU factorization.
    #
    # @param a [Cumo::NArray] the square matrix
    # @return [Float, Complex]
    # @raise [LapackError] if the matrix has a NaN
    def det(a)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, 'input array a must be square' if a.shape[0] != a.shape[1]

      bchr = blas_char(a)
      return one(bchr) if a.shape[0].zero?

      dg, sign, = lu_diagonal(BLAS_CLASSES[bchr.to_sym], a)
      to_ruby(dg.prod * sign)
    end

    # Computes the sign and the natural logarithm of the absolute value of the
    # determinant, which does not overflow where det does.
    #
    # @param a [Cumo::NArray] the square matrix
    # @return [Array] the sign, a Float or a Complex of absolute value 1, or 0
    #   for a singular matrix, and the logarithm, -Infinity for a singular
    #   matrix
    # @raise [LapackError] if the matrix has a NaN
    def slogdet(a)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2

      bchr = blas_char(a)
      return [one(bchr), 0.0] if a.shape == [0, 0]

      dg, sign, info = lu_diagonal(BLAS_CLASSES[bchr.to_sym], a)
      warn_singular_factor(info) if info.positive?
      return 0, -Float::INFINITY if to_ruby(dg.eq(0).count_true).positive?

      abs = dg.abs
      [to_ruby((dg / abs).prod * sign), to_ruby(NMath.log(abs).sum)]
    end

    # Computes the matrix exponential by scaling and squaring, choosing the
    # order of the Pade approximant and the number of squarings from the
    # 1-norms of powers of a by the algorithm of Al-Mohy and Higham (2009)
    # that scipy.linalg.expm uses. Given ord, it instead uses an approximant
    # of that order scaled by the largest element, as numo-linalg-alt does,
    # which loses accuracy once the 1-norm of a is large.
    #
    # @param a [Cumo::NArray] the square matrix
    # @param ord [Integer, nil] the order of the Pade approximant, chosen from
    #   a when nil
    # @return [Cumo::NArray] all NaN if a has a NaN and ord is nil
    # @raise [LapackError] if a has a NaN and ord is given
    def expm(a, ord = nil)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, 'input array a must be square' if a.shape[0] != a.shape[1]

      a = BLAS_CLASSES[blas_char(a).to_sym].cast(without_inplace(a))
      return a.dup if a.shape[0].zero?

      ord ? fixed_pade_expm(a, ord) : scaled_pade_expm(a)
    end

    # Computes a square matrix raised to an integer power.
    #
    # @param a [Cumo::NArray] the square matrix
    # @param n [Integer] the exponent, which may be negative
    # @return [Cumo::NArray]
    # @raise [LapackError] if n is negative and a is singular or has a NaN
    def matrix_power(a, n)
      raise NArray::ShapeError, 'input array a must be 2-dimensional' if a.ndim != 2
      raise NArray::ShapeError, 'input array a must be square' if a.shape[0] != a.shape[1]
      raise ArgumentError, "exponent n must be an integer: #{n}" unless n.is_a?(Integer)

      return identity(a.class, a.shape[0]) if n.zero?
      return a.dup if n == 1

      power(n.positive? ? BLAS_CLASSES[blas_char(a).to_sym].cast(a) : inv(a), n.abs)
    end

    def power(a, n)
      result = nil
      square = a
      while n.positive?
        result = result ? matmul(square, result) : square if n.odd?
        n >>= 1
        square = matmul(square, square) if n.positive?
      end
      result
    end

    def scaled_pade_expm(a)
      even, (norm, n4, n6, *corner_values) = even_powers(a, a, probes: corners(a))
      unless norm.finite?
        release(*even)
        return a.class.new(*a.shape).fill(Float::NAN) if norm.nan?
        raise FloatDomainError, 'Infinity' if a.isinf.any?

        raise FloatDomainError, "the 1-norm of the matrix overflows #{a.class}"
      end

      parts = nil
      parts = false if corner_values.size == 2 && corner_values.none?(&:zero?)
      triangle = lambda do
        parts = triangle_parts(a) || false if parts.nil?
        parts
      end
      x = adaptive_pade_expm(a, norm, even, [n4, n6], triangle)
      return x if x

      prescale = Math.log2(norm / PADE_THETAS[13]).ceil
      scaled = a * (0.5**prescale)
      x = adaptive_pade_expm(scaled, norm * (0.5**prescale), *even_powers(scaled), triangle, prescale)
      release(scaled)
      square_exp(x, prescale, triangle)
    end

    def even_powers(a, *also, probes: [])
      a2 = matmul(a, a)
      a4 = matmul(a2, a2)
      a6 = matmul(a4, a2)
      [[a2, a4, a6], onenorms(*also, a4, a6, probes: probes)]
    end

    def corners(a)
      return [] if a.shape[0] < 2

      [a[0, -1..], a[-1, 0..0]].map { |corner| magnitudes(corner) }
    end

    def adaptive_pade_expm(a, norm, even, norms, triangle, prescale = 0)
      a2, a4, a6 = even
      temporaries = even.dup
      n4, n6 = norms
      d4 = n4**0.25
      d6 = n6**(1.0 / 6)
      return unless d4.finite? && d6.finite?

      absolute = a.abs
      abs_a = DFloat.cast(absolute)
      release(absolute) unless abs_a.equal?(absolute)
      powers = [a.class.eye(a.shape[0]), a2, a4, a6]
      temporaries.push(abs_a, powers[0])
      eta1 = [d4, d6].max
      return pade_quotient(a, powers, 3) if eta1 < PADE_THETAS[3] && pade_ell(abs_a, norm, 3).zero?
      return pade_quotient(a, powers, 5) if eta1 < PADE_THETAS[5] && pade_ell(abs_a, norm, 5).zero?

      a8 = matmul(a6, a2)
      temporaries << a8
      d8 = onenorm(a8)**0.125
      return unless d8.finite?

      powers << a8
      eta3 = [d6, d8].max
      return pade_quotient(a, powers, 7) if eta3 < PADE_THETAS[7] && pade_ell(abs_a, norm, 7).zero?
      return pade_quotient(a, powers, 9) if eta3 < PADE_THETAS[9] && pade_ell(abs_a, norm, 9).zero?

      s = pade13_squarings(a4, a6, d6, d8)
      return unless s

      s += pade_ell(abs_a, norm, 13, s)
      x = pade13_quotient(a, powers, s)
      release(*temporaries)
      temporaries.clear
      square_exp(x, s, triangle, prescale)
    ensure
      release(*temporaries)
    end

    def pade_quotient(a, powers, m)
      b = PADE_COEFFICIENTS[m]
      terms = powers.first((m / 2) + 1).each_with_index
      odd = sum_and_release(terms.map { |x, i| b[(i * 2) + 1] * x })
      u = matmul(a, odd)
      release(odd)
      v = sum_and_release(terms.map { |x, i| b[i * 2] * x })
      quotient_and_release(u, v)
    end

    def pade13_quotient(a, powers, s)
      b = PADE_COEFFICIENTS[13]
      identity, a2, a4, a6 = powers
      b1 = a * (0.5**s)
      b2 = a2 * (0.5**(s * 2))
      b4 = a4 * (0.5**(s * 4))
      b6 = a6 * (0.5**(s * 6))
      u2 = product_and_release(b6, sum_and_release([b[13] * b6, b[11] * b4, b[9] * b2]))
      u = product_and_release(b1, sum_and_release([u2, b[7] * b6, b[5] * b4, b[3] * b2, b[1] * identity]))
      release(b1)
      v2 = product_and_release(b6, sum_and_release([b[12] * b6, b[10] * b4, b[8] * b2]))
      v = sum_and_release([v2, b[6] * b6, b[4] * b4, b[2] * b2, b[0] * identity])
      release(b2, b4, b6)
      quotient_and_release(u, v)
    end

    def quotient_and_release(u, v)
      difference = v - u
      total = v + u
      release(u, v)
      # The sums of a triangular matrix can overflow, and square_exp then
      # writes over the NaN.
      x = gesv(difference.class, difference, total, refuse_nan: false)
      release(difference, total)
      x
    end

    def product_and_release(a, b)
      x = matmul(a, b)
      release(b)
      x
    end

    def sum_and_release(terms)
      terms.reduce do |sum, term|
        total = sum + term
        release(sum, term)
        total
      end
    end

    def square_exp(x, times, triangle, base = 0)
      return x unless times.positive?

      parts = triangle.call
      return square_and_release(x, times) unless parts

      parts.last.negative? ? x.tril! : x.triu!
      fix_triangle(x, parts, times + base)
      (times - 1).downto(0) do |i|
        x = square_and_release(x, 1)
        fix_triangle(x, parts, i + base)
      end
      x
    end

    def triangle_parts(a)
      n = a.shape[0]
      rows = Int64.new(n, 1).seq
      columns = Int64.new(1, n).seq
      nonzero = a.ne(0)
      masks = [rows.lt(columns), rows.gt(columns)]
      sides = masks.map { |mask| nonzero & mask }
      counts = UInt64.vstack(sides.map { |side| side.count_true(axis: 1) }).to_a
      release(rows, columns, nonzero, *masks, *sides)
      upper, lower = counts.map(&:sum)
      return if upper.nonzero? && lower.nonzero?

      offset = upper.zero? ? -1 : 1
      [a.diagonal.to_a, n > 1 ? a.diagonal(offset).to_a : [], offset]
    end

    def fix_triangle(x, (diagonal, off_diagonal, offset), k)
      scale = 0.5**k
      lambdas = diagonal.map { |d| d * scale }
      x.diagonal.store(x.class.cast(lambdas.map { |l| scalar_exp(l) }))
      return if off_diagonal.empty?

      values = off_diagonal.each_with_index.map { |t, i| off_diagonal_exp(t * scale, lambdas[i], lambdas[i + 1]) }
      x.diagonal(offset).store(x.class.cast(values))
    end

    def off_diagonal_exp(t, lambda1, lambda2)
      return t if t.zero?

      a = (lambda1 + lambda2) * 0.5
      x = (lambda1 - lambda2) * 0.5
      value = t * scalar_exp(a) * sinch(x)
      return value if value.finite?

      x = -x if x.real.negative?
      log_sinch = x.abs < 0.0135 ? scalar_log(sinch(x)) : x + scalar_log((1 - scalar_exp(x * -2)) / (x * 2))
      (t / t.abs) * scalar_exp(Math.log(t.abs) + a + log_sinch)
    end

    def sinch(x)
      return (scalar_exp(x) - scalar_exp(-x)) / (x * 2) if x.abs >= 0.0135

      x2 = x * x
      1 + ((x2 / 6.0) * (1 + ((x2 / 20.0) * (1 + (x2 / 42.0)))))
    end

    def scalar_exp(z)
      z.is_a?(Complex) ? Complex.polar(Math.exp(z.real), z.imag) : Math.exp(z)
    end

    def scalar_log(z)
      z.is_a?(Complex) ? Complex(Math.log(z.abs), z.arg) : Math.log(z)
    end

    def square_and_release(x, times)
      times.times do
        y = matmul(x, x)
        release(x)
        x = y
      end
      x
    end

    def release(*arrays)
      arrays.each(&:free)
    end

    # Arithmetic on an array with the inplace flag overwrites it. A view does
    # not carry the flag.
    def without_inplace(a)
      a.inplace? ? a.view : a
    end

    def pade_ell(abs_a, norm, m, s = 0)
      power = (m * 2) + 1
      log2_power_norm = power_norm_log2(abs_a, power) || scaled_power_norm_log2(abs_a, norm, power)
      return 0 if log2_power_norm.infinite?

      log2_alpha = log2_power_norm - (s * m * 2) - Math.log2(norm) - Math.log2(PADE_ERROR_COEFFICIENTS[m])
      ((log2_alpha + 53) / (m * 2)).ceil.clamp(0..)
    end

    def scaled_power_norm_log2(abs_a, norm, power)
      scaled = abs_a / norm
      log2_power_norm = power_norm_log2(scaled, power)
      release(scaled)
      log2_power_norm + (power * Math.log2(norm))
    end

    def power_norm_log2(abs_a, power)
      v = DFloat.ones(abs_a.shape[0])
      power.times { v = v.dot(abs_a) }
      power_norm = to_ruby(v.max)
      Math.log2(power_norm) if power_norm.finite?
    end

    def fixed_pade_expm(a, ord)
      n = a.shape[0]
      norm = to_ruby(a.abs.max)
      n_sqr = norm.positive? ? [0, Math.log2(norm).to_i + 1].max : 0
      a *= 0.5**n_sqr
      x = a
      c = 0.5
      identity = a.class.eye(n)
      c_a = c * a
      nume = identity + c_a
      deno = identity - c_a
      (2..ord).each do |k|
        c *= (ord - k + 1).fdiv(k * ((ord * 2) - k + 1))
        x = matmul(a, x)
        c_x = c * x
        nume += c_x
        deno = k.even? ? deno + c_x : deno - c_x
      end
      a_expm = solve(deno, nume)
      n_sqr.times { a_expm = matmul(a_expm, a_expm) }
      a_expm
    end

    def pade13_squarings(a4, a6, d6, d8)
      s = squarings_for(d8)
      return s if d8 >= d6 || s == squarings_for(d6)

      a10 = matmul(a4, a6)
      d10 = onenorm(a10)**0.1
      release(a10)
      squarings_for(d10.clamp(d8, d6)) if d10.finite?
    end

    def squarings_for(eta)
      return 0 unless eta.positive?

      Math.log2(eta / PADE_THETAS[13]).ceil.clamp(0..)
    end

    def onenorm(a)
      onenorms(a).first
    end

    def onenorms(*mats, probes: [])
      sums = mats.map do |a|
        absolute = a.abs
        sum = absolute.sum(axis: 0)
        release(absolute)
        sum
      end
      sums = sums.first.class.vstack(sums)
      stats = sums.class.hstack([sums.sum(axis: 1), sums.max(axis: 1), *probes])
      values = stats.to_a
      release(stats)
      totals = values.shift(mats.size)
      maxes = values.shift(mats.size)
      totals.map.with_index { |total, i| total.nan? ? Float::NAN : maxes[i] } + values
    end

    def gesv(klass, a, b, refuse_nan: true)
      lu, ipiv, info = getrf(klass, a, refuse_nan: refuse_nan)
      if info.positive?
        release(lu)
        warn('the factorization has been completed, but the factor is singular, ' \
             'so the solution could not be computed.')
        return klass.new(*b.shape).store(b)
      end

      x = getrs(klass, lu, ipiv, b, 'N', check_pivots: false)
      release(lu)
      x
    end

    def getrf(klass, a, refuse_nan: true)
      lu = to_column_major(klass, a)
      ipiv, info = cusolver(:getrf, lu, refuse_nan)
      check_info(info, 'getrf')
      [lu, ipiv, info]
    end

    def check_info(info, routine)
      raise LapackError, 'input array a must not contain NaN' if info == :nan
      raise LapackError, "the #{-info}-th argument of #{routine} had illegal value" if info.negative?
    end

    def getrs(klass, lu, ipiv, b, trans, check_pivots: true)
      x = to_column_major(klass, b)
      cusolver(:getrs, lu, ipiv, x, trans, check_pivots)
      from_column_major(x)
    end

    def potrf(klass, a, uplo, read_info: true)
      n = a.shape[0]
      upper_below = klass == DFloat ? DFLOAT_POTRF_UPPER_FILL_BELOW : POTRF_UPPER_FILL_BELOW
      fill = n < upper_below ? 'U' : 'L'
      transposed = fill == uplo
      c = transposed ? to_column_major(klass, a) : klass.new(n, n).store(a)
      info = cusolver(:potrf, c, fill, read_info)
      [c, info, transposed]
    end

    def to_column_major(klass, x)
      x.ndim == 1 ? klass.new(*x.shape).store(x) : klass.new(*x.shape.reverse).store(x.transpose)
    end

    def from_column_major(x)
      return x if x.ndim == 1

      y = x.transpose.dup
      release(x)
      y
    end

    def identity(klass, n)
      return klass.new(0, 0) if n.zero?

      return klass.eye(n) unless klass == Bit

      bytes = UInt8.eye(n)
      Bit.cast(bytes).tap { release(bytes) }
    end

    def empty_qr(klass, m, n, mode)
      return [klass.new(m, n), klass.new(0)] if mode == 'raw'

      r = mode == 'economic' ? klass.new(0, n) : klass.new(m, n)
      return r if mode == 'r'

      q = mode == 'economic' ? klass.new(m, 0) : identity(klass, m)
      [q, r]
    end

    def svd_call(a, driver, job, not_converged)
      a = NArray.asarray(a) unless a.is_a?(NArray)
      bchr = blas_char(a)
      raise ArgumentError, "invalid driver: #{driver}" unless %w[svd sdd].include?(driver.to_s)

      fill = svd_job(job, driver.to_s)
      raise ArgumentError, 'input array must be 2-dimensional' if a.ndim != 2

      s, u, vt, info = gesvd(BLAS_CLASSES[bchr.to_sym], a, fill)
      check_info(info, "#{bchr}gesvd")
      raise LapackError, not_converged if info.positive?

      [s, u, vt]
    end

    def count_above(s, factor)
      s.empty? ? 0 : to_ruby(s.gt(s.max * factor).count_true)
    end

    def svd_job(job, driver)
      raise TypeError, "no implicit conversion of #{job.class} into String" unless job.is_a?(String)

      fill = job[0]
      return fill if %w[A S N].include?(fill)

      raise ArgumentError, driver == 'sdd' ? "jobz must be one of 'A', 'S', 'O', or 'N'" : "jobu must be 'A', 'S', 'O', or 'N'"
    end

    def gesvd(klass, a, job)
      m, n = a.shape
      tall = m >= n
      rows, cols = tall ? [m, n] : [n, m]
      complex = [SComplex, DComplex].include?(klass)
      buf = tall ? to_column_major(klass, a) : klass.new(m, n).store(a)
      if !tall && complex && job != 'N'
        conjugate = buf.conj
        release(buf)
        buf = conjugate
      end
      s = ([SFloat, SComplex].include?(klass) ? SFloat : DFloat).new(cols)
      u = vt = nil
      unless job == 'N'
        u_rows = job == 'A' ? rows : cols
        u = cols.zero? && u_rows.positive? ? klass.eye(rows) : klass.new(u_rows, rows)
        vt = klass.new(cols, cols)
      end
      info = cusolver(:gesvd, buf, s, u, vt, job)
      release(buf)
      return [s, nil, nil, info] if job == 'N'
      return [s, from_column_major(u), from_column_major(vt), info] if tall
      return [s, vt, u, info] unless complex

      vh = vt.conj
      uh = u.conj
      release(u, vt)
      [s, vh, uh, info]
    end

    def numerical_rank(s, a, rcond)
      count_above(s, rcond.nil? || rcond.negative? ? a.shape.max * s.class::EPSILON : rcond)
    end

    def whole_norm(a, ord)
      case a.ndim
      when 1
        frobenius(a) if ord.nil? || ord == 2
      when 2
        if ord.nil? || ord == 'fro'
          frobenius(a)
        elsif [1, Float::INFINITY].include?(ord)
          matrix_norm(to_float(a), ord, 0, 1)
        end
      else
        frobenius(a) if ord.nil?
      end
    end

    def frobenius(a)
      x = magnitudes(to_float(a))
      squares = to_ruby(x.mulsum(x))
      return squares if squares.nan?
      return Math.sqrt(squares) if squares.finite? && squares >= x.size * x.class::MIN / x.class::EPSILON

      x = x.abs
      scale = x.max
      largest = to_ruby(scale)
      return largest unless largest.positive? && largest.finite?

      scaled = x / scale
      to_ruby(NMath.sqrt(scaled.mulsum(scaled)) * scale)
    end

    def norm_axes(axis)
      case axis
      when Integer
        [axis]
      when Array, NArray
        axis.flatten.to_a
      else
        raise ArgumentError, "invalid axis: #{axis}"
      end
    end

    def vector_norm(a, ord, axis, keepdims)
      raise ArgumentError, "invalid ord: #{ord}" unless ord.is_a?(Numeric)

      norm = if ord.infinite?
               reduce_abs(a, ord.positive? ? :max : :min, axis: axis, keepdims: keepdims)
             elsif ord.zero?
               a.class.cast(a.ne(0)).sum(axis: axis, keepdims: keepdims)
             elsif ord == 1
               reduce_abs(a, :sum, axis: axis, keepdims: keepdims)
             elsif ord == 2
               x = magnitudes(to_float(a))
               NMath.sqrt(x.mulsum(x, axis: axis, keepdims: keepdims))
             else
               (to_float(a).abs**ord).sum(axis: axis, keepdims: keepdims)**1.fdiv(ord)
             end
      to_ruby(norm)
    end

    def norm_ord(ord)
      case ord
      when 'inf' then Float::INFINITY
      when '-inf' then -Float::INFINITY
      else ord
      end
    end

    def matrix_ord?(ord)
      case ord
      when 'fro', 'nuc', 2, -2, 1, -1 then true
      when Numeric then !ord.infinite?.nil?
      else false
      end
    end

    def matrix_norm(a, ord, r_axis, c_axis)
      raise ArgumentError, "invalid ord: #{ord}" unless matrix_ord?(ord)

      case ord
      when 'fro'
        x = magnitudes(to_float(a))
        sum = x.mulsum(x, axis: [r_axis, c_axis])
        NMath.sqrt(x.ndim == 2 ? DFloat.cast(sum) : sum)
      when 'nuc'
        to_ruby(stacked_svdvals(a, r_axis, c_axis).sum(axis: -1))
      when 2, -2
        s = stacked_svdvals(a, r_axis, c_axis)
        to_ruby(ord == 2 ? s.max(axis: -1) : s.min(axis: -1))
      when 1, -1
        sums = reduce_abs(a, :sum, axis: r_axis)
        c_axis -= 1 if c_axis > r_axis
        to_ruby(ord == 1 ? sums.max(axis: c_axis, nan: true) : sums.min(axis: c_axis, nan: true))
      else
        sums = reduce_abs(a, :sum, axis: c_axis)
        r_axis -= 1 if r_axis > c_axis
        to_ruby(ord.positive? ? sums.max(axis: r_axis, nan: true) : sums.min(axis: r_axis, nan: true))
      end
    end

    def stacked_svdvals(a, r_axis, c_axis)
      return svdvals_or_nan(a) if a.ndim == 2

      b = a.transpose(*((0...a.ndim).to_a - [r_axis, c_axis]), r_axis, c_axis)
      batch = b.shape[0...-2]
      count = batch.reduce(:*)
      rows, cols = b.shape[-2..]
      return batched_svdvals(b, batch, count) if batched_svd?(count, rows, cols)

      matrices = b.dup.reshape(count, rows, cols)
      s = nil
      matrices.shape[0].times do |i|
        vals = svdvals_or_nan(matrices[i, true, true])
        s ||= vals.class.zeros(matrices.shape[0], vals.size)
        s[i, true] = vals
      end
      s.reshape(*batch, s.shape[1])
    end

    # norm answers NaN for a matrix with a NaN, where svdvals raises.
    def svdvals_or_nan(a)
      bchr = blas_char(a)
      s, _u, _vt, info = gesvd(BLAS_CLASSES[bchr.to_sym], a, 'N')
      return s.fill(Float::NAN) if info == :nan

      check_info(info, "#{bchr}gesvd")
      raise LapackError, 'the decomposition did not converge' if info.positive?

      s
    end

    def batched_svd?(count, rows, cols)
      return false unless count.positive? && CUDA::Cusolver.available?

      limit = CUDA::Cusolver::BATCHED_SVD_MAX
      rows.between?(1, limit) && cols.between?(1, limit)
    end

    def batched_svdvals(b, batch, count)
      bchr = blas_char(b)
      rows, cols = b.shape[-2..]
      matrices = BLAS_CLASSES[bchr.to_sym].new(*b.shape).store(b).reshape!(count, rows, cols)
      zeros = matrices * 0
      poison = zeros.sum(axis: [1, 2]).abs.reshape!(count, 1)
      release(zeros)
      s = (%w[s c].include?(bchr) ? SFloat : DFloat).new(count, [rows, cols].min)
      info = cusolver(:gesvdj_batched, matrices, s)
      release(matrices)
      check_info(info, "#{bchr}gesvdjBatched")
      raise LapackError, 'the decomposition did not converge' if info.positive?

      checked = s + poison
      release(s, poison)
      checked.reshape!(*batch, checked.shape[1])
    end

    def reduce_abs(a, reduction, **)
      return a.__send__(:"abs_#{reduction}", **) if BLAS_CLASSES.value?(a.class)

      # The smallest value of a type has no absolute value in that type.
      a = Int64.cast(a) if [Int32, Int16, Int8].include?(a.class)
      a.abs.__send__(reduction, **)
    end

    def magnitudes(x)
      x.is_a?(SComplex) || x.is_a?(DComplex) ? x.abs : x
    end

    def to_float(a)
      INTEGER_CLASSES.include?(a.class) ? DFloat.cast(a) : a
    end

    def geev(a, vectors)
      bchr = blas_char(a)
      raise NotImplementedError, 'Cumo is built with a cuSOLVER that has no cusolverDnXgeev' if CUDA::Cusolver.available? && !CUDA::Cusolver.respond_to?(:geev, true)

      klass = BLAS_CLASSES[bchr.to_sym]
      n = a.shape[0]
      w = (%w[s c].include?(bchr) ? SComplex : DComplex).new(n)
      vr = vectors ? klass.new(n, n) : nil
      buf = to_column_major(klass, a)
      info = cusolver(:geev, buf, w, vr)
      release(buf)
      check_info(info, "#{bchr}geev")
      raise LapackError, 'the QR algorithm failed to compute all the eigenvalues.' if info.positive?
      return [w, nil] unless vectors

      vr = from_column_major(vr)
      return [w, vr] unless %w[s d].include?(bchr)

      vectors = unpack_eigenvectors(w, vr)
      release(vr) unless vectors.equal?(vr)
      [w, vectors]
    end

    def unpack_eigenvectors(w, v)
      ids = w.imag.gt(0).where
      return v if ids.empty?

      packed = w.class.cast(v)
      packed[true, ids].imag = v[true, ids + 1]
      packed[true, ids + 1] = packed[true, ids].conj
      packed
    end

    def left_eigenvectors(a, w)
      mu, y = geev(BLAS_CLASSES[blas_char(a).to_sym].cast(without_inplace(a)).conj.transpose, true)
      y.empty? ? y : y[true, match_eigenvalues(w, mu.conj)].dup
    end

    def match_eigenvalues(w, target)
      n = w.size
      dist = (w.reshape(n, 1) - target.reshape(1, n)).abs
      flat = dist.min_index(axis: 1)
      gaps = dist[flat].to_a
      nearest = (flat % n).to_a
      order = (0...n).sort_by { |i| gaps[i] }
      perm = Array.new(n)
      free = Array.new(n, true)
      order.each do |i|
        next unless free[nearest[i]]

        perm[i] = nearest[i]
        free[nearest[i]] = false
      end
      rows = order.select { |i| perm[i].nil? }
      return Int32.cast(perm) if rows.empty?

      cols = (0...n).select { |j| free[j] }
      sub = dist[rows, cols].to_a
      open = cols.each_index.to_a
      rows.each_with_index do |i, r|
        c = open.min_by { |k| sub[r][k] }
        perm[i] = cols[c]
        open.delete(c)
      end
      Int32.cast(perm)
    end

    def ldl_factors(lud, piv, uplo, hermitian)
      n = lud.shape[0]
      perm = Array.new(n) { |k| k }
      blocks = []
      swaps = []
      upper = uplo == 'U'
      pending = false
      (upper ? 0.upto(n - 1) : (n - 1).downto(0)).each do |k|
        other = upper ? k - 1 : k + 1
        if piv[k].positive?
          swaps << [piv[k] - 1, k, upper ? 0..k : k...n]
        elsif piv[k].negative? && other.between?(0, n - 1) && piv[k] == piv[other] && !pending
          blocks << [other, k]
          swaps << [-piv[k] - 1, other, upper ? 0..k : k...n]
          pending = true
          next
        end
        pending = false
      end

      factor = upper ? lud.triu : lud.tril
      diagonal = lud.diag_indices
      factor[diagonal] = 1
      d = lud.class.zeros(n, n)
      d[diagonal] = lud[diagonal]
      unless blocks.empty?
        inner = Int32.cast(blocks.map { |r, c| (r * n) + c })
        mirror = Int32.cast(blocks.map { |r, c| (c * n) + r })
        off = lud[inner]
        d[inner] = off
        d[mirror] = hermitian ? off.conj : off
        factor[inner] = 0
      end
      swaps.each do |i, k, cols|
        perm[i], perm[k] = perm[k], perm[i]
        factor[[i, k], cols] = factor[[k, i], cols] if i != k
      end
      inverse = Array.new(n)
      perm.each_with_index { |p, j| inverse[p] = j }
      [factor, d, Int32.cast(inverse)]
    end

    def eigen_range(vals_range, n)
      return [nil, nil] if vals_range.nil?

      il = vals_range.first(1)[0] + 1
      iu = vals_range.last(1)[0] + 1
      raise ArgumentError, 'il must satisfy 1 <= il <= n' if il < 1 || il > n
      raise ArgumentError, 'iu must satisfy 1 <= iu <= n' if iu < 1 || iu > n
      raise ArgumentError, 'iu must be greater than or equal to il' if iu < il

      [il, iu]
    end

    def lapack_uplo(uplo)
      cusolver(:uplo, uplo)
    end

    def invert(klass, lu, ipiv, check_pivots: true)
      n = lu.shape[0]
      return klass.new(0, 0) if n.zero?

      x = klass.eye(n)
      cusolver(:getrs, lu, ipiv, x, 'N', check_pivots)

      from_column_major(x)
    end

    def warn_singular_factor(info)
      warn("the factorization has been completed, but the factor U[#{info - 1}, #{info - 1}] is " \
           'exactly zero, indicating that the matrix is singular.')
    end

    def one(bchr)
      %w[c z].include?(bchr) ? Complex(1.0, 0.0) : 1.0
    end

    def lu_diagonal(klass, a)
      lu, ipiv, info = getrf(klass, a)
      swapped = ipiv.ne(ipiv.class.new(ipiv.size).seq(1)).count_true % 2
      [lu.transpose.diagonal, (swapped * -2.0) + 1.0, info]
    end

    def pivots(ipiv, n)
      ipiv = NArray.asarray(ipiv) unless ipiv.is_a?(NArray)
      raise ArgumentError, 'input array ipiv must be 1-dimensional' if ipiv.ndim != 1
      raise ArgumentError, "input array ipiv must have #{n} elements" if ipiv.size != n

      Int64.new(n).store(ipiv)
    end

    def singular?(lu)
      diagonal = lu.diagonal
      to_ruby((diagonal.eq(0) | diagonal.isnan).count_true).positive?
    end

    def cusolver(routine, *)
      raise NotImplementedError, 'Cumo is built without cuSOLVER' unless CUDA::Cusolver.available?

      CUDA::Cusolver.__send__(routine, *)
    end

    def to_ruby(x)
      x.is_a?(NArray) ? x.extract_cpu : x
    end

    def cast_to_blas_class(a, b)
      a = NArray.asarray(a) unless a.is_a?(NArray)
      b = NArray.asarray(b) unless b.is_a?(NArray)
      klass = BLAS_CLASSES[blas_char(a, b).to_sym]
      [klass.cast(a), klass.cast(b)]
    end

    def check_dot(x, y)
      raise ArgumentError, 'x must not be empty' if x.empty? || y.empty?
      raise ArgumentError, 'x and y must have same size' if x.size != y.size
    end

    def check_gemv(a, x, trans: false)
      raise ArgumentError, 'a must be 2-dimensional' if a.ndim != 2
      raise ArgumentError, 'x must be 1-dimensional' if x.ndim != 1
      raise ArgumentError, 'a must not be empty' if a.empty?
      raise ArgumentError, 'x must not be empty' if x.empty?

      n = trans ? a.shape[0] : a.shape[1]
      raise NArray::ShapeError, "shape1[1](=#{n}) != shape2[0](=#{x.size})" if n != x.size
    end

    def check_gemm(a, b)
      raise ArgumentError, 'a must be 2-dimensional' if a.ndim != 2
      raise ArgumentError, 'b must be 2-dimensional' if b.ndim != 2
      raise ArgumentError, 'a must not be empty' if a.empty?
      raise ArgumentError, 'b must not be empty' if b.empty?
      raise NArray::ShapeError, "shape1[1](=#{a.shape[1]}) != shape2[0](=#{b.shape[0]})" if a.shape[1] != b.shape[0]
    end

    private_class_method :scaled_pade_expm, :even_powers, :adaptive_pade_expm, :pade_quotient, :pade13_quotient, :quotient_and_release, :product_and_release, :sum_and_release, :square_exp, :triangle_parts, :corners, :fix_triangle, :off_diagonal_exp, :sinch, :scalar_exp, :scalar_log, :square_and_release, :release, :without_inplace, :pade_ell, :scaled_power_norm_log2, :power_norm_log2, :fixed_pade_expm, :pade13_squarings, :squarings_for, :onenorm, :onenorms, :ldl_factors, :geev, :unpack_eigenvectors, :left_eigenvectors, :match_eigenvalues, :whole_norm, :frobenius, :norm_axes, :vector_norm, :norm_ord, :matrix_ord?, :matrix_norm, :stacked_svdvals, :svdvals_or_nan, :reduce_abs, :batched_svd?, :batched_svdvals, :magnitudes, :to_float, :identity, :empty_qr, :svd_call, :count_above, :svd_job, :gesvd, :numerical_rank, :eigen_range, :potrf, :to_column_major, :from_column_major, :lapack_uplo, :warn_singular_factor, :one, :lu_diagonal, :power, :gesv, :getrf, :check_info, :getrs, :invert, :pivots, :singular?, :cusolver, :to_ruby, :cast_to_blas_class, :check_dot, :check_gemv, :check_gemm
  end
end
