# frozen_string_literal: true

require_relative "test_helper"

class CusolverTest < Test::Unit::TestCase
  include CumoChildProcess

  CS = Cumo::CUDA::Cusolver

  # Frees victim from inside the trap array's allocate, which the call runs
  # after it has taken victim's pointer.
  def trap_free(trap, victim)
    trap.define_singleton_method(:allocate) do
      victim.free unless @done
      @done = true
      super()
    end
  end

  def routine?(name)
    CS.available? && CS.respond_to?(name, true)
  end

  # Giving an argument its buffer runs allocate, which is Ruby, and the
  # pointer of an argument taken before that reached cuSOLVER even though the
  # Ruby in there had freed it: the pool hands the block to the next array, so
  # the call read or wrote another array's memory. An argument that is only
  # read has to have a buffer already, and the window for one of those is a
  # contiguous view whose base holds a lazily cast scalar.
  test "an argument freed from inside another's allocate is refused" do
    omit("built without cuSOLVER") unless CS.available?
    cases = {}
    want = {}

    cases[:getrs] = lambda do
      ipiv, = CS.__send__(:getrf, Cumo::SFloat[[4.0]])
      base = Cumo::SFloat.cast(4.0)
      trap_free(base, ipiv)
      CS.__send__(:getrs, base.expand_dims(0).expand_dims(0), ipiv, Cumo::SFloat[2.0], "N", true)
    end
    want[:getrs] = "RuntimeError: ipiv lost its buffer before the call"

    cases[:potrs] = lambda do
      a = Cumo::SFloat[[4.0]]
      CS.__send__(:potrf, a, "L", true)
      base = Cumo::SFloat.cast(8.0)
      trap_free(base, a)
      CS.__send__(:potrs, a, base.expand_dims(0), "L")
    end

    cases[:syevd] = lambda do
      a = Cumo::SFloat[[2.0, 0.0], [0.0, 3.0]]
      w = Cumo::SFloat.new(2)
      trap_free(w, a)
      CS.__send__(:syevd, a, w, false, nil, nil)
    end

    cases[:sygvd] = lambda do
      a = Cumo::SFloat[[2.0, 0.0], [0.0, 3.0]]
      w = Cumo::SFloat.new(2)
      trap_free(w, a)
      CS.__send__(:sygvd, a, Cumo::SFloat[[1.0, 0.0], [0.0, 1.0]], w, false, nil, nil)
    end

    cases[:gesvd] = lambda do
      a = Cumo::SFloat[[3.0, 0.0], [0.0, 2.0]]
      s = Cumo::SFloat.new(2)
      trap_free(s, a)
      CS.__send__(:gesvd, a, s, nil, nil, "N")
    end

    cases[:gesvdj_batched] = lambda do
      a = Cumo::SFloat.new(2, 2, 2).seq(1)
      s = Cumo::SFloat.new(2, 2)
      trap_free(s, a)
      CS.__send__(:gesvdj_batched, a, s)
    end

    cases[:geqrf] = lambda do
      a = Cumo::SFloat[[1.0, 2.0], [3.0, 4.0]]
      tau = Cumo::SFloat.new(2)
      trap_free(tau, a)
      CS.__send__(:geqrf, a, tau)
    end

    cases[:orgqr] = lambda do
      q = Cumo::SFloat[[2.0]]
      base = Cumo::SFloat.cast(0.5)
      trap_free(base, q)
      CS.__send__(:orgqr, q, base.expand_dims(0))
    end

    if routine?(:geev)
      cases[:geev] = lambda do
        a = Cumo::SFloat[[1.0, 2.0], [3.0, 4.0]]
        w = Cumo::SComplex.new(2)
        trap_free(w, a)
        CS.__send__(:geev, a, w, nil)
      end
    end

    # The frozen check runs where the array is given its buffer, which is
    # Ruby, so freezing it from in there has to be caught where the pointer is
    # taken rather than passed to a call that overwrites the matrix.
    cases[:syevd_frozen] = lambda do
      a = Cumo::SFloat[[2.0, 0.0], [0.0, 3.0]]
      w = Cumo::SFloat.new(2)
      w.define_singleton_method(:allocate) { super().tap { a.freeze } }
      CS.__send__(:syevd, a, w, false, nil, nil)
    end
    want[:syevd_frozen] = "RuntimeError: cannot write to frozen NArray."

    # free and a private initialize leave an array holding less than the call
    # was set up for, which its pointer alone does not say: the dimensions
    # were read from the shape before any of this Ruby ran.
    cases[:syevd_shrunk] = lambda do
      a = Cumo::SFloat[[2.0, 0.0], [0.0, 3.0]]
      w = Cumo::SFloat.new(2)
      w.define_singleton_method(:allocate) do
        unless @done
          @done = true
          a.free
          a.__send__(:initialize, 1, 1)
          a.allocate
        end
        super()
      end
      CS.__send__(:syevd, a, w, false, nil, nil)
    end
    want[:syevd_shrunk] = "Cumo::NArray::ShapeError: a no longer holds the 4 elements the call needs"

    cases.each_key { |name| want[name] ||= "RuntimeError: a lost its buffer before the call" }
    got = cases.to_h do |name, call|
      message = begin
        call.call
        "no error"
      rescue StandardError => e
        "#{e.class}: #{e.message}"
      end
      [name, message]
    end
    assert_equal(want, got)
  end

  # An array of no elements has no buffer, which is not the same as having
  # lost one: orgqr takes k from the length of tau, and that can be 0 where
  # the matrix is not empty.
  test "an argument of no elements is handed over rather than refused" do
    omit("built without cuSOLVER") unless CS.available?

    q = Cumo::SFloat[[1.0, 2.0], [3.0, 4.0]]
    assert_nothing_raised { CS.__send__(:orgqr, q, Cumo::SFloat.new(0)) }
  end

  # getrf and sytrf answer with pivots of their own, so the allocate that runs
  # after the matrix's pointer is taken is Cumo::Int64's rather than a
  # singleton's. Runs in a child process because it reopens that class.
  test "the pivots a factorization answers with cannot free the matrix" do
    omit("built without cuSOLVER") unless CS.available?
    %i[getrf sytrf].each do |name|
      next unless routine?(name)

      assert_child_raises("a lost its buffer before the call", <<~RUBY, prelude: "")
        a = Cumo::SFloat[[4.0, 1.0], [1.0, 3.0]]
        # Which class the pivots are depends on what the cuSOLVER has.
        [Cumo::Int64, Cumo::Int32].each do |klass|
          klass.class_eval do
            alias_method :allocate_without_free, :allocate
            define_method(:allocate) do
              a.free unless $done
              $done = true
              allocate_without_free
            end
          end
        end
        args = #{name == :sytrf ? '[a, "L", false]' : '[a]'}
        Cumo::CUDA::Cusolver.__send__(:#{name}, *args)
      RUBY
    end
  end

  test "version" do
    omit("built without cuSOLVER") unless Cumo::CUDA::Cusolver.available?

    version = Cumo::CUDA::Cusolver.version
    assert_kind_of(Integer, version)
    assert_operator(version, :>=, 11_000)
  end

  test "version is defined only with cuSOLVER" do
    assert_equal(Cumo::CUDA::Cusolver.available?, Cumo::CUDA::Cusolver.respond_to?(:version))
  end

  test "CusolverError" do
    assert_operator(Cumo::CUDA::CusolverError, :<, StandardError)
  end
end
