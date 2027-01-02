# frozen_string_literal: true

require_relative "../test_helper"

class Cumo::CUDA::MultipleDevicesTest < Test::Unit::TestCase
  include CumoChildProcess

  Device = Cumo::CUDA::Device
  ROUNDS = 5

  setup do
    omit("needs a second device") if Cumo::CUDA::Runtime.cudaGetDeviceCount < 2
  end

  def on(id, &)
    Device.new(id).with(&)
  end

  def busy_on(id)
    on(id) do
      m = Cumo::SFloat.new(3000, 3000).fill(0.001)
      40.times { m.dot(m) }
    end
  end

  def wait_for_both
    [0, 1].each { |id| on(id) { Cumo::CUDA::Runtime.cudaDeviceSynchronize } }
  end

  # Without the pool, allocating and freeing wait for every device.
  def assert_still_busy(id)
    return unless Cumo::CUDA::MemoryPool.enabled?

    assert_false(on(id) { Cumo::CUDA::Runtime.cudaStreamQuery(0) })
  end

  def ints(value, size = 1000)
    Cumo::Int32.new(size).fill(value)
  end

  {
    to_a: lambda(&:to_a),
    an_element: ->(a) { [a[0].to_i, a[-1].to_i] },
    to_binary: ->(a) { Cumo::Int32.from_binary(a.to_binary).to_a },
    a_kernel: ->(a) { (-a).abs.to_a },
    a_view: ->(a) { a[(0..-1) % 2].to_a }
  }.each do |name, read|
    [0, 1].each do |owner|
      test "#{name} on one device sees what the other wrote to an array of device #{owner}" do
        ROUNDS.times do |i|
          a = on(owner) { ints(-1) }
          wait_for_both
          busy_on(1)
          on(1) { a.store(ints(i)) }
          assert_equal([i], on(0) { read.call(a) }.uniq)
        end
      end
    end
  end

  {
    a_kernel: ->(a) { a.fill(-1) },
    an_array: ->(a) { a[0..-1] = [-1] * a.size },
    an_element: ->(a) { a.size.times { |i| a[i] = -1 } }
  }.each do |name, write|
    test "a write by #{name} comes after what the other device still reads" do
      ROUNDS.times do |i|
        a = on(0) { ints(i, 10) }
        copy = on(1) { ints(-2, 10) }
        wait_for_both
        busy_on(1)
        on(1) { copy.store(a) }
        on(0) { write.call(a) }
        assert_equal([i], on(1) { copy.to_a }.uniq)
      end
    end
  end

  INDEX = (0...200).to_a.sample(30, random: Random.new(1))
  private_constant :INDEX

  {
    a_kernel: [[INDEX, INDEX], :-@.to_proc],
    indices_of_a_view: [[INDEX, INDEX], ->(v) { v[(0...30).to_a.reverse, true] }],
    a_range_of_a_view: [[INDEX, INDEX], ->(v) { v[(1..-1) % 2, true] }],
    at: [[INDEX, INDEX], ->(v) { v.at((0...30).to_a.reverse, (0...30).to_a) }],
    at_with_a_range: [[INDEX, INDEX], ->(v) { v.at(0...30, (0...30).to_a) }],
    reverse_of_the_rows: [[INDEX, INDEX], ->(v) { v.reverse(0) }],
    reverse_of_the_columns: [[INDEX, INDEX], ->(v) { v.reverse(1) }],
    flatten: [[INDEX, INDEX], :flatten.to_proc],
    diagonal_of_chosen_rows: [[INDEX, true], :diagonal.to_proc],
    diagonal_of_chosen_columns: [[true, INDEX], :diagonal.to_proc],
    diagonals_of_chosen_matrices: [[INDEX, INDEX, true], ->(v) { v.diagonal([1, 2]) }]
  }.each do |name, (subscripts, derive)|
    test "#{name} on one device reads the indices of a view after the other made them" do
      a = on(0) { Cumo::Int32.new(*[200] * subscripts.size).seq }
      expected = on(0) { derive.call(a[*subscripts]).to_a }
      ROUNDS.times do
        wait_for_both
        busy_on(1)
        view = on(1) { a[*subscripts] }
        assert_equal(expected, on(0) { derive.call(view).to_a })
      end
    end
  end

  [20, 20_000_000].each do |size|
    test "each over #{size} elements sees what its block writes on the other device" do
      a = on(0) { ints(1, size) }
      b = on(1) { ints(7, size) }
      wait_for_both
      seen = []
      on(0) do
        a.each do |v|
          seen << v
          if seen.size == 1
            busy_on(1)
            on(1) { a.store(b) }
          end
          break if seen.size == 4
        end
      end
      assert_equal([1, 7, 7, 7], seen)
    end
  end

  test "an inplace map writes after what its block reads on the other device" do
    a = on(0) { ints(1, 4) }
    copy = on(1) { ints(-2, 4) }
    wait_for_both
    on(0) do
      a.inplace.map_with_index do |v, i|
        if i == 1
          busy_on(1)
          on(1) { copy.store(a) }
        end
        v + 10
      end
    end
    assert_equal([11, 1, 1, 1], on(1) { copy.to_a })
    assert_equal([11] * 4, on(0) { a.to_a })
  end

  test "memory the other device still reads is not handed out again" do
    (ROUNDS * 2).times do |i|
      a = on(0) { ints(i, 100_000) }
      copy = on(1) { ints(-2, 100_000) }
      wait_for_both
      busy_on(1)
      on(1) { copy.store(a) }
      a.free if i.even?
      a = nil
      GC.start
      on(0) { 20.times.map { ints(-1, 100_000) } }
      assert_equal([i], on(1) { copy.to_a }.uniq)
    end
  end

  test "work on arrays of its own does not wait for the other device" do
    a = on(0) { ints(1) }
    b = on(1) { ints(1) }
    wait_for_both
    busy_on(1)
    on(1) { b + b }
    on(0) { 10.times { (a + a).to_a } }
    assert_still_busy(1)
  end

  twice = Cumo::CUDA::ElementwiseKernel.new("T x", "T y", "y = x * 2", "twice")
  {
    a_kernel: ->(a) { a * 2 },
    a_kernel_of_ones_own: ->(a) { twice.call(a) }
  }.each do |name, double|
    test "#{name} that reads the same array on both devices does not wait" do
      a = on(0) { ints(1) }
      [0, 1].each { |id| on(id) { double.call(a) } }
      wait_for_both
      busy_on(1)
      on(1) { double.call(a) }
      assert_equal([2], on(0) { double.call(a).to_a.uniq })
      assert_still_busy(1)
    end
  end

  test "the current device stays the same after a wait for the other" do
    a = on(1) { ints(1) }
    on(0) do
      a.fill(2)
      assert_equal(0, Device.current_id)
    end
  end

  test "Threads that share a Device each go back to the device they came from" do
    device = Device.new(1)
    entered = Queue.new
    leave = [Queue.new, Queue.new]
    threads = [0, 1].map do |id|
      thread = Thread.new do
        Cumo::CUDA::Runtime.cudaSetDevice(id)
        device.with do
          entered << id
          leave[id].pop
        end
        Device.current_id
      ensure
        entered << id
      end
      entered.pop
      thread
    end
    back = threads.each_with_index.map do |thread, id|
      leave[id] << true
      thread.value
    end
    assert_equal([0, 1], back)
  end

  data("not frozen", false)
  data("frozen", true)
  test "Fibers that take turns inside with of the same Device both use it" do |frozen|
    Cumo::CUDA::Runtime.cudaSetDevice(0)
    device = Device.new(1)
    device.freeze if frozen
    used = []
    fibers = Array.new(2) do
      Fiber.new do
        device.with do
          Fiber.yield
          used << Device.current_id
        end
      end
    end
    2.times { fibers.each(&:resume) }
    assert_equal([[1, 1], 0], [used, Device.current_id])
  end

  test "with goes back although an Enumerator is left inside with of another Device" do
    Cumo::CUDA::Runtime.cudaSetDevice(0)
    left = Enumerator.new do |y|
      Device.new(0).with do
        y << 1
        y << 2
      end
    end
    assert_equal(1, Device.new(1).with { left.next })
    assert_equal(0, Device.current_id)
  end

  test "with goes back however its block ends" do
    on(0) do
      on(1) do
        on(0) { assert_equal(0, Device.current_id) }
        assert_equal(1, Device.current_id)
      end
      assert_equal(0, Device.current_id)
      assert_raise(ArgumentError) { on(1) { raise ArgumentError } }
      assert_equal(0, Device.current_id)
      on(0) { Device.new(1).use }
      assert_equal(0, Device.current_id)
    end
  end

  test "synchronize of a subclass whose with calls it" do
    Cumo::CUDA::Runtime.cudaSetDevice(0)
    waiting = Class.new(Device) do
      def with(&)
        synchronize
        super
      end
    end
    assert_equal([1, 0], [waiting.new(1).with { Device.current_id }, Device.current_id])
  end

  test "synchronize waits for its own device only" do
    a = on(0) { ints(1) }
    b = on(1) { ints(1) }
    c = on(1) { ints(-1) }
    wait_for_both
    busy_on(1)
    on(1) { c.store(b) }
    on(0) do
      Device.new(1).synchronize
      assert_equal(0, Device.current_id)
    end
    assert_true(on(1) { Cumo::CUDA::Runtime.cudaStreamQuery(0) })

    busy_on(0)
    on(0) { a.store(a + 1) }
    on(0) { Device.new(1).synchronize }
    assert_still_busy(0)
    assert_equal([2], a.to_a.uniq)
  end

  # A child, since the staging buffer waits for its stream once one is made.
  test "an Array reaches its place when converting a value changes the device" do
    omit("a launch waits for its kernel here") if ENV["CUDA_LAUNCH_BLOCKING"] == "1"
    assert_equal("[]", run_child(<<~RUBY))
      require "cumo"
      include Cumo::CUDA
      n = 1024
      slow = ElementwiseKernel.new("T x, int32 spins", "T y",
                                   "T acc = x; for (int k = 0; k < spins; k++) { acc = acc * 1.0000001f + 1e-7f; } y = acc", "slow")
      x = Device.new(1).with { Cumo::SFloat.new(1000).fill(1).tap { |a| slow.call(a, 1) } }
      switch = Class.new(Numeric) do
        define_method(:to_int) do
          Device.new(1).use
          slow.call(x, 20_000_000)
          1
        end
        define_method(:to_f) { to_int.to_f }
      end
      calls = {
        "the second row" => [[2, n, 2], [[2] * n, [switch.new] + [1] * (n - 1)], [[2], [1]]],
        "the only row" => [[1, n, 2], [[switch.new] + [1] * (n - 1)], [[1]]],
        "a row that ends early" => [[2, n, 2], [[1] * n, [switch.new]], [[1], [1, 0]]],
        "elements side by side" => [[1, n, 1], [[switch.new]], [[1, 0]]]
      }
      wrong = [Cumo::SFloat, Cumo::Int32].product(calls.to_a).reject do |dtype, (name, (shape, values, want))|
        Device.new(1).synchronize
        a = dtype.new(*shape).fill(7)
        a[true, true, 0] = values
        Device.new(0).use
        taken = Array.new(8) { dtype.new(n).fill(9) }
        a[true, true, 0].to_a.map(&:uniq) == want && taken.all? { |t| t.to_a.uniq == [9] }
      end
      print wrong.map { |dtype, (name, _)| [dtype, name] }
    RUBY
  end

  test "a list of indices reaches its place when converting an index changes the device" do
    omit("a launch waits for its kernel here") if ENV["CUDA_LAUNCH_BLOCKING"] == "1"
    assert_equal("[]", run_child(<<~RUBY))
      require "cumo"
      include Cumo::CUDA
      SLOW = ElementwiseKernel.new("T x, int32 spins", "T y",
                                   "T acc = x; for (int k = 0; k < spins; k++) { acc = acc * 1.0000001f + 1e-7f; } y = acc", "slow")
      X = [0, 1].map { |id| Device.new(id).with { Cumo::SFloat.new(1000).fill(1).tap { |a| SLOW.call(a, 1) } } }
      class Switch
        def initialize(busy) = @busy = busy

        def to_int
          Device.new(1).use
          SLOW.call(X[1], 20_000_000) if @busy == 1
          5
        end
      end
      flat = Cumo::Int32.new(64).seq
      deep = Cumo::Int32.new(8, 8, 8, 8).seq
      ids = [0, 4]
      # The device that is still working, the subscript, and the answer.
      cases = {
        "one list" => [1, ->(to) { flat[[3] * 63 + [to]] }, [3] * 63 + [5]],
        "one list, its memory still written" => [0, ->(to) { flat[[3] * 63 + [to]] }, [3] * 63 + [5]],
        "a list, then one index" => [1, ->(to) { deep[0, 0, [2, 1] * 32, [to]] }, [21, 13] * 32],
        "three lists, then one index" => [0, ->(to) { deep[ids, ids, ids, [to]] }, [5, 37, 261, 293, 2053, 2085, 2309, 2341]]
      }
      wrong = cases.reject do |_, (busy, subscript, want)|
        Array.new(3) do
          [0, 1].each { |id| Device.new(id).synchronize }
          SLOW.call(X[0], 20_000_000) if busy == 0
          [2, 2, 2, 64].map { |n| Cumo::Int64.new(n).fill(0) }.each(&:free)
          view = subscript.call(Switch.new(busy))
          Device.new(0).use
          (view + 0).to_a.flatten == want
        end.all?
      end
      print wrong.keys
    RUBY
  end

  test "a number reaches a stack when giving it its memory changes the device" do
    tail = on(0) { Cumo::SFloat[7] }
    ROUNDS.times do |i|
      number = Cumo::SFloat.cast(i)
      number.define_singleton_method(:allocate) { super().tap { Device.new(1).use } }
      wait_for_both
      busy_on(0)
      assert_equal([i, 7], on(0) { Cumo::SFloat.hstack([number, tail]) }.to_a)
    end
  end

  # Until a stream is made, scratch that is still in use goes back to the pool.
  # A child, since only the first streams of a process are made to wait.
  test "the first stream of each device waits for that device" do
    omit("a launch waits for its kernel here") if ENV["CUDA_LAUNCH_BLOCKING"] == "1"
    assert_equal("[[false, true], [false, true]]", run_child(<<~RUBY))
      require "cumo"
      include Cumo::CUDA
      slow = ElementwiseKernel.new("T x, int32 spins", "T y",
                                   "T acc = x; for (int k = 0; k < spins; k++) { acc = acc * 1.0000001f + 1e-7f; } y = acc", "slow")
      print([1, 0].map do |id|
        Device.new(id).with do
          x = Cumo::SFloat.new(1000).fill(1)
          slow.call(x, 1)
          slow.call(x, 20_000_000)
          before = Stream.null.done?
          Stream.new(non_blocking: true)
          [before, Stream.null.done?]
        end
      end)
    RUBY
  end
end
