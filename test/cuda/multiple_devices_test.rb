# frozen_string_literal: true

require_relative "../test_helper"

class Cumo::CUDA::MultipleDevicesTest < Test::Unit::TestCase
  Device = Cumo::CUDA::Device
  ROUNDS = 5

  setup do
    omit("needs a second device") if Cumo::CUDA::Runtime.cudaGetDeviceCount < 2
  end

  def on(id, &block)
    Device.new(id).with(&block)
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

  {
    a_kernel: lambda(&:-@),
    indices_of_a_view: ->(v) { v[(0...30).to_a.reverse, true] },
    a_range_of_a_view: ->(v) { v[(1..-1) % 2, true] },
    at: ->(v) { v.at((0...30).to_a.reverse, (0...30).to_a) },
    at_with_a_range: ->(v) { v.at(0...30, (0...30).to_a) },
    reverse: ->(v) { v.reverse(0) },
    flatten: lambda(&:flatten),
    diagonal: lambda(&:diagonal),
    diagonal_of_a_step: ->(v) { v[true, (0...30).step(1)].diagonal }
  }.each do |name, derive|
    test "#{name} on one device reads the indices of a view after the other made them" do
      a = on(0) { Cumo::Int32.new(200, 200).seq }
      order = (0...200).to_a.sample(30, random: Random.new(1))
      make = -> { a[order, order.reverse] }
      expected = on(0) { derive.call(make.call).to_a }
      ROUNDS.times do
        wait_for_both
        busy_on(1)
        view = on(1, &make)
        assert_equal(expected, on(0) { derive.call(view).to_a })
      end
    end
  end

  test "memory the other device still reads is not handed out again" do
    ROUNDS.times do |i|
      a = on(0) { ints(i, 100_000) }
      copy = on(1) { ints(-2, 100_000) }
      wait_for_both
      busy_on(1)
      on(1) { copy.store(a) }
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
    assert_false(on(1) { Cumo::CUDA::Runtime.cudaStreamQuery(0) })
  end

  test "reading one array on both devices does not wait" do
    a = on(0) { ints(1) }
    wait_for_both
    on(1) { -a }
    busy_on(1)
    on(1) { -a }
    on(0) { assert_equal([-1], (-a).to_a.uniq) }
    assert_false(on(1) { Cumo::CUDA::Runtime.cudaStreamQuery(0) })
  end

  test "the current device stays the same after a wait for the other" do
    a = on(1) { ints(1) }
    on(0) do
      a.fill(2)
      assert_equal(0, Device.current_id)
    end
  end
end
