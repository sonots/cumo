# frozen_string_literal: true

require_relative "../test_helper"

module Cumo::CUDA
  class LiveHandlesTest < Test::Unit::TestCase
    include CumoChildProcess

    # An Integer of this size is another object each time it is made, which is
    # what every address is on Windows.
    def handle(index = 0)
      (2**64) + index
    end

    def setup
      @live = LiveHandles.new
    end

    def test_owner_is_found_by_an_equal_handle
      owner = Object.new
      @live[handle] = owner
      assert_not_same(handle, handle)
      assert_same(owner, @live[handle])
      assert_nil(@live[handle(1)])
    end

    def test_a_handle_given_out_again_belongs_to_the_new_owner
      @live[handle] = Object.new
      owner = Object.new
      @live[handle] = owner
      assert_same(owner, @live[handle])
    end

    def test_delete
      owner = Object.new
      @live[handle] = owner
      @live.delete(handle)
      assert_nil(@live[handle])
      @live[handle] = owner
      assert_same(owner, @live[handle])
    end

    def test_owner_is_not_kept_alive
      Array.new(100) { |i| @live[handle(i)] = Object.new }.clear
      GC.start
      assert_operator(100, :>, Array.new(100) { |i| @live[handle(i)] }.compact.size)
    end

    def test_a_destroyer_is_called_once_after_the_owner_is_collected
      called = Hash.new(0)
      owner = Object.new
      @live.own(handle, owner, proc { called[0] += 1 })
      Array.new(100) { |i| @live.own(handle(i + 1), Object.new, proc { (called[i + 1] += 1) && nil }) }.clear
      3.times do
        GC.start
        @live.sweep
      end
      assert_operator(50, :<, called.size)
      assert_equal([1], called.values.uniq)
      assert_not_include(called.keys, 0)
      assert_same(owner, @live[handle])
    end

    def test_a_destroyer_that_returns_false_is_called_again
      called = Hash.new(0)
      Array.new(100) { |i| @live.own(handle(i), Object.new, proc { (called[i] += 1) == 3 }) }.clear
      5.times do
        GC.start
        @live.sweep
      end
      assert_operator(50, :<, called.values.count(3))
      assert_operator(3, :>=, called.values.max)
    end

    # Nothing tells whether the handle was destroyed before the Interrupt, and
    # by the next call it may be another one's.
    def test_a_destroyer_that_was_interrupted_is_not_called_again
      called = Hash.new(0)
      destroyer = ->(i) { proc { (called[i] += 1) && raise(Interrupt) } }
      Array.new(100) { |i| @live.own(handle(i), Object.new, destroyer.call(i)) }.clear
      capture_output do
        200.times do
          GC.start
          @live.sweep
        rescue Interrupt
          next
        end
      end
      assert_operator(50, :<, called.size)
      assert_equal([1], called.values.uniq)
      assert_operator(50, :>, @live.instance_variable_get(:@entries).size)
    end

    def test_a_destroyer_is_not_called_for_a_deleted_handle
      called = 0
      destroyer = proc { called += 1 }
      owners = Array.new(100) { Object.new }
      owners.each_with_index { |owner, i| @live.own(handle(i), owner, destroyer) }
      100.times { |i| @live.delete(handle(i)) }
      owners.clear
      GC.start
      @live.sweep
      assert_equal(0, called)
    end

    def test_a_handle_given_out_again_is_not_destroyed_for_the_first_owner
      called = 0
      destroyer = proc { called += 1 }
      first = Array.new(100) { Object.new }
      second = Array.new(100) { Object.new }
      [first, second].each do |owners|
        owners.each_with_index { |owner, i| @live.own(handle(i), owner, destroyer) }
      end
      first.clear
      GC.start
      @live.sweep
      assert_equal(0, called)
      assert_equal(second, Array.new(100) { |i| @live[handle(i)] })
    end

    def test_sweep_forgets_a_collected_owner_that_has_no_destroyer
      Array.new(100) { |i| @live[handle(i)] = Object.new }.clear
      GC.start
      @live.sweep
      assert_operator(50, :>, @live.instance_variable_get(:@entries).size)
    end

    # A Timeout can end a destroy before the driver is called.
    def test_a_handle_whose_destroy_was_interrupted_is_left_to_the_gc
      out = run_child(<<~RUBY)
        require "cumo"
        cuda = Cumo::CUDA
        $interrupted = nil
        cuda::Runtime.singleton_class.prepend(Module.new do
          %i[destroy_event cudaFreeHost].each do |name|
            define_method(name) { |handle, *serial| handle == $interrupted ? raise(Interrupt) : super(handle, *serial) }
          end
        end)
        left = [
          [-> { cuda::Event.new }, :destroy, :cudaEventQuery],
          [-> { cuda::PinnedMemory.new(4096) }, :free, :pinned_size]
        ].map do |make, destroy, query|
          handles = Thread.new do
            Array.new(20) do
              object = make.call
              $interrupted = object.handle
              object.public_send(destroy)
            rescue Interrupt
              $interrupted.tap { $interrupted = nil }
            end
          end.value
          GC.start
          handles.count do |handle|
            cuda::Runtime.public_send(query, handle)
            true
          rescue ArgumentError
            false
          end
        end
        print left.all? { |n| n < 10 } ? "ok" : left
      RUBY
      assert_equal("ok", out)
    end
  end
end
