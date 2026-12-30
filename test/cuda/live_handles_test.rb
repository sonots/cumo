# frozen_string_literal: true

require_relative "../test_helper"

module Cumo::CUDA
  class LiveHandlesTest < Test::Unit::TestCase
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
      Array.new(100) { |i| @live.own(handle(i + 1), Object.new, proc { called[i + 1] += 1 }) }.clear
      3.times do |i|
        GC.start
        @live.own(handle(101 + i), owner, proc {})
      end
      assert_operator(50, :<, called.size)
      assert_equal([1], called.values.uniq)
      assert_not_include(called.keys, 0)
      assert_same(owner, @live[handle])
    end

    def test_a_destroyer_is_not_called_for_a_deleted_handle
      called = 0
      Array.new(100) { |i| @live.own(handle(i), Object.new, proc { called += 1 }) }.clear
      100.times { |i| @live.delete(handle(i)) }
      GC.start
      @live.own(handle(100), self, proc {})
      assert_equal(0, called)
    end

    # A finalizer that came after a sweep took the new owner of the handle for
    # the one that was collected.
    def test_an_event_outlives_the_finalizers_of_those_that_had_its_handle
      assert_nothing_raised { 100_000.times { Event.new.done? } }
    end
  end
end
