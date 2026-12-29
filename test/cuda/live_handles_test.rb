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
  end
end
