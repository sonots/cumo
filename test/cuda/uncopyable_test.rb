# frozen_string_literal: true

require_relative "../test_helper"

module Cumo::CUDA
  class UncopyableTest < Test::Unit::TestCase
    include CumoChildProcess

    SOURCE = 'extern "C" __global__ void k(int *p) { *p = 1; }'

    # What makes one, and what works only while its handle is there.
    HANDLES = {
      Stream => [-> { Stream.new }, ->(s) { s.synchronize.done? }],
      Event => [-> { Event.new }, ->(e) { e.record.synchronize.done? }],
      Module => [-> { Module.new.tap { |m| m.load(ptx) } }, ->(m) { m.get_function("k") }],
      PinnedMemory => [-> { PinnedMemory.from_binary("abcd") }, ->(b) { b.read == "abcd" }],
      LinkState => [-> { LinkState.new }, ->(l) { [l.add_ptr_data(ptx, "k.ptx"), l.complete].last }],
      NVRTCProgram => [-> { NVRTCProgram.new(SOURCE) }, lambda(&:compile)]
    }.freeze

    def self.ptx
      @ptx ||= Compiler.new.compile_using_nvrtc(SOURCE)
    end

    data(HANDLES.to_h { |klass, procs| [klass.name, [klass, *procs]] })
    test "an object that destroys a handle refuses to be copied" do |(klass, make, use)|
      object = make.call
      20.times do
        assert_raise(TypeError.new("can't dup #{klass}")) { object.dup }
        assert_raise(TypeError.new("can't clone #{klass}")) { object.clone }
        [true, false].each { |freeze| assert_raise(TypeError) { object.clone(freeze: freeze) } }
      end
      GC.start
      assert(use.call(object))
    ensure
      %i[destroy unload free].each { |name| object.public_send(name) if object.respond_to?(name) }
    end

    test "the null stream and a module with nothing loaded refuse it as well" do
      assert_raise(TypeError) { Stream.null.dup }
      assert_raise(TypeError) { Module.new.clone }
    end

    test "a subclass refuses it as well" do
      assert_raise(TypeError) { Class.new(Event).new.dup }
    end

    # In a child, since a Ractor warns and changes what ObjectSpace answers.
    test "a stream still goes to another Ractor" do
      out = run_child(<<~RUBY)
        require "cumo"
        Warning[:experimental] = false
        stream = Cumo::CUDA::Stream.new
        ractor = Ractor.new(stream) { |s| s.synchronize.done? }
        print [ractor.respond_to?(:value) ? ractor.value : ractor.take, stream.synchronize.done?]
      RUBY
      assert_equal("[true, true]", out)
    end
  end
end
