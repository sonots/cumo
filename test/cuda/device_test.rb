# frozen_string_literal: true

require_relative "../test_helper"

module Cumo::CUDA
  class DeviceTest < Test::Unit::TestCase
    def test_initialize
      assert { Device.new(0).id == 0 }
      assert { Device.new.id.is_a?(Integer) }
    end

    def test_current_id
      assert { Device.current_id == Runtime.cudaGetDevice }
      Device.new(0).with do
        assert { Device.current_id == 0 }
      end
    end

    def test_use
      assert_nothing_raised { Device.new(0).use }
    end

    def test_with
      Device.new(0).with do
        assert { Device.new.id == 0 }
      end
    end

    # The switch used to happen only where there was nothing to switch to, so
    # asking for another device left the block running on the one it started on.
    def test_with_switches_to_another_device
      count = Runtime.cudaGetDeviceCount
      omit("needs a second device") if count < 2

      Device.new(1).with do
        assert { Device.new.id == 1 }
      end
      assert { Device.new.id == 0 }
    end

    # Where there is one device, a second one is what shows whether the switch
    # is made at all: making it is what fails, and skipping it does not. The
    # failure stays in the slot the next CUDA call reads, so it goes in a child.
    data(with: 'with { print "ran:" }', synchronize: "synchronize")
    def test_reports_a_device_that_is_not_there(call)
      out = run_child(<<~RUBY)
        count = Cumo::CUDA::Runtime.cudaGetDeviceCount
        begin
          Cumo::CUDA::Device.new(count).#{call}
          print "no-error"
        rescue Cumo::CUDA::RuntimeError
          print "raised"
        end
        print ":back-on-\#{Cumo::CUDA::Runtime.cudaGetDevice}"
      RUBY
      assert_equal("raised:back-on-0", out)
    end

    # In a child, since each_object leaves out most objects once there has been
    # a second Ractor.
    data(device: ["Device", "Enumerator.new { |y| Cumo::CUDA::Device.new(0).with { y << 1 } }.next"],
         thread: ["Thread", "Thread.new { Enumerator.new { |y| DEVICE.with { y << 1 } }.next }.join"])
    def test_with_that_never_ends_keeps_neither_its_device_nor_its_thread(data)
      kept, code = data
      out = run_child(<<~RUBY)
        include Cumo::CUDA
        DEVICE = Device.new(0)
        200.times { #{code} }
        GC.start
        print ObjectSpace.each_object(#{kept}).count
      RUBY
      assert_operator(out.to_i, :<, 50)
      assert_operator(out.to_i, :>, 0)
    end

    def test_with_of_a_device_shared_between_ractors
      device = Ractor.make_shareable(Device.new(0))
      ractors = Array.new(2) { Ractor.new(device) { |shared| shared.with { Device.current_id } } }
      ids = ractors.map { |ractor| ractor.respond_to?(:value) ? ractor.value : ractor.take }
      assert_equal([0, 0], ids)
    end

    def test_a_copy_of_a_shared_device
      copy = Ractor.make_shareable(Device.new(0)).dup
      assert_equal(0, copy.with { Device.current_id })
    end

    def test_synchronize
      m = Cumo::SFloat.new(3000, 3000).fill(0.001)
      40.times { m.dot(m) }
      # Without the pool, each allocation waits.
      assert_false(Runtime.cudaStreamQuery(0)) if MemoryPool.enabled?
      Device.new.synchronize
      assert_true(Runtime.cudaStreamQuery(0))
    end

    def test_synchronize_keeps_a_context_made_with_driver
      out = run_child(<<~RUBY)
        context = Cumo::CUDA::Driver.cuCtxCreate(0, 0)
        Cumo::CUDA::Device.new.synchronize
        print Cumo::CUDA::Driver.cuCtxGetCurrent == context
      RUBY
      assert_equal("true", out)
    end

    def test_can_access_peer
      d = Device.new(0)
      assert_equal(false, d.can_access_peer?(0))
      assert_equal(false, d.can_access_peer?(d))
      assert_raise(Cumo::CUDA::RuntimeError) { d.can_access_peer?(Runtime.cudaGetDeviceCount) }
      assert_raise(TypeError) { d.can_access_peer?(0.9) }
      assert_raise(TypeError) { d.can_access_peer?("0") }
    end

    def test_compute_capability
      capability = `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`.strip
      assert { Device.new.compute_capability == capability.delete('.') }
    end

    private

    def run_child(script)
      lib = File.expand_path("../../lib", __dir__)
      IO.popen([RbConfig.ruby, "-I#{lib}", "-rcumo/narray", "-e", script], &:read)
    end
  end
end
