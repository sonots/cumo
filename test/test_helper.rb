# frozen_string_literal: true

$LOAD_PATH.unshift File.expand_path("../../lib", __FILE__)
require "cumo"

require "pry"
require "test/unit"
require "timeout"

module CumoDevices
  # Runs the block as if it were on the device of that id, as far as Ruby asks.
  def pretending_device(id)
    verbose = $VERBOSE
    $VERBOSE = nil
    runtime = Cumo::CUDA::Runtime.singleton_class
    name = :cudaGetDevice
    real = runtime.instance_method(name)
    runtime.define_method(name) { id }
    yield
  ensure
    runtime.define_method(name, real)
    $VERBOSE = verbose
  end

  def on_each_device(&block)
    count = Cumo::CUDA::Runtime.cudaGetDeviceCount
    omit("needs a second device") if count < 2
    [0, 1, 0, 1].map { |id| Cumo::CUDA::Device.new(id).with(&block) }
  end
end

module CumoChildProcess
  RESHAPING_ALLOCATE = <<~RUBY
    module Reshaping
      def allocate
        unless @done
          @done = true
          send(:initialize, 1)
        end
        super
      end
    end
  RUBY

  MUTATING_ALLOCATE = <<~RUBY
    module Mutating
      def allocate
        unless $done
          $done = true
          $fired = true
          $mutate.call(self)
        end
        super
      end
    end
  RUBY

  def run_child(script, timeout: 120, env: {})
    lib = File.expand_path("../lib", __dir__)
    # Where the pool cannot spill to the host, what this process keeps is
    # missing in the other one.
    Cumo::CUDA::MemoryPool.free_all_blocks if cuda_keeps_the_pool?
    out = nil
    IO.popen([env, RbConfig.ruby, "-I#{lib}", "-e", script], err: [:child, :out]) do |io|
      begin
        Timeout.timeout(timeout) { out = io.read }
      rescue Timeout::Error
        Process.kill(:KILL, io.pid)
        flunk("child did not finish in #{timeout}s")
      end
    end
    assert(Process.last_status.success?, "child failed: #{out}")
    out
  end

  def assert_child_raises(expected, body, prelude: RESHAPING_ALLOCATE)
    script = <<~RUBY
      require "cumo/narray"
      #{prelude}
      begin
        #{body}
        print "no error"
      rescue => e
        print e.message
      end
    RUBY
    assert_equal expected, run_child(script)
  end
end

module CumoDeviceMemory
  # Whether the pool is the one CUDA keeps, as on Windows and WSL2, which takes
  # memory in larger steps than one array: its total_bytes says nothing about
  # what a single call allocated.
  def cuda_keeps_the_pool?
    runtime = Cumo::CUDA::Runtime
    device = runtime.cudaGetDevice
    runtime.cudaDeviceGetAttributes(89, device).zero? && # cudaDevAttrConcurrentManagedAccess
      !runtime.cudaDeviceGetAttributes(115, device).zero? # cudaDevAttrMemoryPoolsSupported
  end

  def omit_unless_total_bytes_counts_arrays
    omit "total_bytes does not count single arrays here" if cuda_keeps_the_pool?
  end
end

Test::Unit::TestCase.include(CumoDeviceMemory)

# A test that reaches past a 2**31 or 2**32 boundary has to allocate that far.
# Managed memory spills to the host once the device is full, so what has to be
# free is host memory, whatever the card holds.
module CumoBigAllocation
  def omit_unless_room(gb)
    if cuda_keeps_the_pool?
      begin
        return Cumo::Int8.new(gb << 30).allocate.free
      rescue Cumo::CUDA::OutOfMemoryError, Cumo::CUDA::RuntimeError
        omit "needs about #{gb} GB of free device memory"
      end
    end
    omit "needs /proc/meminfo" unless File.readable?("/proc/meminfo")
    line = File.readlines("/proc/meminfo").find { |l| l.start_with?("MemAvailable:") }
    omit "needs about #{gb} GB of free memory" if line.split[1].to_i / 1_048_576.0 < gb
  end
end

Test::Unit::TestCase.include(CumoBigAllocation)

class CumoTestBase < Test::Unit::TestCase
  include CumoChildProcess

  FLOAT_TYPES = [
    Cumo::DFloat,
    Cumo::DComplex,
  ]

  TYPES = [
    *FLOAT_TYPES,
    Cumo::SFloat,
    Cumo::HFloat,
    Cumo::BFloat,
    Cumo::SComplex,
    Cumo::Int64,
    Cumo::Int32,
    Cumo::Int16,
    Cumo::Int8,
    Cumo::UInt64,
    Cumo::UInt32,
    Cumo::UInt16,
    Cumo::UInt8,

    ## TODO: RObject causes failures on assertion
    # Cumo::RObject,
  ]
end
