# frozen_string_literal: true

require_relative "../test_helper"

module Cumo::CUDA
  class StreamTest < Test::Unit::TestCase
    include CumoChildProcess

    teardown do
      Stream.null.use
    end

    # Every launch, copy and library call goes to the current stream. Under a
    # non-blocking stream nothing orders itself after stream 0 any more, so
    # the results only agree if every one of them was moved.
    def on_stream(stream)
      before = Runtime.current_stream
      Runtime.current_stream = stream
      yield
    ensure
      Runtime.current_stream = before
    end

    def battery
      a = Cumo::SFloat.new(300, 40).seq(0, 0.5)
      b = Cumo::SFloat.new(40, 300).seq(1, -0.25)
      idx = Cumo::Int32[5, 1, 299, 7]
      bits = a.gt(50)
      {
        elementwise: (a * 2 + 1).to_a,
        reduce: a.sum(axis: 0).to_a,
        gemm: a.gemm(b)[0...3, 0...3].to_a,
        sort: a.sort(axis: 1)[0, 0...5].to_a,
        cumsum: a[0, true].cumsum.to_a,
        where: bits.where[0...5].to_a,
        count: bits.count_true.to_i,
        index: a[idx, true][true, 0].to_a,
        bit: bits[3, 7],
        view_end: a[(0...300).step(7), true][-1, -1],
        mulsum: a.mulsum(a, axis: 1)[0...3].to_a,
      }
    end

    test "every kernel, copy and library call answers the same on a stream of its own" do
      want = battery
      s = Runtime.cudaStreamCreateWithFlags(Runtime::CUDA_STREAM_NON_BLOCKING)
      begin
        got = on_stream(s) do
          assert_equal(s, Runtime.current_stream)
          battery
        end
        Runtime.cudaStreamSynchronize(s)
      ensure
        Runtime.cudaStreamDestroy(s)
      end
      assert_equal(0, Runtime.current_stream)
      assert_equal(want, got)
    end

    test "a stream is created, waited for and destroyed, and only a live one is taken" do
      s = Runtime.cudaStreamCreateWithFlags(Runtime::CUDA_STREAM_DEFAULT)
      assert_nothing_raised { Runtime.cudaStreamSynchronize(s) }
      assert_nothing_raised { Runtime.cudaStreamSynchronize(0) }
      assert_equal(true, Runtime.cudaStreamQuery(s))
      Runtime.current_stream = s
      assert_raise(ArgumentError) { Runtime.cudaStreamDestroy(s) }
      Runtime.current_stream = 0
      Runtime.cudaStreamDestroy(s)
      assert_raise(ArgumentError) { Runtime.cudaStreamDestroy(s) }
      assert_raise(ArgumentError) { Runtime.cudaStreamSynchronize(s) }
      assert_raise(ArgumentError) { Runtime.current_stream = s }
      assert_raise(ArgumentError) { Runtime.current_stream = 12345 }
      assert_equal(0, Runtime.current_stream)
    end

    test "the current stream is per thread" do
      s = Runtime.cudaStreamCreateWithFlags(Runtime::CUDA_STREAM_NON_BLOCKING)
      begin
        Runtime.current_stream = s
        assert_equal(0, Thread.new { Runtime.current_stream }.value)
      ensure
        Runtime.current_stream = 0
        Runtime.cudaStreamDestroy(s)
      end
    end

    test "Stream#with runs the block on the stream and puts the previous one back" do
      s = Stream.new(non_blocking: true)
      assert { Stream.current.null? }
      inner = nil
      s.with do |given|
        assert_same(s, given)
        assert_same(s, Stream.current)
        assert_equal(s.ptr, Runtime.current_stream)
        inner = Stream.new
        inner.with { assert_same(inner, Stream.current) }
        assert_same(s, Stream.current)
      end
      assert { Stream.current.null? }
      assert_raise(::RuntimeError) { s.with { raise "inside" } }
      assert { Stream.current.null? }
      s.use
      assert_same(s, Stream.current)
      Stream.null.use
      assert { Stream.current.null? }
      assert_equal(0, Stream.null.ptr)
    end

    # The block's work is waited for on the way out, so what it produced can
    # be read on the null stream without a wait of the caller's.
    test "what a Stream#with block computed is complete when the block returns" do
      s = Stream.new(non_blocking: true)
      a = Cumo::SFloat.new(2048, 2048).fill(1)
      c = s.with { a.gemm(a) }
      assert { s.done? }
      assert_equal(2048.0, c[0, 0].to_f)
      assert_equal([2048.0] * 4, c[5, 0...4].to_a)
    end

    # A host read under a stream of the caller's waits for the whole device,
    # since the array may have been written on another stream. to_a waits for
    # the device anyway; a Bit element and an index array are read through
    # the stream. The kernel spins before it writes, so a read that did not
    # wait would see the zeros. On an RTX 5070 Ti a stream-only wait still
    # answered right, the driver ordering the managed copy itself, so this
    # holds the values rather than proving the wait.
    SLOW_FILL = ElementwiseKernel.new("T x, int32 spins", "T y",
                                      "T acc = x; for (int k = 0; k < spins; k++) { acc = acc * 1.0000001f + 1e-7f; } y = acc > 0 ? 42 : 43",
                                      "slow_fill")
    ADD_ONE = ElementwiseKernel.new("T y", "T z", "z = y + 1", "add_one")

    test "a host read inside a Stream#with waits for work queued on the null stream" do
      s = Stream.new(non_blocking: true)
      x = Cumo::SFloat.new(4096).fill(1)
      y = Cumo::SFloat.zeros(4096)
      SLOW_FILL.call(x, 20_000_000, y)
      bits = y.gt(0)
      idx = Cumo::Int32.new(3).fill(0) + 7
      s.with do
        assert_equal(1, bits.aref_cpu(4095))
        assert_equal([42.0] * 3, y[idx].to_a)
        assert_equal(42.0, y.aref_cpu(0))
      end
    end

    # The bits are counted by a kernel, which on its own is ordered after the
    # work of its own stream only.
    test "count_true_cpu waits for what every stream writes" do
      x = Cumo::SFloat.new(4096).fill(1)
      count = lambda do |writer, reader, spins|
        y = Cumo::SFloat.zeros(4096)
        bits = Cumo::Bit.zeros(4096)
        Runtime.cudaDeviceSynchronize
        writer.use
        SLOW_FILL.call(x, spins, y)
        bits.store(y.gt(0))
        reader.use
        bits.count_true_cpu
      end
      streams = [Stream.null, Stream.new(non_blocking: true), Stream.new(non_blocking: true)]
      # The first use of a kernel can make the device wait, so one round goes first.
      count.call(streams[0], streams[1], 1)
      streams.permutation(2) do |writer, reader|
        assert_equal(4096, count.call(writer, reader, 20_000_000), "#{writer.ptr} to #{reader.ptr}")
      end
    end

    # So are the copies an RObject is made from, the one that brings a view
    # together too.
    test "an RObject takes what every stream writes" do
      x = Cumo::SFloat.new(64, 64).fill(1)
      cast = lambda do |writer, reader, spins, type, view|
        y = Cumo::SFloat.zeros(64, 64)
        source = type.zeros(64, 64)
        Runtime.cudaDeviceSynchronize
        writer.use
        SLOW_FILL.call(x, spins, y)
        source.store(type == Cumo::Bit ? y.gt(0) : y)
        reader.use
        Cumo::RObject.cast(source.public_send(view)).to_a.flatten.uniq
      end
      streams = [Stream.null, Stream.new(non_blocking: true), Stream.new(non_blocking: true)]
      { Cumo::SFloat => [42.0], Cumo::Bit => [1] }.each do |type, written|
        %i[itself transpose].each do |view|
          # The first use of a kernel can make the device wait, so one round goes first.
          cast.call(streams[0], streams[1], 1, type, view)
          streams.permutation(2) do |writer, reader|
            assert_equal(written, cast.call(writer, reader, 20_000_000, type, view), "#{type} #{view}, #{writer.ptr} to #{reader.ptr}")
          end
        end
      end
    end

    # The bytes go through the null stream, which a non-blocking one neither
    # waits for nor is waited for by.
    test "store_binary comes between what other streams do before and after it" do
      n = 4096
      x = Cumo::SFloat.new(n).fill(1)
      bytes = [7.0].pack("f") * n
      run = lambda do |before, current, after, spins|
        y = Cumo::SFloat.zeros(n)
        z = Cumo::SFloat.zeros(n)
        Runtime.cudaDeviceSynchronize
        before.use
        SLOW_FILL.call(x, spins, y)
        current.use
        y.store_binary(bytes)
        after.use
        ADD_ONE.call(y, z)
        Runtime.cudaDeviceSynchronize
        [y.to_a.uniq, z.to_a.uniq]
      end
      streams = [Stream.null, Stream.new(non_blocking: true), Stream.new(non_blocking: true)]
      # The first use of a kernel can make the device wait, so one round goes first.
      run.call(*streams, 1)
      [*streams.permutation, [streams[1]] * 3].each do |order|
        assert_equal([[7.0], [8.0]], run.call(*order, 20_000_000), order.map(&:ptr).join(" to "))
      end
    end

    test "from_binary on a stream waits for what still writes the chunk it takes" do
      n = 4096
      x = Cumo::SFloat.new(n).fill(1)
      bytes = [7.0].pack("f") * n
      Stream.new(non_blocking: true).use
      [1, 20_000_000].each do |spins|
        y = Cumo::SFloat.zeros(n)
        SLOW_FILL.call(x, spins, y)
        y.free
        a = Cumo::SFloat.from_binary(bytes)
        Runtime.cudaDeviceSynchronize
        assert_equal([7.0], a.to_a.uniq)
      end
    end

    # Counting waits for every stream there. The copy a transposed mask is read
    # from must not be taken before that.
    test "a list of indices reaches its place when converting an index changes the stream" do
      omit_unless_launches_return_early
      a = Cumo::Int32.new(64).seq
      x = Cumo::SFloat.new(1000).fill(1)
      y = Cumo::SFloat.new(1000)
      SLOW_FILL.call(x, 1, y)
      before, after = Array.new(2) { Stream.new(non_blocking: true) }
      switch = Object.new
      switch.define_singleton_method(:to_int) do
        after.use
        5
      end
      answers = Array.new(3) do
        before.use
        SLOW_FILL.call(x, 20_000_000, y)
        Cumo::Int64.new(64).fill(0).free
        view = a[[3] * 63 + [switch]]
        [before, after].each(&:synchronize)
        Stream.null.use
        view.to_a
      end
      assert_equal([[3] * 63 + [5]] * 3, answers)
    ensure
      Stream.null.use
    end

    test "where, where2 and mask in compatible mode read what every stream writes" do
      original = Cumo.compatible_mode_enabled?
      Cumo.enable_compatible_mode
      x = Cumo::SFloat.new(32, 32).fill(1)
      values = Cumo::Int32.new(32, 32).seq
      run = lambda do |writer, reader, spins, call|
        y = Cumo::SFloat.zeros(32, 32)
        bits = Cumo::Bit.zeros(32, 32)
        Runtime.cudaDeviceSynchronize
        writer.use
        SLOW_FILL.call(x, spins, y)
        bits.store(y.gt(0))
        reader.use
        call.call(bits.transpose)
      end
      writer = Stream.new(non_blocking: true)
      reader = Stream.new(non_blocking: true)
      {
        where: ->(bits) { [bits.where.size] },
        where2: ->(bits) { bits.where2.map(&:size) },
        mask: ->(bits) { [bits.mask(values).size] }
      }.each do |name, call|
        # The first use of a kernel can make the device wait, so one round goes first.
        run.call(writer, reader, 1, call)
        assert_equal(1024, run.call(writer, reader, 20_000_000, call).first, name.to_s)
      end
    ensure
      original ? Cumo.enable_compatible_mode : Cumo.disable_compatible_mode
    end

    # The scatter waits behind the slow kernel, and what takes its scratch next is
    # written on another stream.
    test "where and mask hold what their kernels read until they are done" do
      script = <<~RUBY
        require "cumo"
        include Cumo::CUDA
        SLOW = ElementwiseKernel.new("T x, int32 spins", "T y",
                                     "T acc = x; for (int k = 0; k < spins; k++) { acc = acc * 1.0000001f + 1e-7f; } y = acc", "slow")
        module Switching
          def allocate
            if $slow
              $slow.use
              $slow = nil
              SLOW.call($x, 20_000_000)
            end
            super
          end
        end
        [Cumo::Int32, Cumo::Int64].each { |k| k.prepend(Switching) }
        first, second = Array.new(2) { Stream.new(non_blocking: true) }
        $x = Cumo::SFloat.new(1000).fill(1)
        SLOW.call($x, 1)
        bits = Cumo::Bit.new(16_384).fill(1)
        values = Cumo::Int32.new(16_384).seq
        fine = [-> { bits.where }, -> { bits.mask(values) }].map do |call|
          first.use
          call.call
          Runtime.cudaDeviceSynchronize
          $slow = second
          result = call.call
          first.use
          taken = Array.new(8) { Cumo::UInt64.new(1025).fill(0) }
          result.to_a == (0...16_384).to_a && taken.size == 8
        end
        print fine
      RUBY
      assert_equal("[true, true]", run_child(script))
    end

    # A value can switch the stream while it is converted, and the buffer the
    # values are staged in goes back to the stream it was taken on.
    test "an Array written to elements apart holds its staging buffer until the copy is done" do
      omit_unless_launches_return_early
      n = 1024
      x = Cumo::SFloat.new(n).fill(1)
      y = Cumo::SFloat.zeros(n)
      SLOW_FILL.call(x, 1, y)
      first, second = Array.new(2) { Stream.new(non_blocking: true) }
      switch = Class.new(Numeric) do
        define_method(:to_f) do
          second.use
          SLOW_FILL.call(x, 20_000_000, y)
          3.0
        end
      end
      first.use
      a = Cumo::SFloat.zeros(2, n, 2)
      a[true, true, 0] = [[1.0] * n, [switch.new] + [3.0] * (n - 1)]
      first.use
      taken = Array.new(8) { Cumo::SFloat.new(n).fill(9) }
      Runtime.cudaDeviceSynchronize
      assert_equal([[9.0]] * 8, taken.map { |t| t.to_a.uniq })
      assert_equal([[1.0], [3.0]], a[true, true, 0].to_a.map(&:uniq))
    end

    # The pool hands an array the memory of one that was let go on the current
    # stream, where the kernels queued on it can still be running.
    test "set and launch on another stream wait for the current one when they give an array its memory" do
      omit_unless_launches_return_early
      n = 4096
      nines = "\x09".b * n
      slow = ElementwiseKernel.new("T x, int32 spins", "T y",
                                   "T acc = x; for (int k = 0; k < spins; k++) { acc = acc * 1.0000001f + 1e-7f; } y = acc", "slow")
      mod = Compiler.new.compile_with_cache(<<~CUDA)
        extern "C" __global__ void nines(unsigned char *y, unsigned char *z) {
          y[blockIdx.x * blockDim.x + threadIdx.x] = z[blockIdx.x * blockDim.x + threadIdx.x] = 9;
        }
      CUDA
      kernel = mod.get_function("nines")
      x = Cumo::SFloat.new(1000).fill(1)
      src = PinnedMemory.from_binary(nines)
      s = Stream.new(non_blocking: true)
      made, other = Array.new(2) { Cumo::UInt8.new(n).fill(0) }
      writes = {
        set: ->(a) { a.set(src, stream: s) },
        "launch, first": ->(a) { kernel.launch([a, other], grid: n / 256, block: 256, stream: s) },
        "launch, last": ->(a) { kernel.launch([other, a], grid: n / 256, block: 256, stream: s) }
      }
      slow.call(x, 1)
      writes.each_value { |write| write.call(made) }

      writes.each do |name, write|
        ahead = lambda do |a|
          Runtime.cudaDeviceSynchronize
          used = Array.new(8) { Cumo::UInt8.new(n).fill(7) }
          Runtime.cudaDeviceSynchronize
          slow.call(x, 40_000_000)
          used.each { |u| u.fill(7).free }
          write.call(a)
          s.synchronize
          !Stream.null.done?
        end
        fresh = Cumo::UInt8.new(n)
        assert_equal([false, true], [ahead.call(fresh), ahead.call(made)], name.to_s)
        assert_equal(nines, fresh.to_binary, name.to_s)
      end
    end

    # What the kernels queued before it still read has gone back to the pool.
    test "making the first stream waits for the device" do
      script = <<~RUBY
        require "cumo"
        include Cumo::CUDA
        slow = ElementwiseKernel.new("T x, int32 spins", "T y",
                                     "T acc = x; for (int k = 0; k < spins; k++) { acc = acc * 1.0000001f + 1e-7f; } y = acc", "slow")
        x = Cumo::SFloat.new(1000).fill(1)
        slow.call(x, 1)
        print(Array.new(2) do
          slow.call(x, 20_000_000)
          Stream.new(non_blocking: true)
          Stream.null.done?
        end)
      RUBY
      assert_equal("[true, false]", run_child(script))
    end

    # cudaDevAttrConcurrentManagedAccess
    def host_may_touch_memory_while_a_kernel_runs?
      Runtime.cudaDeviceGetAttributes(89, Runtime.cudaGetDevice) == 1
    end

    def omit_unless_launches_return_early
      omit "a launch waits for its kernel here" if ENV["CUDA_LAUNCH_BLOCKING"] == "1"
    end

    test "what a host loop answers is there for a stream used right after it" do
      omit_unless_launches_return_early
      n = 50_000
      a = Cumo::DFloat.new(n).seq
      objects = Cumo::RObject.cast(a)
      loops = {
        map: -> { a.map { |x| x } },
        map_with_index: -> { a.map_with_index { |x, _i| x } },
        cast_of_robject: -> { Cumo::DFloat.cast(objects) }
      }
      streams = [Stream.null, Stream.new(non_blocking: true)]
      loops.to_a.product([streams, streams.reverse]).each do |(name, body), (current, after)|
        5.times do
          current.use
          # Leaves something else in the chunk the result takes.
          Cumo::DFloat.new(n).fill(-1).free
          result = body.call
          after.use
          assert_equal(0, result.ne(a).count_true.to_i, name.to_s)
          Runtime.cudaDeviceSynchronize
        end
      end
    end

    test "a host loop reads and writes around other streams where the host may not touch memory while a kernel runs" do
      omit_unless_launches_return_early
      omit "the host may touch memory meanwhile here" if host_may_touch_memory_while_a_kernel_runs?
      x = Cumo::SFloat.new(4096).fill(1)
      y = Cumo::SFloat.zeros(4096)
      SLOW_FILL.call(x, 1, y)
      event = Event.new(timing: false)
      seen_running = false
      views = [[], [(0..-1) % 2], [[2, 0]], [true, [1, 0]]]
      cases = views.product(%i[map map_with_index], [false, true], %i[before in_the_block before_and_destroyed])
      [Stream.null, Stream.new(non_blocking: true)].product(cases).each do |current, (at, name, inplace, queued)|
        current.use
        a = at.size == 2 ? Cumo::Int32[[1, 2], [3, 4]] : Cumo::Int32[1, 2, 3]
        a = a[*at] unless at.empty?
        want = (a + 1).to_a
        other = Runtime.cudaStreamCreateWithFlags(Runtime::CUDA_STREAM_NON_BLOCKING)
        slow = lambda do
          on_stream(other) { SLOW_FILL.call(x, 10_000_000, y) }
          Runtime.cudaEventRecord(event.handle, other)
          seen_running ||= !event.done?
        end
        slow.call unless queued == :in_the_block
        Runtime.cudaStreamDestroy(other) if queued == :before_and_destroyed
        got = (inplace ? a.inplace : a).public_send(name) do |v, *|
          slow.call if queued == :in_the_block
          v + 1
        end
        message = "#{name}, inplace: #{inplace}, at: #{at}, queued #{queued}, null: #{current.null?}"
        # An element written in place goes through the null stream, after every
        # other one.
        assert(event.done?, message) if inplace
        assert_equal(want, got.to_a, message)
        Runtime.cudaStreamDestroy(other) unless queued == :before_and_destroyed
      end
      assert(seen_running)
    end

    test "a host loop leaves the other streams running where the host may touch memory meanwhile" do
      omit_unless_launches_return_early
      omit "the host has to wait here" unless host_may_touch_memory_while_a_kernel_runs?
      x = Cumo::SFloat.new(4096).fill(1)
      y = Cumo::SFloat.zeros(4096)
      a = Cumo::Int32[1, 2, 3]
      SLOW_FILL.call(x, 1, y)
      a.map { |v| v }
      s = Stream.new(non_blocking: true)
      # Tried again, since this process may be held up for longer than the
      # kernel runs.
      left_running = 3.times.any? do
        s.use
        SLOW_FILL.call(x, 50_000_000, y)
        Stream.null.use
        got = a.map { |v| v + 1 }
        running = !s.done?
        s.synchronize
        assert_equal([2, 3, 4], got.to_a)
        running
      end
      assert(left_running)
    end

    # An RObject array is host memory, so a kernel queued before the loop or by
    # its block can go on while the elements are read.
    test "a host loop over RObject does not wait for the device" do
      omit_unless_launches_return_early
      x = Cumo::SFloat.new(4096).fill(1)
      y = Cumo::SFloat.zeros(4096)
      a = Cumo::RObject[1, 2, 3]
      SLOW_FILL.call(x, 1, y)
      streams = [Stream.null, Stream.new(non_blocking: true)]
      streams.product(%i[each each_with_index map map_with_index], %i[before in_the_block]).each do |stream, name, queued|
        slow = lambda do
          stream.use
          SLOW_FILL.call(x, 10_000_000, y)
          Stream.null.use
        end
        a.public_send(name) { |v, *| v }
        left_running = 3.times.any? do
          slow.call if queued == :before
          a.public_send(name) do |v, *|
            slow.call if queued == :in_the_block && v == 1
            v
          end
          running = !stream.done?
          stream.synchronize
          running
        end
        assert(left_running, "#{name}, queued #{queued}, null: #{stream.null?}")
      end
    end

    test "marshal_dump of RObject does not wait for the device" do
      omit_unless_launches_return_early
      x = Cumo::SFloat.new(4096).fill(1)
      y = Cumo::SFloat.zeros(4096)
      a = Cumo::RObject[1, 2, 3]
      SLOW_FILL.call(x, 1, y)
      a.marshal_dump
      [Stream.null, Stream.new(non_blocking: true)].each do |stream|
        left_running = 3.times.any? do
          stream.use
          SLOW_FILL.call(x, 10_000_000, y)
          Stream.null.use
          got = a.marshal_dump
          running = !stream.done?
          stream.synchronize
          assert_equal([1, [3], 0, [1, 2, 3]], got)
          running
        end
        assert(left_running, "null: #{stream.null?}")
      end
    end

    test "an event is recorded, waited for, timed, and orders one stream after another" do
      start = Event.new
      assert_same(start, start.record)
      a = Cumo::SFloat.new(2048, 2048).fill(1)
      c = a.gemm(a)
      stop = Event.new.record
      stop.synchronize
      assert { stop.done? }
      ms = Cumo::CUDA.get_elapsed_time(start, stop)
      assert_operator ms, :>, 0.0
      assert_operator ms, :<, 10_000.0
      assert_equal(2048.0, c[0, 0].to_f)

      s1 = Stream.new(non_blocking: true)
      s2 = Stream.new(non_blocking: true)
      s1.use
      x = Cumo::SFloat.new(2048, 2048).fill(1)
      y = x.gemm(x)
      done = s1.record
      s2.use
      s2.wait_event(done)
      z = y + 1
      Stream.null.use
      s2.synchronize
      assert_equal(2049.0, z[0, 0].to_f)
      assert_equal([2049.0] * 2, z[1, 0...2].to_a)

      light = Event.new(timing: false).record
      assert_nothing_raised { light.synchronize }
      assert_raise(Cumo::CUDA::RuntimeError) { Cumo::CUDA.get_elapsed_time(start, light) }
      assert_raise(TypeError) { Event.new.record(0) }
    end

    test "a Function launches on a Stream it is given" do
      mod = Module.new
      mod.load(Compiler.new.compile_using_nvrtc(<<~CUDA))
        extern "C" __global__ void twice(float* y, const float* x, int n) {
          for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] = x[i] * 2;
        }
      CUDA
      s = Stream.new(non_blocking: true)
      x = Cumo::SFloat.new(1000).seq
      y = Cumo::SFloat.zeros(1000)
      f = mod.get_function("twice")
      s.wait_event(Stream.null.record(Event.new(timing: false)))
      f.launch([y, x, [1000].pack("l")], grid: 4, block: 256, stream: s)
      s.synchronize
      assert_equal((x * 2).to_a, y.to_a)
      assert_raise(TypeError) { f.launch([y, x, [1000].pack("l")], grid: 4, block: 256, stream: s.ptr) }
      s.with do
        y.fill(0)
        s.synchronize
        f.launch([y, x, [1000].pack("l")], grid: 4, block: 256, stream: Stream.null)
        Stream.null.synchronize
      end
      assert_equal((x * 2).to_a, y.to_a)
      destroyed = Stream.new
      destroyed.destroy
      assert_raise(ArgumentError) { f.launch([y, x, [1000].pack("l")], grid: 4, block: 256, stream: destroyed) }
      mod.unload
    end

    # The block's kernels are ordered after what the previous stream had
    # queued, so an input still being written on the null stream is read
    # complete. The kernel spins before it writes, so a block that did not
    # wait would read the zeros. z is allocated and add_one is compiled
    # beforehand, since either in the block would wait by itself.
    test "Stream#with orders the block after what the null stream had queued" do
      x = Cumo::SFloat.new(4096).fill(1)
      y = Cumo::SFloat.zeros(4096)
      z = Cumo::SFloat.zeros(4096)
      s = Stream.new(non_blocking: true)
      ADD_ONE.call(y, z)
      z.fill(0)
      SLOW_FILL.call(x, 20_000_000, y)
      s.with { ADD_ONE.call(y, z) }
      assert_equal([43.0] * 3, z[0...3].to_a)
    end

    # The host does not wait for a Stream.null.with block, and a non-blocking
    # stream is not ordered after the null stream by itself, so the stream has
    # to wait for the block's work before its next kernel reads it.
    test "work after Stream.null.with on a non-blocking stream reads what the block wrote" do
      x = Cumo::SFloat.new(4096).fill(1)
      y = Cumo::SFloat.zeros(4096)
      z = Cumo::SFloat.zeros(4096)
      s = Stream.new(non_blocking: true)
      ADD_ONE.call(y, z)
      z.fill(0)
      s.with do
        Stream.null.with { SLOW_FILL.call(x, 20_000_000, y) }
        ADD_ONE.call(y, z)
      end
      assert_equal([43.0] * 3, z[0...3].to_a)
    end

    test "a stream that is current in another thread of this Ractor cannot be destroyed there or here" do
      s = Stream.new(non_blocking: true)
      s.use
      assert_raise(ArgumentError) { Thread.new { Thread.current.report_on_exception = false; s.destroy }.value }
      assert_raise(ArgumentError) { s.destroy }
      assert_equal(6.0, Cumo::SFloat.new(4).seq.sum.to_f)
      Stream.null.use
      assert_nothing_raised { s.destroy }
      assert_nil(s.ptr)
      t = Stream.new
      Thread.new { t.use; Thread.stop }.tap { |th| sleep 0.05 until th.status == "sleep" }
      assert_raise(ArgumentError) { t.destroy }
    end

    test "a stream left current in a thread that ended can be destroyed" do
      s = Stream.new(non_blocking: true)
      worker = Thread.new do
        s.use
        Cumo::SFloat.new(4).seq.sum.to_f
      end
      worker.join
      assert_nothing_raised { s.destroy }
      assert_nil(s.ptr)
    end

    test "a stream current in two threads can be destroyed once both have ended" do
      s = Stream.new(non_blocking: true)
      gates = Array.new(2) { Queue.new }
      threads = gates.map do |gate|
        Thread.new do
          s.use
          gate.pop
        end
      end
      sleep 0.01 until threads.all? { |th| th.status == "sleep" }
      gates[0] << nil
      threads[0].join
      assert_raise(ArgumentError) { s.destroy }
      gates[1] << nil
      threads[1].join
      assert_nothing_raised { s.destroy }
    end

    test "a new thread starts on the null stream whatever an ended thread left current" do
      s = Stream.new(non_blocking: true)
      worker = Thread.new { s.use }
      worker.join
      fresh = Thread.new { Runtime.current_stream }
      assert_equal(0, fresh.value)
      s.destroy
    end

    test "a destroyed stream or event refuses to be used, and a dropped one is reclaimed" do
      s = Stream.new
      e = Event.new
      s.destroy
      e.destroy
      assert_raise(ArgumentError) { s.use }
      assert_raise(ArgumentError) { s.synchronize }
      assert_raise(ArgumentError) { e.record }
      assert_raise(ArgumentError) { Event.new.record(s) }
      assert_raise(ArgumentError) { Stream.new.wait_event(e) }
      assert_raise(ArgumentError) { Cumo::CUDA.get_elapsed_time(e, Event.new) }
      assert_nothing_raised { s.destroy }
      assert_nothing_raised { Stream.null.destroy }
      assert_raise(ArgumentError) { Runtime.cudaStreamDestroy(0) }
      10.times { Stream.new(non_blocking: true); Event.new }
      GC.start
      assert_nothing_raised { Stream.new.with { Cumo::SFloat.new(4).seq.sum } }
    end

    # What the four below watch: the pool keys a free chunk by the stream it
    # was allocated on, and the driver hands a stream address out again right
    # after a destroy.
    # An odd size, so that a free chunk another test left behind cannot stand
    # in for the one these allocate.
    BYTES = (1 << 18) + 512
    private_constant :BYTES

    # MemoryPool.enable, the handle and what the pool holds are all
    # process-wide, so each is put back here rather than in whichever
    # assertion failed. The handle may already be destroyed by the block.
    def on_a_fresh_stream
      pool = MemoryPool.enable
      begin
        GC.start
        MemoryPool.free_all_blocks
        handle = Runtime.cudaStreamCreateWithFlags(Runtime::CUDA_STREAM_NON_BLOCKING)
        begin
          yield handle
        ensure
          begin
            Runtime.cudaStreamDestroy(handle)
          rescue StandardError
            nil # the block destroyed it, or CUDA refused
          ensure
            Runtime.cudaDeviceSynchronize
            MemoryPool.free_all_blocks
          end
        end
      ensure
        MemoryPool.disable unless pool
      end
    end

    # NArray#free rather than the GC: a chunk only reaches an arena once the
    # array that holds it lets go, and a dropped one is collected or not.
    def chunk_in_the_arena_of(stream)
      a = Cumo::SFloat.new(BYTES / 4)
      before = MemoryPool.free_bytes
      on_stream(stream) { a.allocate }
      a.free
      assert_equal(BYTES, MemoryPool.free_bytes - before)
    end

    def bytes_asked_of_cuda_for(stream)
      grew = nil
      a = Cumo::SFloat.new(BYTES / 4)
      on_stream(stream) do
        before = MemoryPool.total_bytes
        a.allocate
        grew = MemoryPool.total_bytes - before
      end
      a.free
      grew
    end

    # One thread spins for a while and then writes the whole array, so that
    # the write is still to come when the lines below run. How long it spins
    # only decides whether the old code would be caught, not what is asserted.
    def write_later(array, value)
      spin = Cumo::CUDA::ElementwiseKernel.new(
        "float32 v, uint64 cycles, uint64 len", "raw float32 z",
        "unsigned long long t0 = clock64(); unsigned long long t = t0;" \
        "while (t - t0 < cycles) { t = clock64(); }" \
        "for (unsigned long long k = 0; k < len; ++k) { z[k] = v; }",
        "stream_test_spin_then_fill"
      )
      spin.call(value, 1 << 28, array.size, array, size: 1)
    end

    # Not to the stream that takes its address, which is the whole point, but
    # to whichever one asks next.
    test "a chunk of a destroyed stream goes to the stream that asks next" do
      omit_unless_total_bytes_counts_arrays
      on_a_fresh_stream do |handle|
        chunk_in_the_arena_of(handle)
        Runtime.cudaStreamDestroy(handle)
        # A wait that began after it was freed has come back, so nothing can
        # be writing it. Asked for here rather than left to whatever ran
        # before this test.
        Runtime.cudaDeviceSynchronize
        assert_equal(0, bytes_asked_of_cuda_for(0))
      end
    end

    # The stream a chunk was allocated on is not the only one that can be
    # writing it, so a destroy says nothing about what is still to come.
    test "the memory of a destroyed stream is not handed out while a write to it is still queued" do
      omit_unless_total_bytes_counts_arrays
      on_a_fresh_stream do |handle|
        a = Cumo::SFloat.new(BYTES / 4)
        on_stream(handle) { a.allocate }
        write_later(a, 7.0) # on the null stream, which handle is not ordered with
        a.free
        Runtime.cudaStreamDestroy(handle)
        elsewhere = Stream.new(non_blocking: true)
        begin
          # No wait that covers the queued write has come back, so the chunk
          # is not handed over whether that write has landed or not.
          assert_equal(BYTES, bytes_asked_of_cuda_for(elsewhere.handle))
          # that one's own chunk out of the way, so that the next question is
          # about the one which was retired
          MemoryPool.free_all_blocks(elsewhere.handle)
          Runtime.cudaDeviceSynchronize
          assert_equal(0, bytes_asked_of_cuda_for(elsewhere.handle))
        ensure
          elsewhere.destroy
        end
      end
    end

    test "the destroy keeps the memory of the stream, and free_all_blocks hands it back" do
      omit_unless_total_bytes_counts_arrays
      on_a_fresh_stream do |handle|
        chunk_in_the_arena_of(handle)
        held = MemoryPool.total_bytes
        Runtime.cudaStreamDestroy(handle)
        assert_equal(held, MemoryPool.total_bytes)
        # no longer in the arena of the handle
        MemoryPool.free_all_blocks(handle)
        assert_equal(held, MemoryPool.total_bytes)
        MemoryPool.free_all_blocks
        assert_operator(held - MemoryPool.total_bytes, :>=, BYTES)
      end
    end

    # Before the arenas of destroyed streams were kept apart, the next stream
    # on the same address took over the arena, which is what kept this loop
    # from growing. Keeping them apart has to hand the memory back some other
    # way, or every stream a program destroys costs what it had cached.
    test "memory let go while one stream still has a write to it queued does not go to another" do
      pool = MemoryPool.enable
      n = 1 << 18
      write_later(Cumo::SFloat.new(n).allocate, 1.0) # compiles the kernel
      streams = []
      made = -> { Stream.new(non_blocking: true).tap { |s| streams << s } }
      null = -> { Stream.null }
      then_do = {
        nothing: ->(_) {},
        wait_for_its_own: :synchronize.to_proc,
        destroy_its_own: ->(s) { Runtime.cudaStreamDestroy(streams.delete(s).handle) unless s.null? }
      }
      [[null, made], [made, null], [made, made]].product(then_do.to_a).each do |(from, by), (name, call)|
        Runtime.cudaDeviceSynchronize
        MemoryPool.free_all_blocks
        own = from.call
        a = Cumo::SFloat.new(n)
        on_stream(own.handle) { a.allocate }
        on_stream(by.call.handle) { write_later(a, 7.0) }
        a.free
        call.call(own)
        b = Cumo::SFloat.new(n)
        on_stream(made.call.handle) { b.fill(1) }
        Runtime.cudaDeviceSynchronize
        assert_equal(0, b.ne(1).count_true.to_i, name.to_s)
      end
    ensure
      MemoryPool.disable unless pool
      streams&.each(&:destroy)
    end

    test "a loop of streams that are used and destroyed does not grow the pool" do
      pool = MemoryPool.enable
      GC.start
      MemoryPool.free_all_blocks
      base = MemoryPool.total_bytes
      bytes = 1 << 24
      16.times do
        stream = Stream.new(non_blocking: true)
        stream.with { Cumo::SFloat.new(bytes / 4).seq.sum }
        stream.destroy
        GC.start # so that the arrays of this round are free for the next one
      end
      assert_operator(MemoryPool.total_bytes - base, :<, bytes * 8)
    ensure
      MemoryPool.disable unless pool
    end

    # Resolving a handle is to_int, which is Ruby, and these calls used to
    # resolve both of theirs inside one argument list: the handle checked
    # first was already gone by the time CUDA was given it.
    test "a handle destroyed while the other one is resolved is refused" do
      s = Stream.new
      e = Event.new
      h = Object.new
      h.define_singleton_method(:to_int) do
        s.destroy
        e.handle
      end
      assert_raise(ArgumentError) { Runtime.cudaStreamWaitEvent(s.handle, h) }

      s2 = Stream.new
      e2 = Event.new
      h2 = Object.new
      h2.define_singleton_method(:to_int) do
        s2.destroy
        e2.handle
      end
      assert_raise(ArgumentError) { Runtime.cudaEventRecord(h2, s2.handle) }

      # Which of the two C evaluates first is not fixed, so both ways round.
      s3 = Stream.new
      e3 = Event.new
      h3 = Object.new
      h3.define_singleton_method(:to_int) do
        e3.destroy
        s3.handle
      end
      assert_raise(ArgumentError) { Runtime.cudaStreamWaitEvent(h3, e3.handle) }

      s4 = Stream.new
      e4 = Event.new
      h4 = Object.new
      h4.define_singleton_method(:to_int) do
        e4.destroy
        s4.handle
      end
      assert_raise(ArgumentError) { Runtime.cudaEventRecord(e4.handle, h4) }
      [s2, s3, s4].each(&:destroy)
    end

    # Drops a stream that is current in this thread, has its destroy refused, and
    # answers with the handle once no thread has it current.
    def refused_stream
      GC.disable
      handle = Thread.new { Stream.new.handle }.value
      Runtime.current_stream = handle
      GC.enable
      GC.start
      Stream.new.destroy
      assert_equal(6.0, Cumo::SFloat.new(4).seq.sum.to_f)
      handle
    ensure
      GC.enable
      Runtime.current_stream = 0
    end

    def live_stream?(handle)
      Runtime.cudaStreamQuery(handle)
      true
    rescue ArgumentError
      false
    end

    # The destroy of a collected stream is refused while a thread has it current,
    # and nothing asked again, so it stayed with the memory the pool held for it.
    test "a dropped stream is destroyed once no thread has it current" do
      left = Array.new(10) do
        handle = refused_stream
        GC.start
        Stream.new.destroy
        live_stream?(handle)
      end
      assert_operator(5, :>, left.count(true))
    end

    # The driver hands the address of a destroyed stream out again.
    test "a stream that took the handle of a dropped one is not destroyed for it" do
      10.times do
        Runtime.cudaStreamDestroy(refused_stream)
        streams = Array.new(32) { Runtime.cudaStreamCreateWithFlags(Runtime::CUDA_STREAM_DEFAULT) }
        GC.start
        Stream.new.destroy
        assert_equal(streams, streams.select { |handle| live_stream?(handle) })
      ensure
        streams&.each { |handle| Runtime.cudaStreamDestroy(handle) if live_stream?(handle) }
      end
    end

    # Lets go of the handle in the block, which answers with it, and makes others
    # of the class until one of them is given the same.
    def another_with_the_handle(klass)
      10.times do
        handle = yield
        made = Array.new(32) { klass.new }
        taken = made.find { |x| x.ptr == handle }
        return taken if taken
      end
      omit("the driver did not give the handle again")
    end

    # The waits for the device that the block asks Runtime for.
    def waits(&)
      calls = []
      TracePoint.new(:c_call) { |t| calls << t.method_id if t.method_id == :cudaDeviceSynchronize }.enable(&)
      calls
    end

    test "a stream whose handle is another's by now is refused" do
      [->(s) { Runtime.cudaStreamDestroy(s.ptr) }, ->(s) { Stream.of(s.ptr, s.serial).destroy }].each do |let_go|
        old = nil
        taken = another_with_the_handle(Stream) { (old = Stream.new).ptr.tap { let_go.call(old) } }
        assert_equal(taken.ptr, old.ptr)
        [
          -> { old.use },
          -> { old.with { flunk } },
          -> { old.handle },
          -> { old.synchronize },
          -> { old.done? },
          -> { old.record },
          -> { Event.new.record(old) },
          -> { old.wait_event(Event.new) }
        ].each do |use|
          assert_raise_message("the stream is destroyed") { use.call }
        end
        assert_equal([], waits { old.destroy })
        assert_same(taken, taken.with { Stream.current })
        assert_equal(true, taken.synchronize.done?)
      end
    end

    test "an event whose handle is another's by now is refused" do
      [->(e) { Runtime.cudaEventDestroy(e.ptr) }, ->(e) { Runtime.destroy_event(e.ptr, Runtime.event_serial(e.ptr)) }].each do |let_go|
        old = nil
        taken = another_with_the_handle(Event) { (old = Event.new).ptr.tap { let_go.call(old) } }
        assert_equal(taken.ptr, old.ptr)
        [
          -> { old.handle },
          -> { old.record },
          -> { old.synchronize },
          -> { old.done? },
          -> { Stream.null.wait_event(old) },
          -> { Cumo::CUDA.get_elapsed_time(old, taken) }
        ].each do |use|
          assert_raise_message("the event is destroyed") { use.call }
        end
        assert_nothing_raised { old.destroy }
        assert_equal(true, taken.record.synchronize.done?)
      end
    end

    test "an event that took the handle of a dropped one is not destroyed for it" do
      GC.disable
      # Many at once, since an allocator may keep the first freed ones to itself.
      made = Thread.new do
        dropped = Array.new(32) { Event.new.ptr }
        dropped.each { |event| Runtime.cudaEventDestroy(event) }
        [dropped, Array.new(64) { Runtime.cudaEventCreateWithFlags(Runtime::CUDA_EVENT_DEFAULT) }]
      end
      dropped, events = made.value
      GC.enable
      GC.start
      Event.new.destroy
      assert_nothing_raised { events.each { |event| Runtime.cudaEventQuery(event) } }
      omit("the driver did not give the handle again") unless dropped.intersect?(events)
    ensure
      GC.enable
      events&.each { |event| Runtime.destroy_event(event, Runtime.event_serial(event)) }
    end

    # What is destroyed before its serial is read has none.
    test "a stream or an event without a serial is a destroyed one" do
      ptr = Runtime.cudaStreamCreateWithFlags(Runtime::CUDA_STREAM_DEFAULT)
      Runtime.cudaStreamDestroy(ptr)
      Runtime.bind_stream(ptr, 0)
      assert_raise_message("the stream is destroyed") { Stream.current.handle }
      assert_raise_message("the current stream has been destroyed") { Cumo::SFloat.new(4).seq }
      Stream.null.use
      create = TracePoint.new(:c_return) do |t|
        Runtime.cudaEventDestroy(t.return_value) if t.method_id == :cudaEventCreateWithFlags
      end
      event = create.enable { Event.new }
      assert_raise_message("the event is destroyed") { event.handle }
    end

    # It raised for the previous stream instead, and left the stream of the block
    # current.
    test "Stream#with ends as its block does where that destroys the previous stream" do
      outer = Stream.new
      inner = Stream.new
      outer.use
      assert_equal(:answer, inner.with { outer.destroy; :answer })
      assert_not_equal(inner.ptr, Runtime.current_stream)
      assert_raise_message("the current stream has been destroyed") { Cumo::SFloat.new(4).seq }
      assert_raise_message("the current stream has been destroyed") { inner.with { flunk } }
      Stream.null.use
      assert_nothing_raised { inner.destroy }

      [Stream.new, Stream.null].each do |within|
        outer = Stream.new
        assert_raise_message("of the block") { outer.with { within.with { outer.destroy; raise "of the block" } } }
        assert_equal(0, Runtime.current_stream)
      end
    end

    test "Stream#with waits for the device where its own stream is gone" do
      inner = Stream.new
      [
        ->(s) { s.with { inner.with { Runtime.cudaStreamDestroy(s.ptr) } } },
        ->(s) { s.with { Stream.null.with { Runtime.cudaStreamDestroy(s.ptr) } } }
      ].each do |destroyed_inside|
        assert_equal([:cudaDeviceSynchronize], waits { destroyed_inside.call(Stream.new) })
      end
    end

    test "Stream#with does not put another stream back for the previous one" do
      [Stream.new, Stream.null].each do |within|
        taken = nil
        10.times do
          previous = Stream.new.use.ptr
          within.with do
            Runtime.cudaStreamDestroy(previous)
            taken = Array.new(32) { Stream.new }.find { |s| s.ptr == previous }
          end
          break if taken
          Stream.null.use
        end
        omit("the driver did not give the handle again") unless taken
        assert_equal(taken.ptr, Runtime.current_stream)
        assert_not_same(taken, Stream.current)
        assert_raise_message("the current stream has been destroyed") { Cumo::SFloat.new(4).seq }
        taken.use
        assert_same(taken, Stream.current)
        assert_equal(6.0, Cumo::SFloat.new(4).seq.sum.to_f)
        Stream.null.use
      end
    end

    test "Stream.current is one object for a stream made through Runtime" do
      handle = Runtime.cudaStreamCreateWithFlags(Runtime::CUDA_STREAM_DEFAULT)
      Runtime.current_stream = handle
      current = Stream.current
      assert_equal(handle, current.handle)
      assert_same(current, Stream.current)
      Stream.null.use
      assert_nothing_raised { current.destroy }
      assert_raise(ArgumentError) { Runtime.cudaStreamSynchronize(handle) }
    end

    test "Stream.current is not a destroyed stream that had the handle before" do
      checked = 10.times.any? do
        old = Stream.new
        Runtime.cudaStreamDestroy(old.ptr)
        handles = Array.new(32) { Runtime.cudaStreamCreateWithFlags(Runtime::CUDA_STREAM_DEFAULT) }
        next unless handles.include?(old.ptr)
        Runtime.current_stream = old.ptr
        current = Stream.current
        assert_not_same(old, current)
        assert_same(current, Stream.current)
        assert_equal(true, current.synchronize.done?)
        true
      ensure
        Stream.null.use
        handles&.each { |handle| Runtime.cudaStreamDestroy(handle) }
      end
      omit("the driver did not give the handle again") unless checked
    end

    # Destroying a stream converted its handle three times, so a to_int that
    # answers differently each time got past the check that a stream current
    # in a thread of this Ractor is not destroyed.
    test "the handle of a stream being destroyed is converted once" do
      s = Stream.new
      other = Stream.new
      s.use
      n = 0
      h = Object.new
      h.define_singleton_method(:to_int) do
        n += 1
        n == 2 ? other.handle : s.handle
      end
      assert_raise(ArgumentError) { Runtime.cudaStreamDestroy(h) }
      assert_equal(1, n)
      Stream.null.use
      s.destroy
      other.destroy
    end
  end
end
