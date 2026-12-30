# frozen_string_literal: true

require "timeout"
require_relative "test_helper"

class NArrayRactorTest < CumoTestBase
  if respond_to?(:ractor)
    ractor keep: true

    def test_rand_in_two_ractors
      rs = 2.times.map { Ractor.new { 20.times.map { Cumo::DFloat.new(1000).rand.to_a } } }
      a, b = Timeout.timeout(60) { rs.map { |r| r.respond_to?(:take) ? r.take : r.value } }
      assert_empty(a & b)
    end

    # searchsorted picks its type from tables, which a Ractor other than the
    # main one can read only once they are frozen through.
    def test_searchsorted_in_a_ractor
      r = Ractor.new do
        promoted = Cumo::UInt32[1, 3_000_000_000].searchsorted(Cumo::Int32[5]).to_a
        sorted = Cumo::DFloat[3, 1, 2].searchsorted([2.5], sorter: [1, 2, 0]).to_a
        [promoted, sorted]
      end
      assert_equal([[1], [2]], Timeout.timeout(60) { r.respond_to?(:take) ? r.take : r.value })
    end

    # A destroy reaches the live set, but not the threads of another Ractor
    # that have the handle current, and a launch on the released stream took
    # the process down with it.
    def test_launch_on_a_stream_another_ractor_destroyed
      a = Cumo::SFloat.new(16)
      stream = Cumo::CUDA::Stream.new(non_blocking: true)
      handle = stream.handle
      stream.use
      a.seq # so that this thread has been told the stream is live
      r = Ractor.new(handle) do |h|
        Cumo::CUDA::Runtime.cudaStreamDestroy(h)
        :destroyed
      end
      assert_equal(:destroyed, Timeout.timeout(60) { r.respond_to?(:take) ? r.take : r.value })
      assert_raise(ArgumentError) { a.seq }
      # the pool asks for the stream of its own, before any launch
      assert_raise(ArgumentError) { Cumo::SFloat.new(16).allocate }
      assert_equal(handle, Cumo::CUDA::Runtime.current_stream)
      Cumo::CUDA::Runtime.current_stream = 0
      assert_equal(120.0, a.seq.sum.to_f)
    ensure
      Cumo::CUDA::Runtime.current_stream = 0
      release_destroyed_stream(stream)
    end

    # A view took a wait another Ractor had only begun for one that was over,
    # and read an index array that was still being filled.
    def test_index_view_read_while_another_ractor_waits
      out = run_child(<<~RUBY)
        require "cumo"
        Warning[:experimental] = false
        waiter = Ractor.new do
          a = Cumo::RObject[1]
          t = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 3
          a.sum while Process.clock_gettime(Process::CLOCK_MONOTONIC) < t
        end
        reader = Ractor.new do
          n = 1 << 16
          slow = Cumo::SFloat.new(3000, 3000).seq
          slow.dot(slow).free
          a = Cumo::Int32.new(n).seq
          order = Array.new(n) { |i| (i * 7 + 1) % n }
          wrong = 0
          t = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 2.5
          while Process.clock_gettime(Process::CLOCK_MONOTONIC) < t
            Cumo::Int64.zeros(n).free
            view = a[order]
            slow.dot(slow).free
            turned = view.reverse
            wrong += 1 if Array.new(8) { |i| turned[i].to_i } != order.last(8).reverse
          end
          wrong
        end
        wrong, = [reader, waiter].map { |r| r.respond_to?(:take) ? r.take : r.value }
        print "wrong: \#{wrong}"
      RUBY
      assert_match(/wrong: 0\z/, out)
    end

    # The driver hands a stream's address out again soon after a destroy, so
    # the address alone does not say whether the stream a thread bound is the
    # one that holds it now.
    def test_launch_on_a_stream_whose_address_was_reused
      a = Cumo::SFloat.new(16)
      stream = Cumo::CUDA::Stream.new(non_blocking: true)
      handle = stream.handle
      stream.use
      a.seq
      r = Ractor.new(handle) do |h|
        flags = Cumo::CUDA::Runtime::CUDA_STREAM_NON_BLOCKING
        Cumo::CUDA::Runtime.cudaStreamDestroy(h)
        # Which address a create answers with is the driver's to pick, so it
        # is asked until it picks the one that was let go.
        found = nil
        64.times do
          again = Cumo::CUDA::Runtime.cudaStreamCreateWithFlags(flags)
          if again == h
            found = again
            break
          end
          Cumo::CUDA::Runtime.cudaStreamDestroy(again)
        end
        found
      end
      reused = Timeout.timeout(60) { r.respond_to?(:take) ? r.take : r.value }
      omit("the driver did not hand the address out again") if reused.nil?
      assert_raise(ArgumentError) { a.seq }
      Cumo::CUDA::Runtime.current_stream = 0
      # and the binding left on the address does not stand in the way of the
      # stream that holds it now
      assert_nil(Cumo::CUDA::Runtime.cudaStreamDestroy(reused))
      reused = nil
    ensure
      Cumo::CUDA::Runtime.current_stream = 0
      Cumo::CUDA::Runtime.cudaStreamDestroy(reused) if reused.is_a?(Integer)
      release_destroyed_stream(stream)
    end

    # Up to Ruby 4.0 a finalizer runs in the Ractor whose GC found the object,
    # where it raised on the table of live handles and left the handle behind.
    def test_handles_collected_by_the_gc_of_another_ractor
      out = run_child(<<~RUBY)
        require "cumo"
        Warning[:experimental] = false
        cuda = Cumo::CUDA
        makers = [-> { cuda::Stream.new }, -> { cuda::Event.new }, -> { cuda::PinnedMemory.new(4096) }]
        queries = %i[cudaStreamQuery cudaEventQuery pinned_size]
        handles = makers.map { |make| Thread.new { Array.new(20) { make.call.handle } }.value }
        r = Ractor.new { GC.start }
        r.respond_to?(:value) ? r.value : r.take
        GC.start if RUBY_VERSION >= "4.1" # where a Ractor collects only what it made
        cuda::Stream.new
        cuda::Event.new
        begin
          cuda::PinnedMemory.new(4096, flags: 1 << 20)
          print "not refused "
        rescue cuda::RuntimeError
          # The one that fails may be the one that needed the memory.
        end
        left = queries.zip(handles).map do |query, list|
          list.count do |handle|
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

    # Only the main Ractor can tell that one of its threads has the stream
    # current, so the GC of another one must not destroy it.
    def test_a_dropped_stream_stays_current_after_the_gc_of_another_ractor
      out = run_child(<<~RUBY)
        require "cumo"
        Warning[:experimental] = false
        Thread.new { $stream = Cumo::CUDA::Stream.new.handle }.join
        Cumo::CUDA::Runtime.current_stream = $stream
        r = Ractor.new { GC.start }
        r.respond_to?(:value) ? r.value : r.take
        Cumo::CUDA::Stream.new
        print Cumo::SFloat.new(4).seq.sum.to_f
      RUBY
      assert_equal("6.0", out)
    end

    # The handle may belong to another stream by the time this one is collected.
    # The destroy took the memory of the stream out of the arena of the handle,
    # so that one arena is no longer where it is.
    def release_destroyed_stream(stream)
      stream&.__send__(:forget)
      Cumo::CUDA::MemoryPool.free_retired_blocks
    end

    data(:dtype, TYPES, keep: true)
    def test_non_frozen(data)
      dtype = data.fetch(:dtype)
      ary = random_array(dtype)
      r = Ractor.new(ary) { |x| x }
      ary2 = r.respond_to?(:take) ? r.take : r.value
      assert_equal(ary, ary2)
      assert_not_same(ary, ary2)
    end

    def test_frozen(data)
      dtype = data.fetch(:dtype)
      ary1 = random_array(dtype)
      ary1.freeze
      r = Ractor.new(ary1) do |ary2|
        [ary2, ary2 * 10]
      end
      ary2, res = r.respond_to?(:take) ? r.take : r.value
      assert_equal((dtype != Cumo::RObject),
                   ary1.equal?(ary2))
      assert_equal(ary1 * 10, res)
    end

    def test_parallel(data)
      dtype = data.fetch(:dtype)
      ary1 = random_array(dtype, 100000)
      r1 = Ractor.new(ary1) do |ary2|
        ary2 * 10
      end
      r2 = Ractor.new(ary1) do |ary4|
        ary4 * 10
      end
      result1 = r1.respond_to?(:take) ? r1.take : r1.value
      result2 = r2.respond_to?(:take) ? r2.take : r2.value
      assert_equal(result1, result2)
    end

    # Every type but RObject is shareable once frozen, so loops in two Ractors
    # reach the hold count of the same array with no lock between them. A
    # dropped increment takes the protection off an array a loop is still
    # walking; a dropped decrement leaves a hold nobody can take off. The
    # reshape! of a view is what asks the count: a frozen array refuses every
    # other way in before it ever looks.
    def test_the_hold_count_survives_loops_in_four_ractors
      a = Ractor.make_shareable(Cumo::DFloat.new(4).seq)
      Timeout.timeout(120) do
        20.times do |round|
          rs = 4.times.map { Ractor.new(a) { |x| 2000.times { x + x } } }
          rs.each { |r| r.respond_to?(:take) ? r.take : r.value }
          begin
            a[0..3].reshape!(4)
          rescue StandardError => e
            flunk("round #{round}: #{e.message}")
          end
        end
      end
    end

    def test_a_live_hold_is_not_lost_to_loops_in_four_ractors
      b = Ractor.make_shareable(Cumo::DFloat.new(4).seq)
      enum = Enumerator.new { |y| b.each { |x| y << x } }
      enum.next
      Timeout.timeout(120) do
        rs = 4.times.map { Ractor.new(b) { |x| 2000.times { x + x } } }
        rs.each { |r| r.respond_to?(:take) ? r.take : r.value }
      end
      e = assert_raise(RuntimeError) { b[0..3].reshape!(4) }
      assert_match(/in use by an operation/, e.message)
    end

    def random_array(dtype, n=1000)
      case dtype
      when Cumo::DFloat, Cumo::SFloat, Cumo::DComplex, Cumo::SComplex
        dtype.new(n).rand_norm
      else
        dtype.new(n).rand(10)
      end
    end
  end
end
