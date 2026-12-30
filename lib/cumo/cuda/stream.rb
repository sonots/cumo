# frozen_string_literal: true

module Cumo::CUDA
  # A CUDA stream. Cumo launches every kernel and copy on the current stream
  # of the thread, which is the null stream until a Stream is used.
  #
  #   s = Cumo::CUDA::Stream.new
  #   s.with { c = a.gemm(b) }   # queued on s, and waited for on the way out
  #
  # Fibers share a thread's current stream.
  class Stream
    LIVE = LiveHandles.new
    private_constant :LIVE

    attr_reader :ptr

    # The null stream, the default stream of CUDA.
    def self.null
      @null ||= allocate.tap { |s| s.instance_variable_set(:@ptr, 0) }
    end

    # The Stream whose handle is the thread's current stream.
    def self.current
      ptr = Runtime.current_stream
      return null if ptr == 0
      LIVE[ptr] ||= allocate.tap { |s| s.instance_variable_set(:@ptr, ptr) }
    end

    # @private
    def self.destroyer(ptr)
      proc do
        Runtime.cudaStreamDestroy(ptr)
      rescue ArgumentError
        # Refused while a thread has the stream current, or destroyed already.
        false if live?(ptr)
      rescue StandardError
        nil
      ensure
        # Handing it back is what waits, and a program that works on the null
        # stream alone never waits for the device: without this the memory of
        # a stream nobody destroyed would be neither reusable nor returnable.
        MemoryPool.free_retired_blocks rescue nil
      end
    end

    # @private
    def self.live?(ptr)
      Runtime.cudaStreamQuery(ptr)
      true
    rescue StandardError
      false
    end

    # Creates a CUDA stream. A non_blocking stream has no implicit ordering with the null stream in either direction.
    def initialize(non_blocking: false)
      flags = non_blocking ? Runtime::CUDA_STREAM_NON_BLOCKING : Runtime::CUDA_STREAM_DEFAULT
      LIVE.sweep
      @ptr = Runtime.cudaStreamCreateWithFlags(flags)
      LIVE.own(@ptr, self, self.class.destroyer(@ptr))
    end

    # Returns true for the null stream, the one Stream.null returns.
    def null?
      @ptr == 0
    end

    # The handle of a stream that has not been destroyed.
    def handle
      raise ArgumentError, "the stream is destroyed" if @ptr.nil?
      @ptr
    end

    # Makes this the current stream of the thread until another is used.
    def use
      Runtime.current_stream = handle
      self
    end

    # Runs the block with this as the current stream, waits for everything
    # the block queued, and puts the previous stream back. The block's work
    # is ordered after what the previous stream had queued, and nothing the
    # block started is left running once it returns. The null stream is the
    # exception. The host does not wait for it, and the previous stream is
    # ordered after what the block queued on the null stream instead.
    def with
      before = Stream.current
      if before.handle != handle
        wait_event(before.record(Event.new(timing: false)))
      end
      Runtime.current_stream = handle
      begin
        yield self
      ensure
        begin
          if !null?
            synchronize
          elsif before.handle != handle
            # A non-blocking stream is not ordered after the null stream by
            # itself, so it waits for the block's work there on the device.
            before.wait_event(record(Event.new(timing: false)))
          end
        ensure
          Runtime.current_stream = before.handle
        end
      end
    end

    # Waits for everything queued on the stream.
    # @return [self]
    def synchronize
      Runtime.cudaStreamSynchronize(handle)
      self
    end

    # Returns true if everything queued on the stream has finished, without waiting for it.
    def done?
      Runtime.cudaStreamQuery(handle)
    end

    # Records an event after everything queued so far, and returns it.
    def record(event = nil)
      (event || Event.new).record(self)
    end

    # Makes everything queued after this call wait for the event.
    def wait_event(event)
      Runtime.cudaStreamWaitEvent(handle, event.handle)
      self
    end

    # Destroys the stream, waits for the device and hands back the memory the
    # pool held for the stream. The wait is for the whole device because any
    # stream can have queued a write to that memory, and what is handed back is
    # the free buffers of it: what a buffer still partly in use holds waits for
    # the rest of it. The null stream is left as it is. A stream that is
    # current in a thread of this Ractor is refused, and stays usable.
    def destroy
      return if @ptr.nil? || null?
      ptr = @ptr
      begin
        Runtime.cudaStreamDestroy(ptr)
      rescue Cumo::CUDA::RuntimeError
        # The handle is out of the live set whatever CUDA answered, so this
        # object may not name it again: the driver hands the address out
        # again, and destroying it then would take another stream down. An
        # ArgumentError leaves the stream as it was, and is refused for one
        # that is still ours.
        forget
        raise
      end
      forget
      Runtime.cudaDeviceSynchronize
      MemoryPool.free_retired_blocks
    end

    private

    # Lets go of the handle, which is no longer this object's to destroy.
    def forget
      ObjectSpace.undefine_finalizer(self)
      LIVE.delete(@ptr) if LIVE[@ptr].equal?(self)
      @ptr = nil
    end
  end
end
