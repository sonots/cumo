# frozen_string_literal: true

module Cumo::CUDA
  # A CUDA stream. Cumo launches every kernel and copy on the current stream
  # of the thread, which is the null stream until a Stream is used.
  #
  #   s = Cumo::CUDA::Stream.new
  #   s.with { c = a.gemm(b) }   # queued on s, and waited for on the way out
  #
  # Fibers share a thread's current stream. A stream cannot be copied: dup and
  # clone raise TypeError.
  class Stream
    include Uncopyable

    LIVE = LiveHandles.new
    private_constant :LIVE

    attr_reader :ptr

    # Tells the stream from a later one that the driver gives the same handle.
    # @private
    attr_reader :serial

    # The null stream, the default stream of CUDA.
    def self.null
      @null ||= of(0, 0)
    end

    # The Stream that is the thread's current stream.
    def self.current
      ptr, serial = Runtime.stream_binding
      return null if ptr == 0
      owner = LIVE[ptr]
      return owner if owner && owner.serial == serial
      stream = of(ptr, serial)
      LIVE[ptr] = stream if stream.live?
      stream
    end

    # @private
    def self.of(ptr, serial)
      allocate.tap do |s|
        s.instance_variable_set(:@ptr, ptr)
        s.instance_variable_set(:@serial, serial)
      end
    end

    # @private
    def self.destroyer(ptr, serial)
      proc do
        # Not while a thread has the stream current.
        next false unless Runtime.destroy_stream(ptr, serial)
        # Handing it back is what waits, and a program that works on the null
        # stream alone never waits for the device: without this the memory of
        # a stream nobody destroyed would be neither reusable nor returnable.
        MemoryPool.free_retired_blocks
      rescue StandardError
        nil
      end
    end

    # Creates a CUDA stream. A non_blocking stream has no implicit ordering with the null stream in either direction.
    def initialize(non_blocking: false)
      flags = non_blocking ? Runtime::CUDA_STREAM_NON_BLOCKING : Runtime::CUDA_STREAM_DEFAULT
      LIVE.sweep
      @ptr = Runtime.cudaStreamCreateWithFlags(flags)
      @serial = Runtime.stream_serial(@ptr)
      LIVE.own(@ptr, self, self.class.destroyer(@ptr, @serial))
    end

    # Returns true for the null stream, the one Stream.null returns.
    def null?
      @ptr == 0
    end

    # Whether the stream is still there. It may have been destroyed through its
    # handle or through another object for the same stream.
    # @private
    def live?
      null? || (!@ptr.nil? && @serial.positive? && Runtime.stream_serial(@ptr) == @serial)
    end

    # The handle of a stream that has not been destroyed.
    def handle
      raise ArgumentError, "the stream is destroyed" unless live?
      @ptr
    end

    # Makes this the current stream of the thread until another is used.
    def use
      Runtime.bind_stream(handle, @serial)
      self
    end

    # Runs the block with this as the current stream, waits for everything
    # the block queued, and puts the previous stream back. The block's work
    # is ordered after what the previous stream had queued, and nothing the
    # block started is left running once it returns. The null stream is the
    # exception. The host does not wait for it, and the previous stream is
    # ordered after what the block queued on the null stream instead. A
    # previous stream that the block destroyed is put back as well, and what
    # is launched on it raises ArgumentError.
    def with
      before = Stream.current
      raise ArgumentError, "the current stream has been destroyed" unless before.live?
      ptr = before.ptr
      serial = before.serial
      if ptr != handle
        wait_event(before.record(Event.new(timing: false)))
      end
      use
      begin
        yield self
      ensure
        begin
          if !live?
            # There is no stream left to wait for, only the device.
            Runtime.cudaDeviceSynchronize
          elsif !null?
            synchronize
          elsif !before.null? && before.live?
            # A non-blocking stream is not ordered after the null stream by
            # itself, so it waits for the block's work there on the device.
            before.wait_event(record(Event.new(timing: false)))
          end
        ensure
          Runtime.bind_stream(ptr, serial)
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
    # current in a thread of this Ractor is refused, and stays usable. One that
    # is already destroyed is left as it is.
    def destroy
      return if null? || !live?
      unless Runtime.destroy_stream(@ptr, @serial)
        raise ArgumentError, "a stream that is current in a thread of this Ractor cannot be destroyed"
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
