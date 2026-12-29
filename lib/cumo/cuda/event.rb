# frozen_string_literal: true

module Cumo::CUDA
  # A CUDA event: a point in a stream that can be waited for, and timed.
  #
  #   start = Cumo::CUDA::Event.new.record
  #   c = a.gemm(b)
  #   stop = Cumo::CUDA::Event.new.record
  #   stop.synchronize
  #   Cumo::CUDA.get_elapsed_time(start, stop)   # => milliseconds
  class Event
    LIVE = LiveHandles.new
    private_constant :LIVE

    attr_reader :ptr

    # A handle may be given out again after a destroy, so an event that is
    # still owned by a live object is not the one this finalizer was for.
    # @private
    def self.finalizer(ptr)
      proc do
        unless LIVE[ptr]
          LIVE.delete(ptr)
          Runtime.cudaEventDestroy(ptr) rescue nil
        end
      end
    end

    # blocking: makes synchronize sleep rather than spin; timing: false
    # makes a lighter event that cannot be timed.
    def initialize(blocking: false, timing: true)
      flags = Runtime::CUDA_EVENT_DEFAULT
      flags |= Runtime::CUDA_EVENT_BLOCKING_SYNC if blocking
      flags |= Runtime::CUDA_EVENT_DISABLE_TIMING unless timing
      @ptr = Runtime.cudaEventCreateWithFlags(flags)
      LIVE[@ptr] = self
      ObjectSpace.define_finalizer(self, self.class.finalizer(@ptr))
    end

    # The handle of an event that has not been destroyed.
    def handle
      raise ArgumentError, "the event is destroyed" if @ptr.nil?
      @ptr
    end

    # Records the event on a stream, the current one by default, after
    # everything queued on it so far.
    def record(stream = Stream.current)
      raise TypeError, "record takes a Stream, got a #{stream.class}" unless stream.is_a?(Stream)
      Runtime.cudaEventRecord(handle, stream.handle)
      self
    end

    # Waits until the work that the last record captured is done. An event
    # that was never recorded returns at once.
    # @return [self]
    def synchronize
      Runtime.cudaEventSynchronize(handle)
      self
    end

    # Returns true if the work that the last record captured has finished, without waiting for it.
    # An event that was never recorded returns true.
    def done?
      Runtime.cudaEventQuery(handle)
    end

    # Destroys the event. Calling it again does nothing.
    def destroy
      return if @ptr.nil?
      LIVE.delete(@ptr)
      Runtime.cudaEventDestroy(@ptr)
      ObjectSpace.undefine_finalizer(self)
      @ptr = nil
    end
  end

  # The milliseconds between two recorded events.
  def self.get_elapsed_time(start, stop)
    Runtime.cudaEventElapsedTime(start.handle, stop.handle)
  end
end
