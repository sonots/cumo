# frozen_string_literal: true

module Cumo::CUDA
  # A CUDA event: a point in a stream that can be waited for, and timed.
  #
  #   start = Cumo::CUDA::Event.new.record
  #   c = a.gemm(b)
  #   stop = Cumo::CUDA::Event.new.record
  #   stop.synchronize
  #   Cumo::CUDA.get_elapsed_time(start, stop)   # => milliseconds
  #
  # An event cannot be copied: dup and clone raise TypeError.
  class Event
    include Uncopyable

    LIVE = LiveHandles.new
    private_constant :LIVE

    attr_reader :ptr

    # @private
    def self.destroyer(ptr, serial)
      proc { Runtime.destroy_event(ptr, serial) rescue nil }
    end

    # blocking: makes synchronize sleep rather than spin; timing: false
    # makes a lighter event that cannot be timed.
    def initialize(blocking: false, timing: true)
      flags = Runtime::CUDA_EVENT_DEFAULT
      flags |= Runtime::CUDA_EVENT_BLOCKING_SYNC if blocking
      flags |= Runtime::CUDA_EVENT_DISABLE_TIMING unless timing
      LIVE.sweep
      @ptr = Runtime.cudaEventCreateWithFlags(flags)
      @serial = Runtime.event_serial(@ptr)
      LIVE.own(@ptr, self, self.class.destroyer(@ptr, @serial))
    end

    # The handle of an event that has not been destroyed.
    def handle
      raise ArgumentError, "the event is destroyed" unless live?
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
      return unless live?
      Runtime.destroy_event(@ptr, @serial)
      LIVE.delete(@ptr) if LIVE[@ptr].equal?(self)
      ObjectSpace.undefine_finalizer(self)
      @ptr = nil
    end

    private

    # Whether the event is still there. It may have been destroyed through its
    # handle, and the driver gives the same handle again.
    def live?
      !@ptr.nil? && @serial.positive? && Runtime.event_serial(@ptr) == @serial
    end
  end

  # The milliseconds between two recorded events.
  def self.get_elapsed_time(start, stop)
    Runtime.cudaEventElapsedTime(start.handle, stop.handle)
  end
end
