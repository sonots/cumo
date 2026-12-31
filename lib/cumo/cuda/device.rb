# frozen_string_literal: true

module Cumo::CUDA
  # A CUDA device, by its id.
  #
  # An array can be used on another device than the one it was made on. Devices
  # work at the same time, and one waits for the other only when it reads what
  # the other writes, or writes what the other uses.
  class Device
    attr_reader :id

    # The id of the device the calling thread uses.
    def self.current_id
      Runtime.cudaGetDevice
    end

    # The device of that id, or the current one of the calling thread.
    def initialize(device_id = nil)
      if device_id
        @id = device_id
      else
        @id = Runtime.cudaGetDevice
      end
      @device_stacks = {}
    end

    # Makes this the current device of the calling thread.
    def use
      Runtime.cudaSetDevice(@id)
    end

    # Runs the block with this as the current device of the calling thread,
    # restores the previous one after, and returns the value of the block.
    # @raise [::RuntimeError] without a block.
    def with(&block)
      raise unless block
      return Device.new(@id).with(&block) if @device_stacks.frozen?

      prev_id = Runtime.cudaGetDevice
      # CUDA keeps the current device for each thread, and its Fibers share it.
      thread_id = Thread.current.object_id
      stack = (@device_stacks[thread_id] ||= [])
      stack << prev_id
      begin
        Runtime.cudaSetDevice(@id) if prev_id != @id
        yield
      ensure
        prev_id = stack.pop
        @device_stacks.delete(thread_id) if stack.empty?
        Runtime.cudaSetDevice(prev_id)
      end
    end

    # Waits for everything queued on this device. A context made with Driver
    # stays the current one only if this is the current device.
    def synchronize
      return Runtime.cudaDeviceSynchronize if Runtime.cudaGetDevice == @id

      # Not the with of a subclass, which may call this method.
      Device.new(@id).with { Runtime.cudaDeviceSynchronize }
    end

    # The compute capability as a String of the major and the minor numbers,
    # such as "86" for 8.6.
    def compute_capability
      major = Runtime.cudaDeviceGetAttributes(75, @id)
      minor = Runtime.cudaDeviceGetAttributes(76, @id)
      "#{major}#{minor}"
    end

    # Whether this device can directly access the memory of another.
    def can_access_peer?(peer)
      peer = peer.id if peer.is_a?(Device)
      raise TypeError, "a peer is a device id or a Device, not a #{peer.class}" unless peer.is_a?(Integer)
      Runtime.cudaDeviceCanAccessPeer(@id, peer) != 0
    end
  end
end
