# frozen_string_literal: true

module Cumo::CUDA
  # The object that owns each handle of the driver, held weakly. The keys of an
  # ObjectSpace::WeakMap are compared by identity, and on Windows an address is
  # another Integer object each time, so the first one is kept as the key.
  # @private
  class LiveHandles
    def initialize
      @keys = {}
      @owners = ObjectSpace::WeakMap.new
    end

    # The owner of the handle, or nil once it has been collected.
    def [](handle)
      key = @keys[handle]
      owner = @owners[key] if key
      @keys.delete(handle) unless owner
      owner
    end

    def []=(handle, owner)
      @owners[@keys[handle] ||= handle] = owner
    end

    def delete(handle)
      @keys.delete(handle)
    end
  end
  private_constant :LiveHandles
end
