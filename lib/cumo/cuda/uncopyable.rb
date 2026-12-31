# frozen_string_literal: true

module Cumo::CUDA
  # Refuses dup and clone for an object that destroys a handle of the driver.
  # A copy would destroy the same handle, and the driver may have given it to
  # another object by then.
  # @private
  module Uncopyable
    # Not in initialize_copy: the copy has the finalizer of the original by
    # then, and passing the object to a Ractor calls it as well.
    def dup
      raise TypeError, "can't dup #{self.class}"
    end

    def clone(**)
      raise TypeError, "can't clone #{self.class}"
    end
  end
  private_constant :Uncopyable
end
