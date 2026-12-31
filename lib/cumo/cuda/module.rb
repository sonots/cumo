# frozen_string_literal: true

module Cumo::CUDA
  # CUDA kernel module. It cannot be copied: dup and clone raise TypeError.
  class Module
    include Uncopyable

    # Creates a module with nothing loaded yet. With a block, yields it and
    # unloads it when the block ends.
    # @yieldparam mod [Cumo::CUDA::Module]
    def initialize
      @ptr = nil
      if block_given?
        begin
          yield(self)
        ensure
          unload
        end
      end
    end

    # Unloads the module. Calling it again does nothing.
    def unload
      return unless @ptr
      ObjectSpace.undefine_finalizer(self)
      Compiler.remove_module(self)
      Driver.cuModuleUnload(@ptr)
      @ptr = nil
    end

    # Loads a module from a file, such as a cubin or a PTX file, in place of
    # the one loaded before.
    def load_file(fname)
      loaded(Driver.cuModuleLoad(fname))
    end

    # Loads a module from a cubin, fatbin or PTX image held in a String, in
    # place of the one loaded before.
    def load(cubin)
      loaded(Driver.cuModuleLoadData(cubin))
    end

    # A module nobody holds any more goes back to the driver. At exit the
    # context may be gone already, so a failure there is dropped.
    # @private
    def self.unloader(ptr)
      proc do
        Driver.cuModuleUnload(ptr)
      rescue StandardError
        nil
      end
    end

    def loaded(ptr)
      unload
      @ptr = ptr
      ObjectSpace.define_finalizer(self, self.class.unloader(ptr))
      ptr
    end
    private :loaded

    # The bytes of the global variable of that name, read from the device.
    # @return [String]
    def get_global_var(name)
      Driver.cuModuleGetGlobal(@ptr, name)
    end

    attr_accessor :lowered_names

    # Returns the kernel of that name as a Function: the name in the source
    # of a kernel inside extern "C", a name expression given at compile
    # time such as "kernel<float>", or a mangled name.
    def get_function(name)
      raise ArgumentError, "no module is loaded" unless @ptr
      lowered = (@lowered_names || {}).fetch(name, name)
      Function.new(self, Driver.cuModuleGetFunction(@ptr, lowered), name)
    end
  end
end
