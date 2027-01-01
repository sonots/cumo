# frozen_string_literal: true

require_relative "../test_helper"
require "tmpdir"

module Cumo::CUDA
  class DriverTest < Test::Unit::TestCase
    include CumoChildProcess

    SOURCE = <<~CUDA
      extern "C" {
        __device__ int cumo_test_global[4] = {11, 22, 33, 44};
      }
      __global__ void cumo_test_kernel() {}
    CUDA

    # Resolving a handle is Ruby, since what arrives can answer to_int, and
    # the name's pointer had already been taken. Runs in a child process
    # because a regression here takes the process down.
    test "a handle whose to_int replaces the name leaves no pointer behind" do
      assert_child_raises("no error", <<~RUBY, prelude: "")
        ptx = Cumo::CUDA::Compiler.new.compile_using_nvrtc('extern "C" __global__ void k(){}')
        mod = Cumo::CUDA::Module.new
        mod.load(ptx)
        handle = mod.instance_variable_get(:@ptr)
        name = "k" + ("a" * (64 * 1024 * 1024))
        h = Object.new
        h.define_singleton_method(:to_int) { name.replace("k"); GC.start; handle }
        Cumo::CUDA::Driver.cuModuleGetFunction(h, name)
        Cumo::CUDA::Driver.cuModuleGetGlobal(h, name) rescue nil
        state = Cumo::CUDA::Driver.cuLinkCreate
        data = ptx + ("x" * (4 * 1024 * 1024))
        n2 = Object.new
        n2.define_singleton_method(:to_str) { data.replace("x"); GC.start; "k.ptx" }
        Cumo::CUDA::Driver.cuLinkAddData(state, 1, data, n2) rescue nil
      RUBY
    end

    # The strides and the range were read after allocate, which is Ruby and
    # can give the array another shape.
    test "a layout is read from the shape the allocate left behind" do
      a = Cumo::SFloat.new(2, 3)
      a.define_singleton_method(:allocate) do
        super().tap do
          unless @done
            @done = true
            reshape!(6)
          end
        end
      end
      ptr, strides, lo, hi = Driver.narray_view_layout(a)
      assert_equal([[1], 24], [strides, hi - lo])
      assert_equal(ptr, lo)
    end

    # A view whose base holds a lazily cast scalar reaches allocate where the
    # pointer is taken, which is after the strides used to be built: the
    # reshape! in there left the strides a dimension short of the shape.
    test "a layout of a view of a lazily cast scalar is read after allocate" do
      base = Cumo::SFloat.cast(1.0)
      view = base.expand_dims(0)
      base.define_singleton_method(:allocate) do
        super().tap do
          unless @done
            @done = true
            view.reshape!(1, 1)
          end
        end
      end
      ptr, strides, lo, hi = Driver.narray_view_layout(view)
      assert_equal([[0, 0], 4], [strides, hi - lo])
      assert_equal(ptr, lo)
    end

    def test_cuModuleGetGlobal
      ptx = Compiler.new.compile_using_nvrtc(SOURCE)
      Module.new do |mod|
        mod.load(ptx)
        # the global lives in device memory, so reading it needs a copy back
        var = mod.get_global_var("cumo_test_global")
        assert { var.bytesize == 16 }
        assert { var.unpack("l<4") == [11, 22, 33, 44] }
      end
    end

    # cuLinkAddData used to pass the PTX blob as the `name` argument and ignore
    # the one it was given, so this also covers that the name reaches the driver
    # without upsetting it.
    def test_link_state_round_trip
      ptx = Compiler.new.compile_using_nvrtc(SOURCE)
      cubin = nil
      LinkState.new do |link|
        link.add_ptr_data(ptx, "cumo_test.ptx")
        cubin = link.complete
      end
      Module.new do |mod|
        mod.load(cubin)
        assert { mod.get_global_var("cumo_test_global").unpack("l<4") == [11, 22, 33, 44] }
      end
    end

    # Every one of these read RSTRING_PTR off whatever it was handed, so a
    # non-String argument reached the driver as a garbage pointer and segfaulted.
    NON_STRINGS = [[1, 2, 3], 123456, nil, { a: 1 }].freeze

    def test_string_arguments_are_type_checked
      NON_STRINGS.each do |bad|
        assert_raise(TypeError) { Driver.cuModuleLoad(bad) }
        assert_raise(TypeError) { Driver.cuModuleLoadData(bad) }
        assert_raise(TypeError) { Driver.cuModuleGetFunction(0, bad) }
        assert_raise(TypeError) { Driver.cuModuleGetGlobal(0, bad) }
      end
    end

    # Handles cross into Ruby as plain Integers, so a made-up one used to reach
    # the driver as a pointer and segfault.
    def test_unknown_handles_are_rejected
      assert_raise(ArgumentError) { Driver.cuLinkDestroy(1) }
      assert_raise(ArgumentError) { Driver.cuLinkComplete(1) }
      assert_raise(ArgumentError) { Driver.cuLinkAddFile(1, Driver::CU_JIT_INPUT_PTX, "k.ptx") }
      assert_raise(ArgumentError) { Driver.cuLinkAddData(1, Driver::CU_JIT_INPUT_PTX, "", "k.ptx") }
      assert_raise(ArgumentError) { Driver.cuModuleUnload(1) }
      assert_raise(ArgumentError) { Driver.cuModuleGetFunction(1, "f") }
      assert_raise(ArgumentError) { Driver.cuModuleGetGlobal(1, "g") }
    end

    def test_link_state_is_not_destroyed_twice
      state = Driver.cuLinkCreate
      Driver.cuLinkDestroy(state)
      assert_raise(ArgumentError) { Driver.cuLinkDestroy(state) }
      assert_raise(ArgumentError) { Driver.cuLinkComplete(state) }
    end

    def test_module_is_not_unloaded_twice
      ptx = Compiler.new.compile_using_nvrtc(SOURCE)
      hmod = Driver.cuModuleLoadData(ptx)
      Driver.cuModuleUnload(hmod)
      assert_raise(ArgumentError) { Driver.cuModuleUnload(hmod) }
      assert_raise(ArgumentError) { Driver.cuModuleGetGlobal(hmod, "cumo_test_global") }
    end

    # The context cumo binds on its own is what lets this work: the runtime API
    # only makes its primary context once an array operation happens. In-process
    # the suite has always run one by now, so this needs a fresh interpreter to
    # mean anything.
    def test_driver_call_works_before_any_array_operation
      lib = File.expand_path("../../../lib", __FILE__)
      script = <<~RUBY
        require "cumo"
        state = Cumo::CUDA::Driver.cuLinkCreate
        Cumo::CUDA::Driver.cuLinkDestroy(state)
        print "ok"
      RUBY
      out = IO.popen([RbConfig.ruby, "-I#{lib}", "-e", script], err: %i[child out], &:read)
      assert_equal("ok", out)
    end

    # A thread the process made already may have a context, so this takes a
    # fresh interpreter, and threads that stay until it ends.
    test "the first CUDA call of a new thread can load, link and launch a kernel" do
      out = run_child(<<~RUBY)
        require "cumo"
        require "tmpdir"
        include Cumo::CUDA
        Thread.abort_on_exception = true
        def in_new_thread
          answer = Queue.new
          Thread.new do
            raise "the thread has a context" unless Driver.cuCtxGetCurrent == 0
            answer << yield
            sleep
          end
          answer.pop
        end

        ptx = Compiler.new.compile_using_nvrtc('extern "C" __global__ void k(int *p) { *p += 3; }')
        x = Cumo::Int32[1]
        mod = in_new_thread { Cumo::CUDA::Module.new.tap { |m| m.load(ptx) } }
        in_new_thread { mod.get_function("k").launch([x], grid: 1, block: 1) }
        in_new_thread do
          Dir.mktmpdir do |dir|
            path = File.join(dir, "k.ptx")
            File.binwrite(path, ptx)
            Cumo::CUDA::Module.new.load_file(path)
          end
        end
        in_new_thread { LinkState.new(&:complete) }
        kernel = ElementwiseKernel.new("T x", "T y", "y = x * 2", "twice")
        in_new_thread { kernel.call(x, x) }
        in_new_thread do
          context = Driver.cuCtxCreate(0, Driver.cuDeviceGet(0))
          Cumo::CUDA::Module.new.load(ptx)
          raise "another context took the place of this one" unless Driver.cuCtxGetCurrent == context
        end
        print x.to_a
      RUBY
      assert_equal("[8]", out)
    end

    def error_of_loading(**env)
      lib = File.expand_path("../../lib", __dir__)
      script = <<~RUBY
        begin
          require "cumo"
        rescue => e
          print e.class, ": ", e.message
        end
      RUBY
      IO.popen(env.transform_keys(&:to_s), [RbConfig.ruby, "-I#{lib}", "-e", script], err: %i[child out], &:read)
    end

    test "loading without a driver says that the driver is missing" do
      maps = "/proc/self/maps"
      cudart = File.read(maps)[%r{/\S+/libcudart\.so\S*}] if File.readable?(maps)
      stub = File.expand_path("../stubs/libcuda.so", cudart) if cudart
      omit "needs the stub of libcuda in the CUDA Toolkit" unless stub && File.exist?(stub)

      Dir.mktmpdir do |dir|
        File.symlink(stub, File.join(dir, "libcuda.so.1"))
        path = [dir, ENV.fetch("LD_LIBRARY_PATH", nil)].compact.join(":")
        assert_equal("Cumo::CUDA::DriverError: the NVIDIA driver was not loaded. Install it if it is missing. " \
                     "The CUDA Toolkit may not include it (error=34)", error_of_loading(LD_LIBRARY_PATH: path))
      end
    end

    test "loading without a visible GPU gives the error of the driver" do
      assert_match(/\ACumo::CUDA::DriverError: CUDA_ERROR_NO_DEVICE .+ \(error=100\)\z/,
                   error_of_loading(CUDA_VISIBLE_DEVICES: "-1"))
    end

    def test_link_state_arguments_are_type_checked
      NON_STRINGS.each do |bad|
        LinkState.new do |link|
          state = link.instance_variable_get(:@ptr)
          assert_raise(TypeError) { Driver.cuLinkAddFile(state, Driver::CU_JIT_INPUT_PTX, bad) }
          assert_raise(TypeError) { Driver.cuLinkAddData(state, Driver::CU_JIT_INPUT_PTX, bad, "n.ptx") }
          assert_raise(TypeError) { Driver.cuLinkAddData(state, Driver::CU_JIT_INPUT_PTX, "", bad) }
        end
      end
    end
  end
end
