# frozen_string_literal: true

require_relative "test_helper"

class CUDNNTest < Test::Unit::TestCase
  include CumoChildProcess

  CONCURRENT_CONV_SCRIPT = <<~RUBY
    require "cumo"
    ractors = 2.times.map do |k|
      Ractor.new(k) do |kk|
        2.times.map do
          8.times.map do |j|
            x = Cumo::SFloat.new(1 + kk, 3, 8 + j, 9 + kk + j).fill(1.0)
            w = Cumo::SFloat.new(2 + kk, 3, 3, 3).fill(0.5)
            x.conv(w).to_a.flatten.all? { |v| (v - 13.5).abs < 1e-4 }
          end
        end
      end
    end
    print ractors.map { |r| r.respond_to?(:take) ? r.take : r.value }.flatten.all?
  RUBY

  # The shapes are ones cuDNN has picked an algorithm with a workspace for.
  CONV_WORKSPACE_PRELUDE = <<~RUBY
    require "cumo/narray"
    include Cumo::CUDA
    x = Cumo::HFloat.cast(Cumo::Int32.new(16, 64, 64, 64).seq % 7)
    w = Cumo::HFloat.cast(Cumo::Int32.new(64, 64, 5, 5).seq % 5) / 64
    calls = [-> { x.conv(w, pad: 2) }, -> { x.conv_transpose(w, pad: 2) }]
    calls.each { |call| 2.times { call.call.free } }
    wants = calls.map(&:call)
    Runtime.cudaDeviceSynchronize
    dirty = -> { (18..24).flat_map { |bits| Array.new(2) { Cumo::Int8.new(1 << bits).allocate } } }
  RUBY

  float_types = [
    Cumo::HFloat,
    Cumo::BFloat,
    Cumo::SFloat,
    Cumo::DFloat,
  ]

  if ENV['DTYPE']
    float_types.select! { |type| type.to_s.downcase.include?(ENV['DTYPE'].downcase) }
  end

  float_types.each do |dtype|
    # cuDNN derives the batch norm parameter descriptor from x and widens it to
    # float for a sixteen-bit x, so those arrays take this class rather than
    # x's own
    param_type = dtype::ELEMENT_BYTE_SIZE < 4 ? Cumo::SFloat : dtype

    sub_test_case "conv_2d" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @out_channels = 2
        @in_dims = [10, 7]
        @kernel_size = [2, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @w_shape = [@out_channels, @in_channels].concat(@kernel_size)
        @b_shape = [@out_channels]
        @x = dtype.ones(*@x_shape)
        @w = dtype.ones(*@w_shape)
        @b = dtype.ones(*@b_shape) * 2
      end

      test "x.conv(w) #{dtype}" do
        y = @x.conv(@w)
        assert { y.shape == [@batch_size, @out_channels, 9, 5] }
        assert y.to_a.flatten.all? { |e| e.to_i == 18 }
      end

      test "x.conv(w, b) #{dtype}" do
        y = @x.conv(@w, b: @b)
        assert { y.shape == [@batch_size, @out_channels, 9, 5] }
        assert y.to_a.flatten.all? { |e| e.to_i == 20 }
        assert { @b.shape == @b_shape }
      end

      test "x.conv(w, b, stride=int, pad=int) #{dtype}" do
        y = @x.conv(@w, b: @b, stride: 2, pad: 2)
        assert { y.shape == [@batch_size, @out_channels, 7, 5] }
        assert y.to_a.flatten.all? { |e| [20, 2, 8].include?(e.to_i) }
        assert { @b.shape == @b_shape }
      end

      test "x.conv(w, stride=int) of 2**30 or more #{dtype}" do
        x = dtype.new(1, 1, 3, 3).seq(1)
        w = dtype.ones(1, 1, 1, 1)
        assert_equal(dtype[1].reshape(1, 1, 1, 1), x.conv(w, stride: 2**30))
        assert_raise(RangeError) { x.conv(w, stride: 2**70) }
      end

      test "x.conv(w, b, stride=array, pad=array) #{dtype}" do
        y = @x.conv(@w, b: @b, stride: [3, 2], pad: [2, 0])
        assert { y.shape == [@batch_size, @out_channels, 5, 3] }
        assert y.to_a.flatten.all? { |e| e.to_i == 20 || e.to_i == 2 }
        assert { @b.shape == @b_shape }
      end
    end

    sub_test_case "conv_nd" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @out_channels = 2
        @in_dims = [4, 3, 2]
        @kernel_size = [2, 3, 1]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @w_shape = [@out_channels, @in_channels].concat(@kernel_size)
        @b_shape = [@out_channels]
        @x = dtype.ones(*@x_shape)
        @w = dtype.ones(*@w_shape)
        @b = dtype.ones(*@b_shape) * 2
      end

      test "x.conv(w) #{dtype}" do
        y = @x.conv(@w)
        assert { y.shape == [@batch_size, @out_channels, 3, 1, 2] }
        assert y.to_a.flatten.all? { |e| e.to_i == 18 }
        assert { @b.shape == @b_shape }
      end

      test "x.conv(w, b) #{dtype}" do
        y = @x.conv(@w, b: @b)
        assert { y.shape == [@batch_size, @out_channels, 3, 1, 2] }
        assert y.to_a.flatten.all? { |e| e.to_i == 20 }
        assert { @b.shape == @b_shape }
      end

      test "x.conv(w, b, stride, pad) #{dtype}" do
        y = @x.conv(@w, b: @b, stride: [3, 2, 1], pad: [2, 1, 0])
        assert { y.shape == [@batch_size, @out_channels, 3, 2, 2] }
        assert y.to_a.flatten.all? { |e| e.to_i == 14 || e.to_i == 2 }
        assert { @b.shape == @b_shape }
      end
    end

    sub_test_case "conv_transpose_2d" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @out_channels = 2
        @in_dims = [5, 3]
        @kernel_size = [2, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @w_shape = [@in_channels, @out_channels].concat(@kernel_size)
        @b_shape = [@out_channels]
        @x = dtype.ones(*@x_shape)
        @w = dtype.ones(*@w_shape)
        @b = dtype.ones(*@b_shape) * 2
      end

      test "x.conv_transpose(w) #{dtype}" do
        y = @x.conv_transpose(@w)
        assert { y.shape == [@batch_size, @out_channels, 6, 5] }
      end

      test "x.conv_transpose(w, b) #{dtype}" do
        y = @x.conv_transpose(@w, b: @b)
        assert { y.shape == [@batch_size, @out_channels, 6, 5] }
        y_no_bias = @x.conv_transpose(@w)
        assert { y == y_no_bias + 2 }
        assert { @b.shape == @b_shape }
      end

      test "x.conv_transpose(w, b, stride=int, pad=int) #{dtype}" do
        y = @x.conv_transpose(@w, b: @b, stride: 2, pad: 2)
        assert { y.shape == [@batch_size, @out_channels, 6, 3] }
        assert y.to_a.flatten.all? { |e| e.to_i == 8 || e.to_i == 5 }
        assert { @b.shape == @b_shape }
      end

      test "x.conv_transpose(w, b, stride=array, pad=array) #{dtype}" do
        y = @x.conv_transpose(@w, b: @b, stride: [3, 2], pad: [2, 0])
        assert { y.shape == [@batch_size, @out_channels, 10, 7] }
        assert y.to_a.flatten.all? { |e| [8, 5, 2].include?(e.to_i) }
        assert { @b.shape == @b_shape }
      end
    end

    sub_test_case "conv_transpose_nd" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @out_channels = 2
        @in_dims = [4, 3, 2]
        @kernel_size = [2, 3, 1]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @w_shape = [@in_channels, @out_channels].concat(@kernel_size)
        @b_shape = [@out_channels]
        @x = dtype.ones(*@x_shape)
        @w = dtype.ones(*@w_shape)
        @b = dtype.ones(*@b_shape) * 2
      end

      test "x.conv_transpose(w) #{dtype}" do
        y = @x.conv_transpose(@w)
        assert { y.shape == [@batch_size, @out_channels, 5, 5, 2] }
        assert y.to_a.flatten.all? { |e| [3, 6, 9, 12, 18].include?(e.to_i) }
        assert { @b.shape == @b_shape }
      end

      test "x.conv_transpose(w, b) #{dtype}" do
        y = @x.conv_transpose(@w, b: @b)
        assert { y.shape == [@batch_size, @out_channels, 5, 5, 2] }
        y_no_bias = @x.conv_transpose(@w)
        assert { y == y_no_bias + 2 }
        assert { @b.shape == @b_shape }
      end

      test "x.conv_transpose(w, b, stride, pad) #{dtype}" do
        y = @x.conv_transpose(@w, b: @b, stride: [3, 2, 1], pad: [2, 1, 0])
        assert { y.shape == [@batch_size, @out_channels, 7, 5, 2] }
        assert y.to_a.flatten.all? { |e| [2, 5, 8].include?(e.to_i) }
        assert { @b.shape == @b_shape }
      end
    end

    sub_test_case "conv_grad_w_2d" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @out_channels = 2
        @in_dims = [10, 7]
        @kernel_size = [2, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @w_shape = [@out_channels, @in_channels].concat(@kernel_size)
        @y_shape = [@batch_size, @out_channels, 9, 5]
        @x = dtype.ones(*@x_shape)
        @w = dtype.ones(*@w_shape)
        @dy = dtype.ones(*@y_shape)
      end

      test "x.conv_grad_w(w) #{dtype}" do
        dw = @x.conv_grad_w(@dy, @w_shape)
        assert { dw.shape == @w_shape }
        # TODO: assert values
      end
    end

    sub_test_case "conv_grad_w_nd" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @out_channels = 2
        @in_dims = [4, 3, 2]
        @kernel_size = [2, 3, 1]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @w_shape = [@out_channels, @in_channels].concat(@kernel_size)
        @y_shape = [@batch_size, @out_channels, 3, 1, 2]
        @x = dtype.ones(*@x_shape)
        @w = dtype.ones(*@w_shape)
        @dy = dtype.ones(*@y_shape)
      end

      test "x.conv_grad_w(w) #{dtype}" do
        dw = @x.conv_grad_w(@dy, @w_shape)
        assert { dw.shape == @w_shape }
        # TODO: assert values
      end
    end

    sub_test_case "conv_grad_w_2d" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @out_channels = 2
        @in_dims = [10, 7]
        @kernel_size = [2, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @w_shape = [@out_channels, @in_channels].concat(@kernel_size)
        @y_shape = [@batch_size, @out_channels, 9, 5]
        @x = dtype.ones(*@x_shape)
        @w = dtype.ones(*@w_shape)
        @dy = dtype.ones(*@y_shape)
      end

      test "x.conv_grad_w(w) #{dtype}" do
        dw = @x.conv_grad_w(@dy, @w_shape)
        assert { dw.shape == @w_shape }
        # TODO: assert values
      end
    end

    sub_test_case "the names cuDNN gives the convolution gradients" do
      setup do
        @x = dtype.ones(2, 3, 5, 3)
        @w = dtype.ones(3, 2, 2, 3)
        @conv_x = dtype.ones(2, 3, 10, 7)
        @gy = dtype.ones(2, 2, 9, 5)
        @w_shape = [2, 3, 2, 3]
      end

      test "x.conv_backward_data(w) is x.conv_transpose(w) #{dtype}" do
        assert { @x.conv_backward_data(@w) == @x.conv_transpose(@w) }
      end

      test "x.conv_backward_data(w, stride:, pad:) is x.conv_transpose(w, stride:, pad:) #{dtype}" do
        assert { @x.conv_backward_data(@w, stride: 2, pad: 1) == @x.conv_transpose(@w, stride: 2, pad: 1) }
      end

      test "x.conv_backward_filter(gy, w_shape) is x.conv_grad_w(gy, w_shape) #{dtype}" do
        assert { @conv_x.conv_backward_filter(@gy, @w_shape) == @conv_x.conv_grad_w(@gy, @w_shape) }
      end
    end

    sub_test_case "batch_norm" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @in_dims = [5, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @reduced_shape = [1].concat(@x_shape[1..-1])
        @x = dtype.ones(*@x_shape) * 3
        @gamma = param_type.ones(*@reduced_shape) * 2
        @beta = param_type.ones(*@reduced_shape)
      end

      test "x.batch_norm(gamma, beta) #{dtype}" do
        y = @x.batch_norm(@gamma, @beta)
        assert { y.shape == @x_shape }
        assert_in_delta(y, dtype.ones(*@x_shape), 1e-3)
      end

      test "x.batch_norm(gamma, beta, axis: [0]) #{dtype}" do
        assert { @x.batch_norm(@gamma, @beta) == @x.batch_norm(@gamma, @beta, axis: [0]) }
      end

      test "x.batch_norm(gamma, beta, axis: [0, 2, 3]) #{dtype}" do
        reduced_shape = [1, @x_shape[1], 1, 1]
        gamma = param_type.ones(reduced_shape) * 2
        beta = param_type.ones(reduced_shape)
        y = @x.batch_norm(gamma, beta, axis: [0, 2, 3])
        assert { y.shape == @x_shape }
      end

      test "x.batch_norm(gamma, beta, running_mean, running_var) #{dtype}" do
        running_mean = param_type.ones(*@reduced_shape)
        running_var = param_type.ones(*@reduced_shape)
        y = @x.batch_norm(@gamma, @beta, running_mean: running_mean, running_var: running_var)
        assert { y.shape == @x_shape }
        assert_in_delta(y, dtype.ones(*@x_shape), 1e-3)
      end

      test "x.batch_norm(gamma, beta, mean, inv_std) #{dtype}" do
        mean = param_type.new(*@reduced_shape)
        inv_std = param_type.new(*@reduced_shape)
        y = @x.batch_norm(@gamma, @beta, mean: mean, inv_std: inv_std)
        assert { y.shape == @x_shape }
        assert { mean.shape == @reduced_shape }
        assert { inv_std.shape == @reduced_shape }
      end
    end

    # cuDNN normalizes over the batch alone or over every axis but the channel,
    # and handed the other mode it answers for the wrong groups without a word.
    sub_test_case "batch_norm against the axes it normalizes over" do
      setup do
        @tol = { Cumo::HFloat => 2e-2, Cumo::BFloat => 1e-1, Cumo::SFloat => 1e-4, Cumo::DFloat => 1e-10 }[dtype]
        @dtype = dtype
        @param_type = param_type
      end

      # max skips NaN unless asked not to, and a NaN in the result is a failure
      def assert_close(expected, actual, tol, message)
        assert_equal(expected.size, actual.size, message)
        diff = (expected - Cumo::DFloat.cast(actual).reshape(*expected.shape)).abs
        assert_operator(Float(diff.max(nan: true)), :<=, tol, message)
      end

      def check(shape, axis)
        Cumo::NArray.srand(shape.sum + axis.sum)
        x = @dtype.cast(Cumo::DFloat.new(*shape).rand_norm)
        gy = @dtype.cast(Cumo::DFloat.new(*shape).rand_norm)
        pshape = shape.each_with_index.map { |d, i| axis.include?(i) ? 1 : d }
        gamma = @param_type.cast(Cumo::DFloat.new(*pshape).rand + 0.5)
        beta = @param_type.cast(Cumo::DFloat.new(*pshape).rand)

        eps = 2e-5
        xd = Cumo::DFloat.cast(x)
        gd = Cumo::DFloat.cast(gamma)
        bd = Cumo::DFloat.cast(beta)
        count = xd.size / gd.size
        mean = xd.mean(axis: axis, keepdims: true)
        var = ((xd - mean)**2).mean(axis: axis, keepdims: true)
        inv_std = 1 / Cumo::NMath.sqrt(var + eps)
        xhat = (xd - mean) * inv_std
        expected = (gd * xhat) + bd

        saved_mean = @param_type.zeros(*pshape)
        saved_inv_std = @param_type.zeros(*pshape)
        running_mean = @param_type.zeros(*pshape)
        running_var = @param_type.ones(*pshape)
        y = x.batch_norm(gamma, beta, axis: axis, mean: saved_mean, inv_std: saved_inv_std,
                                      running_mean: running_mean, running_var: running_var)
        assert_equal(shape, y.shape)
        assert_close(expected, y, @tol, "batch_norm #{shape} #{axis}")
        assert_close(expected, x.batch_norm(gamma, beta), @tol, "batch_norm #{shape} default axis") if axis == [0]
        assert_close(mean, saved_mean, @tol, "saved mean #{shape} #{axis}")
        assert_close(inv_std, saved_inv_std, @tol * inv_std.max(nan: true).to_f, "saved inv_std #{shape} #{axis}")
        assert_close(mean * 0.1, running_mean, @tol, "running_mean #{shape} #{axis}")
        unbiased = var * count / (count - 1)
        assert_close((unbiased * 0.1) + 0.9, running_var, @tol * 4, "running_var #{shape} #{axis}")

        # statistics other than this batch's, so that fixed_batch_norm is seen to use them
        other_mean = mean + 0.5
        other_var = (var * 2) + 0.25
        fixed = x.fixed_batch_norm(gamma, beta, @param_type.cast(other_mean), @param_type.cast(other_var), axis: axis)
        assert_close((gd * (xd - other_mean) / Cumo::NMath.sqrt(other_var + eps)) + bd, fixed, @tol,
                     "fixed_batch_norm #{shape} #{axis}")

        gyd = Cumo::DFloat.cast(gy)
        gbeta = gyd.sum(axis: axis, keepdims: true)
        ggamma = (gyd * xhat).sum(axis: axis, keepdims: true)
        gx = gd * inv_std * (gyd - ((gbeta + (xhat * ggamma)) / count))
        recomputed = x.batch_norm_backward(gamma, gy, axis: axis)
        from_saved = x.batch_norm_backward(gamma, gy, axis: axis, mean: saved_mean, inv_std: saved_inv_std)
        [recomputed, from_saved].each do |got|
          assert_equal(shape, got[0].shape)
          assert_close(gx, got[0], @tol * 10, "gx #{shape} #{axis}")
          assert_close(ggamma, got[1], @tol * 10, "ggamma #{shape} #{axis}")
          assert_close(gbeta, got[2], @tol * 10, "gbeta #{shape} #{axis}")
        end
      end

      test "over the batch alone #{dtype}" do
        check([5, 3], [0])
        check([4, 3, 6], [0])
        check([3, 3, 4, 5], [0])
        check([3, 3, 2, 3, 2], [0])
      end

      test "over every axis but the channel #{dtype}" do
        check([4, 3, 6], [0, 2])
        check([3, 3, 4, 5], [0, 2, 3])
        check([3, 3, 2, 3, 2], [0, 2, 3, 4])
      end

      test "any other axis is refused #{dtype}" do
        x = dtype.new(2, 3, 4, 5).seq
        { [1] => 40, [0, 1] => 20, [0, 2] => 15, [0, 3] => 12 }.each do |axis, size|
          assert_raise(ArgumentError, axis.inspect) { x.batch_norm(param_type.ones(size), param_type.zeros(size), axis: axis) }
        end
        assert_raise(ArgumentError) { x.batch_norm(param_type.ones(3), param_type.zeros(3), axis: [1]) }
        assert_raise(ArgumentError) { x.batch_norm(param_type.ones(120), param_type.zeros(120), axis: []) }
        assert_raise(ArgumentError) { dtype.new(5, 3).seq.batch_norm(param_type.ones(5), param_type.zeros(5), axis: [1]) }
        assert_raise(ArgumentError) do
          x.fixed_batch_norm(param_type.ones(40), param_type.zeros(40), param_type.zeros(40), param_type.ones(40), axis: [1])
        end
        assert_raise(ArgumentError) { x.batch_norm_backward(param_type.ones(40), dtype.ones(2, 3, 4, 5), axis: [1]) }
        six = dtype.new(2, 2, 1, 1, 1, 1).seq
        one = param_type.ones(2)
        zero = param_type.zeros(2)
        assert_raise(ArgumentError) { six.batch_norm(one, zero, axis: [0, 2, 3, 4, 5]) }
        assert_raise(ArgumentError) { six.fixed_batch_norm(one, zero, zero, one, axis: [0, 2, 3, 4, 5]) }
        assert_raise(ArgumentError) { six.batch_norm_backward(one, dtype.ones(2, 2, 1, 1, 1, 1), axis: [0, 2, 3, 4, 5]) }
      end
    end

    sub_test_case "batch_norm with an axis that folds the channel away" do
      setup do
        @x = dtype.new(8, 256).seq
        @one = param_type.ones(1)
        @zero = param_type.zeros(1)
      end

      # cuDNN derives its parameter descriptor from x with a SPATIAL mode and
      # reaches 256 channels in each buffer, whatever the axis reduced them to
      test "batch_norm rejects it #{dtype}" do
        assert_raise(Cumo::NArray::ShapeError) { @x.batch_norm(@one, @zero, axis: [0, 1]) }
        assert_raise(Cumo::NArray::ShapeError) do
          @x.batch_norm(@one, @zero, axis: [0, 1], running_mean: @zero, running_var: @one)
        end
        assert_raise(Cumo::NArray::ShapeError) do
          @x.batch_norm(@one, @zero, axis: [0, 1], mean: @zero, inv_std: @zero)
        end
      end

      test "fixed_batch_norm and batch_norm_backward reject it #{dtype}" do
        assert_raise(Cumo::NArray::ShapeError) do
          @x.fixed_batch_norm(@one, @zero, @zero, @one, axis: [0, 1])
        end
        assert_raise(Cumo::NArray::ShapeError) do
          @x.batch_norm_backward(@one, dtype.ones(8, 256), axis: [0, 1])
        end
      end

      test "the same shapes with the default axis still go through #{dtype}" do
        gamma = param_type.ones(1, 256)
        beta = param_type.zeros(1, 256)
        assert { @x.batch_norm(gamma, beta).shape == [8, 256] }
        assert { @x.fixed_batch_norm(gamma, beta, beta, gamma).shape == [8, 256] }
        assert { @x.batch_norm_backward(gamma, dtype.ones(8, 256)).first.shape == [8, 256] }
      end
    end

    # cuDNN derives the parameter descriptor from x, giving it x's own type
    # except for a sixteen-bit x, where it widens to float. What keeps the
    # descriptor and the buffer behind it in step is that every parameter is
    # held to exactly the class that descriptor carries.
    sub_test_case "a parameter of another dtype" do
      setup do
        @other = (param_type == Cumo::DFloat) ? Cumo::SFloat : Cumo::DFloat
        @x = dtype.new(2, 4, 3, 3).seq(1)
        @gamma = param_type.ones(4)
        @beta = param_type.zeros(4)
        @gy = dtype.ones(2, 4, 3, 3)
        @axis = [0, 2, 3]
      end

      test "batch_norm rejects it #{dtype}" do
        assert_raise(TypeError) { @x.batch_norm(@other.ones(4), @beta, axis: @axis) }
        assert_raise(TypeError) { @x.batch_norm(@gamma, @other.zeros(4), axis: @axis) }
        assert_raise(TypeError) do
          @x.batch_norm(@gamma, @beta, axis: @axis, running_mean: @other.zeros(4), running_var: @other.ones(4))
        end
        assert_raise(TypeError) do
          @x.batch_norm(@gamma, @beta, axis: @axis, mean: @other.zeros(4), inv_std: @other.zeros(4))
        end
      end

      test "fixed_batch_norm and batch_norm_backward reject it #{dtype}" do
        assert_raise(TypeError) do
          @x.fixed_batch_norm(@other.ones(4), @beta, @beta, @gamma, axis: @axis)
        end
        assert_raise(TypeError) do
          @x.fixed_batch_norm(@gamma, @beta, @other.zeros(4), @gamma, axis: @axis)
        end
        assert_raise(TypeError) { @x.batch_norm_backward(@other.ones(4), @gy, axis: @axis) }
        assert_raise(TypeError) { @x.batch_norm_backward(@gamma, @other.ones(2, 4, 3, 3), axis: @axis) }
      end

      test "the same call with x's own dtype goes through #{dtype}" do
        assert { @x.batch_norm(@gamma, @beta, axis: @axis).class == dtype }
        assert { @x.fixed_batch_norm(@gamma, @beta, @beta, @gamma, axis: @axis).class == dtype }
        assert { @x.batch_norm_backward(@gamma, @gy, axis: @axis).first.class == dtype }
      end
    end

    # An axis that names nothing in x is refused before anything is taken from
    # it. The sizes below are the ones that reach the kernel, so nothing else
    # can raise first.
    sub_test_case "an axis that does not name x's dimensions" do
      setup do
        @x = dtype.new(2, 4, 3, 3).seq(1)
        @gamma = param_type.ones(4)
        @beta = param_type.zeros(4)
        @gy = dtype.ones(2, 4, 3, 3)
      end

      test "batch_norm rejects an axis outside x #{dtype}" do
        assert_raise(ArgumentError) { @x.batch_norm(param_type.ones(72), param_type.zeros(72), axis: [5]) }
        assert_raise(ArgumentError) { @x.batch_norm(param_type.ones(72), param_type.zeros(72), axis: [-1]) }
      end

      test "batch_norm rejects a repeated or unordered axis #{dtype}" do
        assert_raise(ArgumentError) { @x.batch_norm(param_type.ones(36), param_type.zeros(36), axis: [0, 0]) }
        assert_raise(ArgumentError) { @x.batch_norm(@gamma, @beta, axis: [3, 0, 2]) }
        assert_raise(ArgumentError) { @x.batch_norm(@gamma, @beta, axis: [0, 3, 2]) }
      end

      test "fixed_batch_norm and batch_norm_backward reject it too #{dtype}" do
        assert_raise(ArgumentError) do
          @x.fixed_batch_norm(@gamma, @beta, @beta, @gamma, axis: [5])
        end
        assert_raise(ArgumentError) do
          @x.fixed_batch_norm(@gamma, @beta, @beta, @gamma, axis: [0, 0])
        end
        assert_raise(ArgumentError) { @x.batch_norm_backward(@gamma, @gy, axis: [-1]) }
        assert_raise(ArgumentError) { @x.batch_norm_backward(@gamma, @gy, axis: [3, 0, 2]) }
      end

      test "the spatial axis and the default still go through #{dtype}" do
        assert { @x.batch_norm(@gamma, @beta, axis: [0, 2, 3]).shape == [2, 4, 3, 3] }
        assert { @x.fixed_batch_norm(@gamma, @beta, @beta, @gamma, axis: [0, 2, 3]).shape == [2, 4, 3, 3] }
        assert { @x.batch_norm_backward(@gamma, @gy, axis: [0, 2, 3]).first.shape == [2, 4, 3, 3] }

        flat = dtype.new(8, 4).seq(1)
        assert { flat.batch_norm(@gamma, @beta).shape == [8, 4] }
        assert { flat.batch_norm(@gamma, @beta, axis: [0]).shape == [8, 4] }
      end
    end

    sub_test_case "batch_norm_backward" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @in_dims = [5, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @reduced_shape = [1].concat(@x_shape[1..-1])
        @x = dtype.ones(*@x_shape) * 3
        @gamma = param_type.ones(*@reduced_shape) * 2
        @beta = param_type.ones(*@reduced_shape)
        @gy = dtype.ones(*@x_shape)
      end

      test "x.batch_norm_backward(gamma, gy) #{dtype}" do
        @x.batch_norm(@gamma, @beta)
        gx, ggamma, gbeta = @x.batch_norm_backward(@gamma, @gy)
        assert { gx.shape == @x_shape }
        assert { ggamma.shape == @reduced_shape }
        assert { gbeta.shape == @reduced_shape }
      end

      test "x.batch_norm_backward(gamma, gy, axis: [0,2,3]) #{dtype}" do
        @reduced_shape = [1, @x_shape[1], 1, 1]
        @gamma = param_type.ones(@reduced_shape) * 2
        @beta = param_type.ones(@reduced_shape)
        @x.batch_norm(@gamma, @beta, axis: [0, 2, 3])
        gx, ggamma, gbeta = @x.batch_norm_backward(@gamma, @gy, axis: [0, 2, 3])
        assert { gx.shape == @x_shape }
        assert { ggamma.shape == @reduced_shape }
        assert { gbeta.shape == @reduced_shape }
      end

      test "x.batch_norm_backward(gamma, gy, mean:, inv_std:) #{dtype}" do
        mean = param_type.new(*@reduced_shape)
        inv_std = param_type.new(*@reduced_shape)
        @x.batch_norm(@gamma, @beta, mean: mean, inv_std: inv_std)
        gx, ggamma, gbeta = @x.batch_norm_backward(@gamma, @gy, mean: mean, inv_std: inv_std)
        assert { gx.shape == @x_shape }
        assert { ggamma.shape == @reduced_shape }
        assert { gbeta.shape == @reduced_shape }
      end
    end

    sub_test_case "fixed_batch_norm" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @in_dims = [5, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @reduced_shape = [1].concat(@x_shape[1..-1])
        @x = dtype.ones(*@x_shape) * 3
        @gamma = param_type.ones(*@reduced_shape) * 2
        @beta = param_type.ones(*@reduced_shape)
        @mean = param_type.ones(*@reduced_shape)
        @var = param_type.ones(*@reduced_shape)
      end

      test "x.fixed_batch_norm(gamma, beta, mean, var) #{dtype}" do
        y = @x.fixed_batch_norm(@gamma, @beta, @mean, @var)
        assert { y.shape == @x_shape }
        # TODO: check output values
      end

      test "x.fixed_batch_norm(gamma, beta, mean, var, axis: [0]) #{dtype}" do
        assert { @x.fixed_batch_norm(@gamma, @beta, @mean, @var) == @x.fixed_batch_norm(@gamma, @beta, @mean, @var, axis: [0]) }
      end

      test "x.fixed_batch_norm(gamma, beta, mean, var, axis: [0, 2, 3]) #{dtype}" do
        reduced_shape = [1, @x_shape[1], 1, 1]
        gamma = param_type.ones(reduced_shape) * 2
        beta = param_type.ones(reduced_shape)
        mean = param_type.ones(reduced_shape) * 2
        var = param_type.ones(reduced_shape)
        y = @x.fixed_batch_norm(gamma, beta, mean, var, axis: [0, 2, 3])
        assert { y.shape == @x_shape }
        # TODO: check output values
      end
    end

    sub_test_case "max_pool" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @in_dims = [5, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @ksize = [3] * @in_dims.size
        @x = dtype.ones(*@x_shape) * 3
      end

      test "x.max_pool(ksize) #{dtype}" do
        y = @x.max_pool(@ksize)
        assert { y.shape == [@batch_size, @in_channels, 1, 1] }
        assert y.to_a.flatten.all? { |e| e.to_i == 3 }
      end

      test "x.max_pool(ksize, stride:, pad:) #{dtype}" do
        stride = [2] * @in_dims.size
        pad = [1] * @in_dims.size
        y = @x.max_pool(@ksize, stride: stride, pad: pad)
        assert { y.shape == [@batch_size, @in_channels, 3, 2] }
        assert y.to_a.flatten.all? { |e| e.to_i == 3 }
      end
    end

    sub_test_case "avg_pool(pad_value: nil)" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @in_dims = [5, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @ksize = [3] * @in_dims.size
        @x = dtype.ones(*@x_shape) * 3
      end

      test "x.avg_pool(ksize) #{dtype}" do
        y = @x.avg_pool(@ksize)
        assert { y.shape == [@batch_size, @in_channels, 1, 1] }
        assert y.to_a.flatten.all? { |e| e.to_i == 3 }
      end

      test "x.avg_pool(ksize, stride:, pad:) #{dtype}" do
        stride = [2] * @in_dims.size
        pad = [1] * @in_dims.size
        y = @x.avg_pool(@ksize, stride: stride, pad: pad)
        assert { y.shape == [@batch_size, @in_channels, 3, 2] }
        # TODO: assert values
      end
    end

    sub_test_case "avg_pool(pad_value: 0)" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @in_dims = [5, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @ksize = [3] * @in_dims.size
        @x = dtype.ones(*@x_shape) * 3
      end

      test "x.avg_pool(ksize, stride:, pad:) #{dtype}" do
        stride = [2] * @in_dims.size
        pad = [1] * @in_dims.size
        y_pad_0 = @x.avg_pool(@ksize, pad_value: 0, stride: stride, pad: pad)
        y_pad_nil = @x.avg_pool(@ksize, pad_value: nil, stride: stride, pad: pad)
        assert { y_pad_0.shape == y_pad_nil.shape }
        assert { y_pad_0 != y_pad_nil }
      end
    end

    sub_test_case "max_pool_backward" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @in_dims = [5, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @ksize = [3] * @in_dims.size
        @x = dtype.ones(*@x_shape) * 3
      end

      test "x.max_pool_backward(ksize) #{dtype}" do
        y = @x.max_pool(@ksize)
        gy = dtype.ones(*y.shape)
        gx = @x.max_pool_backward(y, gy, @ksize)
        assert { gx.shape == @x.shape }
        # TODO: assert values
      end

      test "x.max_pool_backward(ksize, stride:, pad:) #{dtype}" do
        stride = [2] * @in_dims.size
        pad = [1] * @in_dims.size
        y = @x.max_pool(@ksize, stride: stride, pad: pad)
        gy = dtype.ones(*y.shape)
        gx = @x.max_pool_backward(y, gy, @ksize, stride: stride, pad: pad)
        assert { gx.shape == @x.shape }
        # TODO: assert values
      end
    end

    sub_test_case "avg_pool_backward" do
      setup do
        @batch_size = 2
        @in_channels = 3
        @in_dims = [5, 3]
        @x_shape = [@batch_size, @in_channels].concat(@in_dims)
        @ksize = [3] * @in_dims.size
        @x = dtype.ones(*@x_shape) * 3
      end

      test "x.avg_pool_backward(ksize) #{dtype}" do
        y = @x.avg_pool(@ksize)
        gy = dtype.ones(*y.shape)
        gx = @x.avg_pool_backward(y, gy, @ksize)
        assert { gx.shape == @x.shape }
        # TODO: assert values
      end

      test "x.avg_pool_backward(ksize, stride:, pad:) #{dtype}" do
        stride = [2] * @in_dims.size
        pad = [1] * @in_dims.size
        y = @x.avg_pool(@ksize, stride: stride, pad: pad)
        gy = dtype.ones(*y.shape)
        gx = @x.avg_pool_backward(y, gy, @ksize, stride: stride, pad: pad)
        assert { gx.shape == @x.shape }
        # TODO: assert values
      end
    end

    sub_test_case "conv_grad_w gy shape" do
      setup do
        @x = dtype.ones(2, 3, 10, 7)
        @w_shape = [2, 3, 2, 3]
      end

      test "the spatial size of gy has to be the convolution output size #{dtype}" do
        assert { @x.conv_grad_w(dtype.ones(2, 2, 9, 5), @w_shape).shape == @w_shape }
        [[2, 2, 8, 5], [2, 2, 12, 5], [2, 2, 9, 4]].each do |shape|
          e = assert_raise(Cumo::NArray::ShapeError) { @x.conv_grad_w(dtype.ones(*shape), @w_shape) }
          assert { e.message.include?("does not match with the convolution output size") }
        end
      end

      test "a stride that does not divide evenly takes the floor #{dtype}" do
        x = dtype.ones(2, 3, 10, 10)
        w_shape = [2, 3, 2, 2]
        assert { x.conv_grad_w(dtype.ones(2, 2, 3, 3), w_shape, stride: 3).shape == w_shape }
        assert_raise(Cumo::NArray::ShapeError) { x.conv_grad_w(dtype.ones(2, 2, 4, 4), w_shape, stride: 3) }
      end
    end

    sub_test_case "a non-contiguous input" do
      setup do
        @x = dtype.new(1, 1, 8, 8).seq
        @max = Cumo::CUDA::CUDNN::CUDNN_POOLING_MAX
      end

      # y and gy are copied before they are read, so a strided one is allowed;
      # this pins that, not the copy itself. cuDNN recomputes the argmax from x
      # and never reads y's values, so no assertion here can see a wrong y.
      test "pooling_backward takes a strided y #{dtype}" do
        y = @x.pooling_forward(@max, 2)
        pad = dtype.zeros(1, 1, 4, 8)
        pad[true, true, true, 0...4] = y
        y_strided = pad[true, true, true, 0...4]
        assert { !y_strided.contiguous? }
        gy = dtype.new(1, 1, 4, 4).seq(1)
        gx = @x.pooling_backward(@max, y_strided, gy, 2)
        assert { gx == @x.pooling_backward(@max, y, gy, 2) }
        assert { gx.to_a.flatten.count { |v| v != 0 } == y.size }
      end

      test "pooling_backward takes a strided gy #{dtype}" do
        y = @x.pooling_forward(@max, 2)
        pad = dtype.zeros(1, 1, 4, 8)
        pad[true, true, true, 0...4] = dtype.new(1, 1, 4, 4).seq(1)
        gy_strided = pad[true, true, true, 0...4]
        assert { !gy_strided.contiguous? }
        gx = @x.pooling_backward(@max, y, gy_strided, 2)
        assert { gx == @x.pooling_backward(@max, y, dtype.new(1, 1, 4, 4).seq(1), 2) }
        assert { gx.to_a.flatten.count { |v| v != 0 } == y.size }
      end
    end

    sub_test_case "a stride of zero" do
      setup do
        @x = dtype.new(1, 1, 8, 8).seq
        @w = dtype.new(1, 1, 2, 2).seq
        @max = Cumo::CUDA::CUDNN::CUDNN_POOLING_MAX
      end

      # ruby.h defines NDEBUG, so the assert that used to guard the division in
      # GetConvOutDim never ran and the process took a SIGFPE instead
      test "the conv entry points reject it #{dtype}" do
        assert_raise(ArgumentError) { @x.conv(@w, stride: 0) }
        assert_raise(ArgumentError) { @x.conv_transpose(@w, stride: 0) }
        assert_raise(ArgumentError) { @x.conv_grad_w(@x.conv(@w), @w.shape, stride: 0) }
      end

      test "the pooling entry points reject it #{dtype}" do
        assert_raise(ArgumentError) { @x.pooling_forward(@max, 0) }
        assert_raise(ArgumentError) { @x.pooling_forward(@max, 2, stride: 0) }
        assert_raise(ArgumentError) { @x.max_pool(0) }
        assert_raise(ArgumentError) { @x.avg_pool(0) }
        y = @x.pooling_forward(@max, 2)
        assert_raise(ArgumentError) { @x.pooling_backward(@max, y, dtype.ones(*y.shape), 2, stride: 0) }
      end

      test "a positive stride still goes through #{dtype}" do
        assert { @x.conv(@w, stride: 2).shape == [1, 1, 4, 4] }
        assert { @x.conv_transpose(@w, stride: 2).shape == [1, 1, 16, 16] }
        assert { @x.pooling_forward(@max, 2).shape == [1, 1, 4, 4] }
      end
    end

    sub_test_case "a negative pad" do
      setup do
        @x = dtype.new(1, 1, 8, 8).seq
        @w = dtype.new(1, 1, 2, 2).seq
      end

      def assert_pad_refused(&block)
        assert_raise_with_message(ArgumentError, /pad must not be negative/, &block)
      end

      [-1, [-1, 0], [0, -1], [5, -1]].each do |pad|
        test "the conv entry points reject pad: #{pad} #{dtype}" do
          assert_pad_refused { @x.conv(@w, pad: pad) }
          assert_pad_refused { @x.conv_transpose(@w, pad: pad) }
          assert_pad_refused { @x.conv_transpose(@w, pad: pad, out_size: [9, 9]) }
          gy = dtype.ones(1, 1, *Array(pad).cycle.first(2).map { |p| 7 + 2 * p })
          assert_pad_refused { @x.conv_grad_w(gy, @w.shape, pad: pad) }
        end

        test "the pooling entry points reject pad: #{pad} #{dtype}" do
          assert_pad_refused { @x.max_pool(2, pad: pad) }
          assert_pad_refused { @x.avg_pool(2, pad: pad) }
          y = dtype.ones(1, 1, *Array(pad).cycle.first(2).map { |p| 4 + p })
          assert_pad_refused { @x.max_pool_backward(y, y, 2, pad: pad) }
          assert_pad_refused { @x.avg_pool_backward(y, y, 2, pad: pad) }
        end
      end

      test "the last of three spatial axes is checked too #{dtype}" do
        x = dtype.new(1, 1, 4, 4, 4).seq
        assert_pad_refused { x.conv(dtype.ones(1, 1, 2, 2, 2), pad: [0, 0, -1]) }
        assert_pad_refused { x.max_pool(2, pad: [0, 0, -1]) }
      end
    end

    # Whether an overlap shows depends on the size and the dtype, since cuDNN
    # picks another algorithm for another size.
    # cuDNN moves half values two at a time, and an error on the GPU takes every
    # later call in the process down with it
    test "batch_norm with a view that starts at an odd element #{dtype}" do
      shape = [2, 4, 16, 16]
      x = dtype.new(*shape).rand
      params = Array.new(2) { param_type.new(1, 4, 1, 1).rand + 0.5 }
      want = x.batch_norm(*params, axis: [0, 2, 3])
      odd = lambda do |values|
        base = dtype.new(values.size + 2).fill(7)
        view = base[1..values.size]
        view.reshape!(*shape)
        [base, view.store(values)]
      end

      assert_equal(want, odd.call(x).last.batch_norm(*params, axis: [0, 2, 3]))
      [x, odd.call(x).last, nil].each do |input|
        base, y = odd.call(x)
        got = (input || y).batch_norm(*params, axis: [0, 2, 3], y: y)
        assert_same(y, got)
        assert_equal(want, y)
        assert_equal([7.0, 7.0], [base[0], base[-1]].map(&:to_f))
      end
    end

    sub_test_case "an output that shares memory with an input" do
      setup do
        @x = dtype.new(4, 16, 64, 64).rand
        @g = dtype.new(4, 16, 64, 64).rand
        @w = dtype.new(16, 16, 3, 3).rand
        @pool = { stride: 1, pad: 1 }
        @params = Array.new(4) { param_type.new(1, 16, 1, 1).rand + 0.5 }
        @axis = { axis: [0, 2, 3] }
        @tolerance = { Cumo::DFloat => 1e-9, Cumo::SFloat => 1e-4, Cumo::HFloat => 2e-2, Cumo::BFloat => 2e-1 }[dtype]
      end

      # The elements of base from offset on, seen in another shape.
      def part(base, offset, shape)
        flat = base.view
        flat.reshape!(base.size)
        v = flat[offset...(offset + shape.reduce(:*))]
        v.reshape!(*shape)
        v
      end

      # Two arrays of x's shape, the second 16 elements further on.
      def shifted
        base = @x.class.new(@x.size + 16).rand
        [part(base, 0, @x.shape), part(base, 16, @x.shape)]
      end

      def assert_close(want, got, label)
        want = Cumo::DFloat.cast(want)
        error = ((Cumo::DFloat.cast(got) - want).abs.max(nan: true) / want.abs.max).to_f
        assert_operator(error, :<=, @tolerance, label)
      end

      %i[conv conv_transpose].each do |name|
        test "#{name} #{dtype}" do
          want = @x.send(name, @w, pad: 1)
          y = @x.dup
          assert_close(want, y.send(name, @w, pad: 1, y: y), "x")
          x, y = shifted
          assert_close(x.dup.send(name, @w, pad: 1), x.send(name, @w, pad: 1, y: y), "a part of x")
          y = @g.dup
          w = part(y, 0, @w.shape)
          assert_close(@x.send(name, w.dup, pad: 1), @x.send(name, w, pad: 1, y: y), "w")
          y = @g.dup
          b = part(y, 0, [16])
          assert_close(@x.send(name, @w, b: b.dup, pad: 1), @x.send(name, @w, b: b, pad: 1, y: y), "b")
        end
      end

      test "conv_grad_w #{dtype}" do
        want = @x.conv_grad_w(@g, @w.shape, pad: 1)
        x = @x.dup
        assert_close(want, x.conv_grad_w(@g, @w.shape, pad: 1, gw: part(x, 0, @w.shape)), "x")
        gy = @g.dup
        assert_close(want, @x.conv_grad_w(gy, @w.shape, pad: 1, gw: part(gy, 0, @w.shape)), "gy")
      end

      %i[max_pool avg_pool].each do |name|
        test "#{name} and its backward #{dtype}" do
          y = @x.send(name, [3, 3], **@pool)
          x = @x.dup
          assert_close(y, x.send(name, [3, 3], **@pool, y: x), "x")
          want = @x.send(:"#{name}_backward", y, @g, [3, 3], **@pool)
          x = @x.dup
          assert_close(want, x.send(:"#{name}_backward", y, @g, [3, 3], **@pool, gx: x), "x")
          gy = @g.dup
          assert_close(want, @x.send(:"#{name}_backward", y, gy, [3, 3], **@pool, gx: gy), "gy")
          gx = y.dup
          assert_close(want, @x.send(:"#{name}_backward", gx, @g, [3, 3], **@pool, gx: gx), "y")
        end
      end

      test "batch_norm, fixed_batch_norm and batch_norm_backward #{dtype}" do
        gamma, beta, mean, var = @params
        run = {
          "batch_norm" => ->(x, **o) { x.batch_norm(gamma, beta, **@axis, **o) },
          "fixed_batch_norm" => ->(x, **o) { x.fixed_batch_norm(gamma, beta, mean, var, **@axis, **o) }
        }
        run.each do |label, f|
          x, y = shifted
          assert_close(f.call(x.dup), f.call(x, y: y), "#{label} a part of x")
          x = @x.dup
          assert_close(f.call(@x), f.call(x, y: x), "#{label} in place")
        end
        gy, gx = shifted
        want = @x.batch_norm_backward(gamma, gy.dup, **@axis)
        got = @x.batch_norm_backward(gamma, gy, **@axis, gx: gx)
        3.times { |i| assert_close(want[i], got[i], "batch_norm_backward #{i}") }
        want = @x.batch_norm_backward(gamma, @g, **@axis)
        gy = @g.dup
        assert_close(want[0], @x.batch_norm_backward(gamma, gy, **@axis, gx: gy)[0], "batch_norm_backward in place")
      end

      # cuDNN writes the statistics and the gradients of the parameters too
      test "the small outputs of batch normalization #{dtype}" do
        shape = [1, 16, 1, 1]
        fresh = lambda do
          { running_mean: param_type.zeros(*shape),
            running_var: param_type.ones(*shape),
            mean: param_type.zeros(*shape),
            inv_std: param_type.zeros(*shape) }
        end
        fresh.call.each_key do |out|
          2.times do |i|
            given = @params.first(2).map(&:dup)
            want = @x.batch_norm(*@params.first(2), **@axis, **fresh.call, out => given[i].dup)
            got = @x.batch_norm(*given, **@axis, **fresh.call, out => given[i])
            assert_close(want, got, "parameter #{i} as #{out}")
          end
        end
        next unless param_type == dtype

        x = @x.dup
        want = @x.batch_norm(*@params.first(2), **@axis, mean: param_type.zeros(*shape), inv_std: param_type.zeros(*shape))
        got = x.batch_norm(*@params.first(2), **@axis, mean: part(x, 0, shape), inv_std: param_type.zeros(*shape))
        assert_close(want, got, "x as mean")
        want = @x.batch_norm_backward(@params[0], @g, **@axis)
        %i[ggamma gbeta].each do |out|
          gy = @g.dup
          got = @x.batch_norm_backward(@params[0], gy, **@axis, out => part(gy, 0, shape))
          3.times { |i| assert_close(want[i], got[i], "gy as #{out}, #{i}") }
        end
      end
    end

    sub_test_case "given output arrays" do
      setup do
        @x_shape = [2, 3, 5, 3]
        @reduced_shape = [1].concat(@x_shape[1..-1])
        @w_shape = [2, 3, 2, 3]
        @ksize = [3, 3]
        @x = dtype.ones(*@x_shape) * 3
        @gamma = param_type.ones(*@reduced_shape) * 2
        @beta = param_type.ones(*@reduced_shape)
        @mean = param_type.ones(*@reduced_shape)
        @var = param_type.ones(*@reduced_shape)
        @gy = dtype.ones(*@x_shape)
        @w = dtype.ones(*@w_shape)
      end

      test "batch_norm(y:) #{dtype}" do
        assert_raise(Cumo::NArray::ShapeError) { @x.batch_norm(@gamma, @beta, y: dtype.zeros(1)) }
        assert_raise(Cumo::NArray::ShapeError) { @x.batch_norm(@gamma, @beta, y: dtype.zeros(2, 3, 5, 6)[true, true, true, 0..2]) }
        y = dtype.zeros(*@x_shape)
        assert { @x.batch_norm(@gamma, @beta, y: y).equal?(y) }
        assert { y == @x.batch_norm(@gamma, @beta) }
      end

      test "fixed_batch_norm(y:) #{dtype}" do
        assert_raise(Cumo::NArray::ShapeError) { @x.fixed_batch_norm(@gamma, @beta, @mean, @var, y: dtype.zeros(1)) }
        y = dtype.zeros(*@x_shape)
        assert { y == @x.fixed_batch_norm(@gamma, @beta, @mean, @var, y: y) }
      end

      test "batch_norm_backward(gx:, ggamma:, gbeta:) #{dtype}" do
        @x.batch_norm(@gamma, @beta)
        assert_raise(Cumo::NArray::ShapeError) { @x.batch_norm_backward(@gamma, @gy, gx: dtype.zeros(1)) }
        assert_raise(Cumo::NArray::ShapeError) { @x.batch_norm_backward(@gamma, @gy, ggamma: param_type.zeros(1)) }
        assert_raise(Cumo::NArray::ShapeError) { @x.batch_norm_backward(@gamma, @gy, gbeta: param_type.zeros(1)) }
        gx = dtype.zeros(*@x_shape)
        ggamma = param_type.zeros(*@reduced_shape)
        gbeta = param_type.zeros(*@reduced_shape)
        assert { @x.batch_norm_backward(@gamma, @gy, gx: gx, ggamma: ggamma, gbeta: gbeta) == [gx, ggamma, gbeta] }
      end

      test "max_pool(y:) and max_pool_backward(gx:) #{dtype}" do
        assert_raise(Cumo::NArray::ShapeError) { @x.max_pool(@ksize, y: dtype.zeros(1)) }
        y = @x.max_pool(@ksize)
        gy = dtype.ones(*y.shape)
        assert_raise(Cumo::NArray::ShapeError) { @x.max_pool_backward(y, gy, @ksize, gx: dtype.zeros(1)) }
        gx = dtype.zeros(*@x_shape)
        assert { @x.max_pool_backward(y, gy, @ksize, gx: gx).equal?(gx) }
      end

      test "max_pool_backward checks y and gy #{dtype}" do
        # both are read through a descriptor built from y's shape and this
        # class's dtype, so cuDNN never learns how long either one is
        other = dtype == Cumo::SFloat ? Cumo::DFloat : Cumo::SFloat
        y = @x.max_pool(@ksize)
        gy = dtype.ones(*y.shape)
        assert_raise(Cumo::NArray::ShapeError) { @x.max_pool_backward(y, dtype.ones(1), @ksize) }
        assert_raise(Cumo::NArray::ShapeError) { @x.max_pool_backward(dtype.ones(1), gy, @ksize) }
        assert_raise(Cumo::NArray::ShapeError) { @x.max_pool_backward(dtype.ones(*@x_shape), dtype.ones(*@x_shape), @ksize) }
        assert_raise(TypeError) { @x.max_pool_backward(y, other.ones(*y.shape), @ksize) }
        assert_raise(TypeError) { @x.max_pool_backward(other.ones(*y.shape), gy, @ksize) }
        assert_raise(Cumo::NArray::ShapeError) { @x.avg_pool_backward(y, dtype.ones(1), @ksize) }
        # a y and gy of the pooling output shape still go through
        assert { @x.max_pool_backward(y, gy, @ksize).sum.to_f == y.size }
      end

      test "conv(y:), conv_transpose(y:) and conv_grad_w(gw:) #{dtype}" do
        assert_raise(Cumo::NArray::ShapeError) { @x.conv(@w, y: dtype.zeros(1)) }
        y = @x.conv(@w)
        assert_raise(Cumo::NArray::ShapeError) { @x.conv_grad_w(y, @w_shape, gw: dtype.zeros(1)) }
        gw = dtype.zeros(*@w_shape)
        assert { @x.conv_grad_w(y, @w_shape, gw: gw).equal?(gw) }
        assert_raise(Cumo::NArray::ShapeError) { @x.conv_transpose(@w, y: dtype.zeros(1)) }
      end
    end
  end

  sub_test_case "bias shape" do
    # w is [out, in, ...] for conv and [in, out, ...] for conv_transpose, so a
    # bias the length of the other end has to be refused by both.
    test "a bias that is not one value per output channel is refused" do
      sf = Cumo::SFloat
      x = sf.ones(1, 2, 5, 5)
      { conv: sf.ones(3, 2, 3, 3), conv_transpose: sf.ones(2, 3, 3, 3) }.each do |m, w|
        assert_equal 3, x.send(m, w, b: sf.ones(3), stride: 1, pad: 1).shape[1], "#{m} takes 3"
        [sf.ones(1), sf.ones(2), sf.ones(1, 3), sf.ones(3, 1)].each do |b|
          assert_raise(Cumo::NArray::ShapeError, "#{m} b=#{b.shape}") do
            x.send(m, w, b: b, stride: 1, pad: 1)
          end
        end
      end
    end
  end

  sub_test_case "convolution unwinding" do
    # The search allocates, so a ceiling nothing can meet raises with the
    # descriptors already built. They used to stay: 400 bytes a call.
    test "a convolution that raises on the way gives its descriptors back" do
      script = <<~RUBY
        require "cumo/narray"
        def rss_kb; File.read("/proc/self/statm").split[1].to_i * 4; end
        x = Cumo::SFloat.ones(8, 16, 16, 16)
        w = Cumo::SFloat.ones(32, 16, 5, 5)
        op = -> { x.conv(w, stride: 1, pad: 2) }
        raised = 0
        400.times { begin; op.call; rescue Cumo::CUDA::OutOfMemoryError; raised += 1; end }
        GC.start
        before = rss_kb
        4000.times { begin; op.call; rescue Cumo::CUDA::OutOfMemoryError; raised += 1; end }
        GC.start
        puts [raised, rss_kb - before].join(" ")
      RUBY
      out = IO.popen({ "CUMO_CUDNN_MAX_WORKSPACE_SIZE" => (10**18).to_s },
                     [RbConfig.ruby, "-I#{File.expand_path("../lib", __dir__)}", "-e", script], &:read)
      raised, grew_kb = out.split.map(&:to_i)
      assert_equal 4400, raised, "every call raised"
      assert_operator grew_kb, :<, 400, "4000 raises grew the heap by #{grew_kb}KB"
    end
  end

  # A child starts without a stream, and whether one was made is what decides.
  sub_test_case "convolution workspace" do
    test "a convolution returns while the GPU works and keeps its answer" do
      omit "a launch waits for its kernel here" if ENV["CUDA_LAUNCH_BLOCKING"] == "1"
      omit "giving memory back waits without the pool" unless Cumo::CUDA::MemoryPool.enabled?
      assert_equal("[[true, true], [true, true]]", run_child(<<~RUBY))
        #{CONV_WORKSPACE_PRELUDE}
        slow = Cumo::SFloat.new(4096, 4096).fill(1)
        slow.dot(slow).free
        print(calls.zip(wants).map do |call, want|
          Runtime.cudaDeviceSynchronize
          5.times { slow.dot(slow).free }
          got = call.call
          early = !Runtime.cudaStreamQuery(0)
          dirty.call.each { |a| a.fill(0x3a) }
          [early, got.eq(want).all?]
        end)
      RUBY
    end

    test "what takes the workspace can be written on another stream" do
      assert_equal("[true, true]", run_child(<<~RUBY))
        #{CONV_WORKSPACE_PRELUDE}
        other = nil
        print(calls.zip(wants).map do |call, want|
          Array.new(12) do
            Runtime.cudaDeviceSynchronize
            got = call.call
            other ||= Stream.new(non_blocking: true)
            arrays = dirty.call
            other.use
            6.times { arrays.each { |a| a.fill(0x3a) } }
            Stream.null.use
            Runtime.cudaDeviceSynchronize
            got.eq(want).all?
          end.all?
        end)
      RUBY
    end
  end

  sub_test_case "batch norm axis" do
    test "an axis cuDNN has no mode for is refused" do
      sf = Cumo::SFloat
      x = sf.ones(2, 3, 4, 5)
      g = sf.ones(5)
      b = sf.zeros(5)
      msg = /takes axis \[0\] or every axis but 1/
      assert_raise_with_message(ArgumentError, msg) { x.batch_norm(g, b, axis: [0, 1, 2]) }
      assert_raise_with_message(ArgumentError, msg) { x.batch_norm_backward(g, sf.ones(2, 3, 4, 5), axis: [0, 1, 2]) }
      assert_raise_with_message(ArgumentError, msg) { x.fixed_batch_norm(g, b, sf.zeros(5), sf.ones(5), axis: [0, 1, 2]) }
    end
  end

  sub_test_case "bias validation" do
    test "a bias of another class is refused before the convolution writes" do
      sf = Cumo::SFloat
      x = sf.ones(2, 3, 8, 8)
      { conv: sf.ones(4, 3, 3, 3), conv_transpose: sf.ones(3, 4, 3, 3) }.each do |m, w|
        # zeros, so that running the convolution would show
        y = sf.zeros(*x.send(m, w, stride: 1, pad: 1).shape)
        assert_raise(TypeError, m.to_s) { x.send(m, w, b: Cumo::DFloat.ones(4), stride: 1, pad: 1, y: y) }
        assert_equal 0.0, y.abs.max.to_f, "#{m} left y alone"
      end
    end
  end

  # Both sixteen-bit types take the same path through cuDNN and differ only in
  # how much of an answer they can hold, so they run the same cases.
  [Cumo::HFloat, Cumo::BFloat].select { |k| float_types.include?(k) }.each do |hf|
   sf = Cumo::SFloat
   close_tol = hf::EPSILON * 2

   sub_test_case hf.name.split("::").last do

    def seq(klass, shape, modulo)
      klass.cast(Cumo::Int32.new(*shape).seq % modulo)
    end

    # Integers this small are exact in either sixteen-bit type and so are the
    # sums of them, so a convolution over them answers SFloat's answer to the
    # bit whatever the mantissa does. Thirds are the rounding these cases mean
    # to cover.
    def thirds(klass, shape, modulo)
      klass.cast(Cumo::SFloat.cast(Cumo::Int32.new(*shape).seq % modulo) / 3)
    end

    # cuDNN picks its algorithm by benchmarking, and a sixteen-bit type is
    # allowed tensor cores, so which one wins varies between processes and so
    # does the last place of the answer. Everything here is compared against
    # SFloat within the element type's own precision rather than to the bit.
    define_method(:assert_close_to_sfloat) do |got, ref|
      scale = [ref.abs.max.to_a.first, 1.0].max
      assert_in_delta 0.0, (Cumo::SFloat.cast(got) - ref).abs.max.to_a.first, scale * close_tol
    end

    test "a convolution answers what SFloat answers" do
      x = thirds(hf, [2, 8, 6, 6], 4)
      w = thirds(hf, [8, 8, 1, 1], 3)
      b = thirds(hf, [8], 3)
      assert_close_to_sfloat x.conv(w), sf.cast(x).conv(sf.cast(w))
      assert_close_to_sfloat x.conv(w, b: b), sf.cast(x).conv(sf.cast(w), b: sf.cast(b))
    end

    test "a 3x3 convolution and its two gradients answer what SFloat answers" do
      x = thirds(hf, [2, 8, 8, 8], 4)
      w = thirds(hf, [8, 8, 3, 3], 3)
      assert_close_to_sfloat x.conv(w), sf.cast(x).conv(sf.cast(w))
      gy = thirds(hf, x.conv(w).shape, 3)
      assert_close_to_sfloat x.conv_grad_w(gy, w.shape), sf.cast(x).conv_grad_w(sf.cast(gy), w.shape)
      assert_close_to_sfloat gy.conv_transpose(w, out_size: [8, 8]),
                             sf.cast(gy).conv_transpose(sf.cast(w), out_size: [8, 8])
    end

    test "pooling answers what SFloat answers, to the bit" do
      x = seq(hf, [2, 3, 8, 8], 7)
      y = x.max_pool(2, stride: 2)
      assert_equal sf.cast(x).max_pool(2, stride: 2).to_a, y.to_a
      gy = seq(hf, y.shape, 3)
      assert_equal sf.cast(x).max_pool_backward(sf.cast(y), sf.cast(gy), 2, stride: 2).to_a,
                   x.max_pool_backward(y, gy, 2, stride: 2).to_a
      assert_equal sf.cast(x).avg_pool(2, stride: 2).to_a, x.avg_pool(2, stride: 2).to_a
    end

    test "the batch norm parameters are SFloat, not the element type" do
      x = seq(hf, [2, 4, 3, 3], 5)
      g = sf.ones(4)
      b = sf.zeros(4)
      axis = [0, 2, 3]
      assert_equal hf, x.batch_norm(g, b, axis: axis).class
      assert_close_to_sfloat x.batch_norm(g, b, axis: axis), sf.cast(x).batch_norm(g, b, axis: axis)
      gx, ggamma, gbeta = x.batch_norm_backward(g, seq(hf, x.shape, 3), axis: axis)
      assert_equal [hf, sf, sf], [gx.class, ggamma.class, gbeta.class]
    end

    test "a parameter of x's own class is refused by name" do
      x = seq(hf, [2, 4, 3, 3], 5)
      e = assert_raise(TypeError) { x.batch_norm(hf.ones(4), sf.zeros(4), axis: [0, 2, 3]) }
      assert_equal "gamma must be Cumo::SFloat, not #{hf}", e.message
      e = assert_raise(TypeError) { x.batch_norm(sf.ones(4), hf.zeros(4), axis: [0, 2, 3]) }
      assert_equal "beta must be Cumo::SFloat, not #{hf}", e.message
    end

    test "the workspace ceiling is a positive byte count or the default" do
      assert_operator Cumo::CUDA::CUDNN.max_workspace_size, :>, 0
      assert_equal ENV["CUMO_CUDNN_MAX_WORKSPACE_SIZE"].to_i, Cumo::CUDA::CUDNN.max_workspace_size if
        ENV["CUMO_CUDNN_MAX_WORKSPACE_SIZE"].to_s =~ /\A[1-9][0-9]*\z/
    end


    test "the convolution accumulates over more channels than the element type can count" do
      # 40000 ones summed in the element type would stop at 2048 for binary16
      # and at 256 for bfloat16. The accumulation is exact and only the store
      # back into the element type rounds, so the answer is 40000 taken to it.
      x = hf.ones(1, 40_000, 1, 1)
      w = hf.ones(1, 40_000, 1, 1)
      assert_equal hf[40_000.0].to_a.first, x.conv(w).to_a.flatten.first
    end
   end
  end

  # cuDNN reads CUDNN_DEFAULT_MATH as "tensor cores are allowed", so raising the
  # search ceiling moves a single-precision convolution onto them and costs two
  # digits of accuracy without anything having asked. Which algorithm the search
  # settles on depends on what ran before it, so this takes a run of layers
  # rather than one convolution, and a child because the ceiling is read once.
  WORST_CONV_ERROR = <<~'RUBY'
    require "cumo/narray"
    worst = [
      [[4,   3, 224, 224], [ 64,  3, 7, 7], 2, 3],
      [[4,  64,  56,  56], [ 64, 64, 3, 3], 1, 1],
      [[4,  64,  56,  56], [128, 64, 3, 3], 2, 1],
      [[4, 128,  28,  28], [128, 128, 3, 3], 1, 1],
      [[4, 128,  28,  28], [256, 128, 3, 3], 2, 1],
      [[4, 256,  14,  14], [256, 256, 3, 3], 1, 1],
    ].map do |xs, ws, st, pd|
      x = Cumo::SFloat.new(*xs); x.seq(0.0, 1.0 / x.size)
      w = Cumo::SFloat.new(*ws); w.seq(-0.5, 1.0 / w.size)
      y = x.conv(w, stride: st, pad: pd)
      d = Cumo::DFloat.cast(x).conv(Cumo::DFloat.cast(w), stride: st, pad: pd)
      e = (Cumo::DFloat.cast(y) - d).abs.max.to_f / d.abs.max.to_f
      x = w = y = d = nil
      GC.start
      e
    end.max
    puts "WORST=#{worst}"
  RUBY

  def worst_conv_error(allow_tf32)
    env = { "CUMO_CUDNN_MAX_WORKSPACE_SIZE" => (64 << 20).to_s,
            "CUMO_ALLOW_TF32" => (allow_tf32 ? "1" : nil) }
    Float(run_child(WORST_CONV_ERROR, env: env)[/WORST=(\S+)/, 1])
  end

  sub_test_case "workspace ceiling" do
    # the README reports what each of these buys, so the number is part of it
    test "the default is the one the README reports" do
      omit("set from the environment") if ENV["CUMO_CUDNN_MAX_WORKSPACE_SIZE"].to_s =~ /\A[1-9][0-9]*\z/
      assert_equal 128 << 20, Cumo::CUDA::CUDNN.max_workspace_size
    end
  end

  sub_test_case "tensor cores" do
    test "single precision keeps its accuracy when the search ceiling is raised" do
      # the same run answers about 2e-04 once tensor cores are allowed, and a
      # card that has none answers the same either way, leaving nothing to check
      allowed = worst_conv_error(true)
      omit("this card does not put single precision on tensor cores") if allowed < 1e-4
      assert_operator worst_conv_error(false), :<, 5e-5
    end
  end

  # Giving an argument its buffer runs allocate, and making one contiguous
  # runs dup: both are Ruby, and a pointer or a count taken before them
  # reached cuDNN after that Ruby had freed or reshaped the array.
  def max_pool_mode
    Cumo::CUDA::CUDNN::CUDNN_POOLING_MAX
  end

  def trap_reshape(out, &blk)
    out.define_singleton_method(:allocate) do
      unless @done
        @done = true
        blk.call
      end
      super()
    end
  end

  # Gives the array another shape, the way a caller can from Ruby.
  def reshape!(array, *dims)
    array.free
    array.__send__(:initialize, *dims)
    array.allocate
  end

  def refusal
    yield
    "no error"
  rescue StandardError => e
    "#{e.class}: #{e.message}"
  end

  sub_test_case "an argument another one's allocate took away" do
    # Frees victim from inside the trap array's allocate, which the call runs
    # after it has taken victim's pointer.
    def trap_free(trap, victim)
      trap.define_singleton_method(:allocate) do
        victim.free unless @done
        @done = true
        super()
      end
    end

    # The autotune reads the pointers again, so a call whose shape it has not
    # seen would pick up the new ones and hide the defect this pins.
    def warm(x, w)
      x.conv(w, y: Cumo::SFloat.new(*x.shape))
      x.conv_transpose(w, y: Cumo::SFloat.new(*x.shape))
      x.conv_grad_w(Cumo::SFloat.new(*x.shape).fill(1.0), w.shape, gw: Cumo::SFloat.new(*w.shape))
    end

    test "every call refuses it rather than reading another array's memory" do
      w = Cumo::SFloat.new(1, 1, 1, 1).fill(1.0)
      warm(Cumo::SFloat.new(1, 1, 4, 4).seq(1), w)
      lost = "RuntimeError: %s lost its buffer before the call"
      got = {}
      want = {}

      got[:conv] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 4, 4)
        trap_free(y, x)
        x.conv(w, y: y)
      end
      want[:conv] = lost % "x"

      got[:conv_bias] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        b = Cumo::SFloat.new(1).fill(0.5)
        y = Cumo::SFloat.new(1, 1, 4, 4)
        trap_free(y, b)
        x.conv(w, b: b, y: y)
      end
      want[:conv_bias] = lost % "b"

      got[:conv_transpose] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 4, 4)
        trap_free(y, x)
        x.conv_transpose(w, y: y)
      end
      want[:conv_transpose] = lost % "x"

      got[:conv_grad_w] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        gw = Cumo::SFloat.new(1, 1, 1, 1)
        trap_free(gw, x)
        x.conv_grad_w(Cumo::SFloat.new(1, 1, 4, 4).fill(1.0), [1, 1, 1, 1], gw: gw)
      end
      want[:conv_grad_w] = lost % "x"

      got[:pooling_forward] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 2, 2)
        trap_free(y, x)
        x.pooling_forward(max_pool_mode, 2, y: y)
      end
      want[:pooling_forward] = lost % "x"

      got[:pooling_backward] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = x.pooling_forward(max_pool_mode, 2)
        gx = Cumo::SFloat.new(1, 1, 4, 4)
        trap_free(gx, y)
        x.pooling_backward(max_pool_mode, y, Cumo::SFloat.new(1, 1, 2, 2).fill(1.0), 2, gx: gx)
      end
      want[:pooling_backward] = lost % "y"

      got[:batch_norm] = refusal do
        gamma = Cumo::SFloat.new(4).fill(1.0)
        y = Cumo::SFloat.new(8, 4)
        trap_free(y, gamma)
        Cumo::SFloat.new(8, 4).seq(1).batch_norm(gamma, Cumo::SFloat.new(4).fill(0.0), y: y)
      end
      want[:batch_norm] = lost % "gamma"

      # The optional outputs come after y, so this one goes through a later
      # one of them rather than through y.
      got[:batch_norm_running] = refusal do
        running_mean = Cumo::SFloat.new(4).fill(0.0)
        inv_std = Cumo::SFloat.new(4)
        trap_free(inv_std, running_mean)
        Cumo::SFloat.new(8, 4).seq(1).batch_norm(
          Cumo::SFloat.new(4).fill(1.0), Cumo::SFloat.new(4).fill(0.0),
          running_mean: running_mean, running_var: Cumo::SFloat.new(4).fill(1.0),
          inv_std: inv_std, y: Cumo::SFloat.new(8, 4)
        )
      end
      want[:batch_norm_running] = lost % "running_mean"

      got[:batch_norm_backward] = refusal do
        gamma = Cumo::SFloat.new(4).fill(1.0)
        gx = Cumo::SFloat.new(8, 4)
        trap_free(gx, gamma)
        Cumo::SFloat.new(8, 4).seq(1).batch_norm_backward(gamma, Cumo::SFloat.new(8, 4).fill(1.0), gx: gx)
      end
      want[:batch_norm_backward] = lost % "gamma"

      got[:fixed_batch_norm] = refusal do
        gamma = Cumo::SFloat.new(4).fill(1.0)
        y = Cumo::SFloat.new(8, 4)
        trap_free(y, gamma)
        Cumo::SFloat.new(8, 4).seq(1).fixed_batch_norm(
          gamma, Cumo::SFloat.new(4).fill(0.0), Cumo::SFloat.new(4).fill(0.0),
          Cumo::SFloat.new(4).fill(1.0), y: y
        )
      end
      want[:fixed_batch_norm] = lost % "gamma"

      # free and a private initialize leave an array with another shape, and
      # so another number of elements, which its pointer alone does not say.
      got[:shrunk] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 4, 4)
        trap_reshape(y) { reshape!(x, 1, 1, 1, 1) }
        x.conv(w, y: y)
      end
      want[:shrunk] = "Cumo::NArray::ShapeError: x no longer has the shape the call needs"

      # cuDNN sizes every parameter from the channels in x's shape, so the
      # same number of elements in another shape wrote past the end of
      # ggamma and gbeta.
      got[:reshaped] = refusal do
        x = Cumo::SFloat.new(8, 16).seq(1)
        gx = Cumo::SFloat.new(8, 16)
        trap_reshape(gx) { reshape!(x, 4, 32) }
        x.batch_norm_backward(Cumo::SFloat.new(16).fill(1.0), Cumo::SFloat.new(8, 16).fill(1.0), gx: gx)
      end
      want[:reshaped] = "Cumo::NArray::ShapeError: x no longer has the shape the call needs"

      # cuDNN blends the running statistics with what they already hold, so an
      # unallocated one used to mix in whatever the pool left in its block.
      got[:unallocated_running] = refusal do
        Cumo::SFloat.new(8, 4).seq(1).batch_norm(
          Cumo::SFloat.new(4).fill(1.0), Cumo::SFloat.new(4).fill(0.0),
          running_mean: Cumo::SFloat.new(4), running_var: Cumo::SFloat.new(4).fill(1.0)
        )
      end
      want[:unallocated_running] = "RuntimeError: cannot read unallocated NArray"

      got[:unallocated_running_var] = refusal do
        Cumo::SFloat.new(8, 4).seq(1).batch_norm(
          Cumo::SFloat.new(4).fill(1.0), Cumo::SFloat.new(4).fill(0.0),
          running_mean: Cumo::SFloat.new(4).fill(0.0), running_var: Cumo::SFloat.new(4)
        )
      end
      want[:unallocated_running_var] = "RuntimeError: cannot read unallocated NArray"

      # Making an argument contiguous runs dup, which is Ruby too, and it
      # runs before the counts were taken: the count a pointer is held to has
      # to come from the checks, not from the array as that Ruby left it.
      got[:param_shrunk_by_dup] = refusal do
        x = Cumo::SFloat.new(8, 8).seq(1)[true, 0..3]
        gamma = Cumo::SFloat.new(4).fill(1.0)
        test_case = self
        x.define_singleton_method(:dup) do
          unless @done
            @done = true
            test_case.reshape!(gamma, 2)
          end
          super()
        end
        x.batch_norm(gamma, Cumo::SFloat.new(4).fill(0.0))
      end
      want[:param_shrunk_by_dup] = "Cumo::NArray::ShapeError: gamma no longer holds the 4 elements the call needs"

      got[:x_reshaped_by_dup] = refusal do
        x = Cumo::SFloat.new(8, 4).seq(1)
        gamma = Cumo::SFloat.new(8).fill(1.0)[(0..7).step(2)]
        test_case = self
        gamma.define_singleton_method(:dup) do
          unless @done
            @done = true
            test_case.reshape!(x, 4, 8)
          end
          super()
        end
        x.batch_norm(gamma, Cumo::SFloat.new(4).fill(0.0))
      end
      want[:x_reshaped_by_dup] = "Cumo::NArray::ShapeError: x no longer has the shape the call needs"

      # Reshaping an array xfrees its shape, so the output used to be given
      # whatever took that block instead of the shape x was checked with.
      got[:x_shape_read_after_dup] = refusal do
        x = Cumo::SFloat.new(8, 4).seq(1)
        gamma = Cumo::SFloat.new(8).fill(1.0)[(0..7).step(2)]
        test_case = self
        gamma.define_singleton_method(:dup) do
          unless @done
            @done = true
            test_case.reshape!(x, 32)
          end
          super()
        end
        x.batch_norm(gamma, Cumo::SFloat.new(4).fill(0.0))
      end
      want[:x_shape_read_after_dup] = "Cumo::NArray::ShapeError: x no longer has the shape the call needs"

      # The first dimensions still match, so only the number of them says
      # this is not the shape the parameters were checked against.
      got[:x_ndim_changed_by_dup] = refusal do
        x = Cumo::SFloat.new(8, 4).seq(1)
        gamma = Cumo::SFloat.new(8).fill(1.0)[(0..7).step(2)]
        test_case = self
        gamma.define_singleton_method(:dup) do
          unless @done
            @done = true
            test_case.reshape!(x, 8, 4, 1)
          end
          super()
        end
        x.batch_norm(gamma, Cumo::SFloat.new(4).fill(0.0))
      end
      want[:x_ndim_changed_by_dup] = "Cumo::NArray::ShapeError: x no longer has the shape the call needs"

      # The frozen check runs where the array is given its buffer, which is
      # Ruby, so freezing it from in there has to be caught where the pointer
      # is taken.
      got[:frozen] = refusal do
        y = Cumo::SFloat.new(1, 1, 4, 4)
        y.define_singleton_method(:allocate) { super().tap { freeze } }
        Cumo::SFloat.new(1, 1, 4, 4).seq(1).conv(w, y: y)
      end
      want[:frozen] = "RuntimeError: cannot write to frozen NArray."

      assert_equal(want, got)
    end
  end

  # Every descriptor, and the key the algorithm cache is looked up with, is
  # built from the shape an argument has when the call reaches cuDNN, and the
  # key reads as many dimensions as the call was set up with.
  sub_test_case "an argument reshaped inside another one's allocate" do
    test "every call refuses it rather than computing with the new shape" do
      moved = "Cumo::NArray::ShapeError: %s no longer has the shape the call needs"
      got = {}
      want = {}

      got[:conv] = refusal do
        w = Cumo::SFloat.new(1, 1, 1, 1).fill(1.0)
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 4, 4)
        trap_reshape(y) do
          reshape!(x, 16, 1)
          reshape!(y, 16, 1)
        end
        x.conv(w, y: y)
      end
      want[:conv] = moved % "x"

      got[:conv_transpose] = refusal do
        w = Cumo::SFloat.new(1, 1, 1, 1).fill(1.0)
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 4, 4)
        trap_reshape(y) do
          reshape!(x, 16, 1)
          reshape!(y, 16, 1)
        end
        x.conv_transpose(w, y: y)
      end
      want[:conv_transpose] = moved % "x"

      got[:conv_grad_w] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        gy = Cumo::SFloat.new(1, 1, 4, 4).fill(1.0)
        gw = Cumo::SFloat.new(1, 1, 1, 1)
        trap_reshape(gw) do
          reshape!(x, 16, 1)
          reshape!(gy, 16, 1)
        end
        x.conv_grad_w(gy, [1, 1, 1, 1], gw: gw)
      end
      want[:conv_grad_w] = moved % "x"

      got[:pooling_forward] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 2, 2)
        trap_reshape(y) do
          reshape!(x, 1, 4, 2, 2)
          reshape!(y, 1, 4, 1, 1)
        end
        x.pooling_forward(max_pool_mode, 2, y: y)
      end
      want[:pooling_forward] = moved % "x"

      got[:pooling_backward] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = x.pooling_forward(max_pool_mode, 2)
        gy = Cumo::SFloat.new(1, 1, 2, 2).fill(1.0)
        gx = Cumo::SFloat.new(1, 1, 4, 4)
        trap_reshape(gx) do
          reshape!(x, 1, 4, 2, 2)
          reshape!(y, 1, 4, 1, 1)
          reshape!(gy, 1, 4, 1, 1)
        end
        x.pooling_backward(max_pool_mode, y, gy, 2, gx: gx)
      end
      want[:pooling_backward] = moved % "x"

      # The three below leave x alone, so each one goes through the argument it
      # names rather than through the first one checked.
      got[:conv_output] = refusal do
        w = Cumo::SFloat.new(1, 1, 1, 1).fill(1.0)
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 4, 4)
        trap_reshape(y) { reshape!(y, 16, 1) }
        x.conv(w, y: y)
      end
      want[:conv_output] = moved % "y"

      got[:conv_filter] = refusal do
        w = Cumo::SFloat.new(1, 1, 1, 1).fill(1.0)
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 4, 4)
        trap_reshape(y) { reshape!(w, 1, 1) }
        x.conv(w, y: y)
      end
      want[:conv_filter] = moved % "w"

      got[:pooling_backward_gy] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = x.pooling_forward(max_pool_mode, 2)
        gy = Cumo::SFloat.new(1, 1, 2, 2).fill(1.0)
        gx = Cumo::SFloat.new(1, 1, 4, 4)
        trap_reshape(gx) { reshape!(gy, 4, 1) }
        x.pooling_backward(max_pool_mode, y, gy, 2, gx: gx)
      end
      want[:pooling_backward_gy] = moved % "gy"

      # One case per remaining argument, so that dropping any single check
      # turns exactly one of them into a different answer.
      got[:conv_bias_shape] = refusal do
        w4 = Cumo::SFloat.new(4, 1, 1, 1).fill(1.0)
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        b = Cumo::SFloat.new(4).fill(0.5)
        y = Cumo::SFloat.new(1, 4, 4, 4)
        trap_reshape(y) { reshape!(b, 2, 2) }
        x.conv(w4, b: b, y: y)
      end
      want[:conv_bias_shape] = moved % "b"

      got[:conv_transpose_filter] = refusal do
        w = Cumo::SFloat.new(1, 1, 1, 1).fill(1.0)
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 4, 4)
        trap_reshape(y) { reshape!(w, 1, 1) }
        x.conv_transpose(w, y: y)
      end
      want[:conv_transpose_filter] = moved % "w"

      got[:conv_transpose_output] = refusal do
        w = Cumo::SFloat.new(1, 1, 1, 1).fill(1.0)
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 4, 4)
        trap_reshape(y) { reshape!(y, 16, 1) }
        x.conv_transpose(w, y: y)
      end
      want[:conv_transpose_output] = moved % "y"

      got[:conv_transpose_bias] = refusal do
        w4 = Cumo::SFloat.new(1, 4, 1, 1).fill(1.0)
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        b = Cumo::SFloat.new(4).fill(0.5)
        y = Cumo::SFloat.new(1, 4, 4, 4)
        trap_reshape(y) { reshape!(b, 2, 2) }
        x.conv_transpose(w4, b: b, y: y)
      end
      want[:conv_transpose_bias] = moved % "b"

      got[:conv_grad_w_gy] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        gy = Cumo::SFloat.new(1, 1, 4, 4).fill(1.0)
        gw = Cumo::SFloat.new(1, 1, 1, 1)
        trap_reshape(gw) { reshape!(gy, 16, 1) }
        x.conv_grad_w(gy, [1, 1, 1, 1], gw: gw)
      end
      want[:conv_grad_w_gy] = moved % "gy"

      got[:conv_grad_w_gw] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        gy = Cumo::SFloat.new(1, 1, 4, 4).fill(1.0)
        gw = Cumo::SFloat.new(1, 1, 1, 1)
        trap_reshape(gw) { reshape!(gw, 1, 1) }
        x.conv_grad_w(gy, [1, 1, 1, 1], gw: gw)
      end
      want[:conv_grad_w_gw] = moved % "gw"

      got[:pooling_forward_output] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = Cumo::SFloat.new(1, 1, 2, 2)
        trap_reshape(y) { reshape!(y, 4, 1) }
        x.pooling_forward(max_pool_mode, 2, y: y)
      end
      want[:pooling_forward_output] = moved % "y"

      # y is read through the contiguous copy its dup answered, so that copy is
      # the one held to the shape rather than the array the caller passed.
      got[:pooling_backward_y] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        wide = Cumo::SFloat.new(1, 1, 2, 4).fill(1.0)
        y = wide[true, true, true, 0..1]
        held = nil
        y.define_singleton_method(:dup) { held = super() }
        gy = Cumo::SFloat.new(1, 1, 2, 2).fill(1.0)
        gx = Cumo::SFloat.new(1, 1, 4, 4)
        trap_reshape(gx) { reshape!(held, 4, 1) }
        x.pooling_backward(max_pool_mode, y, gy, 2, gx: gx)
      end
      want[:pooling_backward_y] = moved % "y"

      got[:pooling_backward_gx] = refusal do
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        y = x.pooling_forward(max_pool_mode, 2)
        gy = Cumo::SFloat.new(1, 1, 2, 2).fill(1.0)
        gx = Cumo::SFloat.new(1, 1, 4, 4)
        trap_reshape(gx) { reshape!(gx, 16, 1) }
        x.pooling_backward(max_pool_mode, y, gy, 2, gx: gx)
      end
      want[:pooling_backward_gx] = moved % "gx"

      # The three batch norm templates hold their input and their outputs to
      # the shape too, so each of those has a case as well.
      got[:batch_norm_output] = refusal do
        gamma = Cumo::SFloat.new(4).fill(1.0)
        y = Cumo::SFloat.new(8, 4)
        trap_reshape(y) { reshape!(y, 4, 8) }
        Cumo::SFloat.new(8, 4).seq(1).batch_norm(gamma, Cumo::SFloat.new(4).fill(0.0), y: y)
      end
      want[:batch_norm_output] = moved % "y"

      got[:fixed_batch_norm_output] = refusal do
        gamma = Cumo::SFloat.new(4).fill(1.0)
        y = Cumo::SFloat.new(8, 4)
        trap_reshape(y) { reshape!(y, 4, 8) }
        Cumo::SFloat.new(8, 4).seq(1).fixed_batch_norm(
          gamma, Cumo::SFloat.new(4).fill(0.0), Cumo::SFloat.new(4).fill(0.0),
          Cumo::SFloat.new(4).fill(1.0), y: y
        )
      end
      want[:fixed_batch_norm_output] = moved % "y"

      got[:batch_norm_backward_gx] = refusal do
        gamma = Cumo::SFloat.new(4).fill(1.0)
        gx = Cumo::SFloat.new(8, 4)
        trap_reshape(gx) { reshape!(gx, 4, 8) }
        Cumo::SFloat.new(8, 4).seq(1).batch_norm_backward(gamma, Cumo::SFloat.new(8, 4).fill(1.0), gx: gx)
      end
      want[:batch_norm_backward_gx] = moved % "gx"

      got[:batch_norm_backward_gy] = refusal do
        gamma = Cumo::SFloat.new(4).fill(1.0)
        gy = Cumo::SFloat.new(8, 4).fill(1.0)
        gx = Cumo::SFloat.new(8, 4)
        trap_reshape(gx) { reshape!(gy, 4, 8) }
        Cumo::SFloat.new(8, 4).seq(1).batch_norm_backward(gamma, gy, gx: gx)
      end
      want[:batch_norm_backward_gy] = moved % "gy"

      got[:batch_norm_backward_ggamma] = refusal do
        gamma = Cumo::SFloat.new(4).fill(1.0)
        ggamma = Cumo::SFloat.new(4)
        gx = Cumo::SFloat.new(8, 4)
        trap_reshape(gx) { reshape!(ggamma, 2, 2) }
        Cumo::SFloat.new(8, 4).seq(1).batch_norm_backward(
          gamma, Cumo::SFloat.new(8, 4).fill(1.0), gx: gx, ggamma: ggamma, gbeta: Cumo::SFloat.new(4)
        )
      end
      want[:batch_norm_backward_ggamma] = moved % "ggamma"

      got[:batch_norm_backward_gbeta] = refusal do
        gamma = Cumo::SFloat.new(4).fill(1.0)
        gbeta = Cumo::SFloat.new(4)
        gx = Cumo::SFloat.new(8, 4)
        trap_reshape(gx) { reshape!(gbeta, 2, 2) }
        Cumo::SFloat.new(8, 4).seq(1).batch_norm_backward(
          gamma, Cumo::SFloat.new(8, 4).fill(1.0), gx: gx, ggamma: Cumo::SFloat.new(4), gbeta: gbeta
        )
      end
      want[:batch_norm_backward_gbeta] = moved % "gbeta"

      # The stride is converted with to_int, which is Ruby and runs before the
      # output is even created, so the shapes have to be taken before that too.
      got[:stride_conversion] = refusal do
        test_case = self
        w = Cumo::SFloat.new(1, 1, 1, 1).fill(1.0)
        x = Cumo::SFloat.new(1, 1, 4, 4).seq(1)
        stride = Object.new
        stride.define_singleton_method(:to_int) do
          unless @done
            @done = true
            test_case.reshape!(x, 1, 1, 2, 8)
          end
          1
        end
        x.conv(w, stride: [stride, 1])
      end
      want[:stride_conversion] = moved % "x"

      assert_equal(want, got)
    end
  end

  sub_test_case "Ractor" do
    test "two Ractors searching algorithms for new shapes at once share the cache" do
      assert_equal("true", run_child(CONCURRENT_CONV_SCRIPT, timeout: 120).lines.last)
    end
  end
end
