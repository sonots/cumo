# frozen_string_literal: true

require_relative "user_kernel"

module Cumo::CUDA
  # A kernel that maps every element, reduces the mapped values along the
  # given axes and maps the result, the way CuPy's ReductionKernel does.
  #
  #   l2norm = Cumo::CUDA::ReductionKernel.new(
  #     "T x", "T y", "x * x", "a + b", "y = sqrt(a)", "0", "l2norm")
  #   l2norm.call(x, axis: 1)
  #
  # The map expression sees the inputs by name, the reduce expression sees
  # the two values a and b, and the post expression sees the reduced value a
  # and writes the output. The identity starts every reduction. An input given
  # as a number is seen by name in all of them.
  class ReductionKernel
    include UserKernel

    BLOCK = 512
    MAX_GRID = 65_535
    # A second pass is worth it once this many blocks would otherwise be
    # idle, and each chunk keeps this many elements per thread.
    WANT_BLOCKS = 256
    MIN_PER_THREAD = 16
    OPERANDS = %w[a b].freeze
    DTYPE_OF_CTYPE = CTYPE.invert.freeze
    private_constant :BLOCK, :MAX_GRID, :WANT_BLOCKS, :MIN_PER_THREAD, :OPERANDS, :DTYPE_OF_CTYPE

    attr_reader :name

    # Defines a reduction from its parameters and the expressions the class
    # describes. Nothing is compiled here. A call that launches the kernel
    # compiles it for its argument types and dimensions when no earlier call
    # has, and a long reduction also compiles a second kernel for its last
    # pass. A mistake in the CUDA C raises CompileError at the first call that
    # compiles it.
    # @param in_params [String] the inputs, separated by commas, each a type
    #   and a name. None may be raw.
    # @param out_params [String] at least one output, written the same way
    # @param map_expr [String] maps the inputs of one element
    # @param reduce_expr [String] combines the two values a and b
    # @param post_map_expr [String] writes the outputs from the reduced value a
    # @param identity [String, Integer, Float] the value every reduction starts
    #   from, as CUDA C or a Ruby number. An infinity or a NaN works as a Float.
    # @param name [String] the kernel name, a C identifier
    # @param preamble [String] CUDA C placed before the kernel
    # @param reduce_type [String, nil] the type of a and b: a type letter of the
    #   parameters, the C type of a Cumo dtype, or a dtype name such as
    #   float32. nil takes the type of the first output.
    # @raise [ArgumentError] when the name or a parameter cannot be read, a
    #   parameter is raw or named a or b, there is no output, or reduce_type
    #   is none of the above
    def initialize(in_params, out_params, map_expr, reduce_expr, post_map_expr, identity, name,
                   preamble: "", reduce_type: nil)
      check_name(name)
      @in_params = parse_params(in_params)
      @out_params = parse_params(out_params)
      if (raw = (@in_params + @out_params).find(&:raw))
        raise ArgumentError, "#{raw.name} is raw, and a reduction indexes every argument itself"
      end
      raise ArgumentError, "a reduction needs an output" if @out_params.empty?
      if (taken = (@in_params + @out_params).find { |p| OPERANDS.include?(p.name) })
        raise ArgumentError, "#{taken.name} is what the reduce expression calls its operands"
      end
      @map_expr = map_expr
      @reduce_expr = reduce_expr
      @post_map_expr = post_map_expr
      @identity = identity_source(identity)
      @name = name
      @preamble = preamble
      @reduce_type = check_reduce_type(reduce_type)
      @functions = {}
      @finals = {}
    end

    # Reduces along axis:, every axis when it is nil, and returns the output
    # or the outputs as an Array. keepdims: keeps the reduced axes as length
    # one. Outputs may be given after the inputs.
    def call(*args, axis: nil, keepdims: false)
      ins, outs = split_args(args, @in_params, @out_params)
      types = resolve_types(@in_params, ins, @out_params, outs)
      arrays = ins.select { |a| a.is_a?(Cumo::NArray) }
      raise ArgumentError, "a reduction needs an NArray to reduce" if arrays.empty?
      in_shape = broadcast_shapes(arrays.map(&:shape))
      axes = normalize_axes(axis, in_shape.size)
      kept = (0...in_shape.size).to_a - axes
      out_shape = kept.map { |d| in_shape[d] }
      full_shape = in_shape.each_with_index.map { |s, d| axes.include?(d) ? 1 : s }
      want = keepdims ? full_shape : out_shape

      outs = @out_params.each_with_index.map { |p, k| outs[k] || types[p.type].new(*want) }
      check_outputs(outs, @out_params, want)

      out_size = out_shape.inject(1, :*)
      red_size = axes.map { |d| in_shape[d] }.inject(1, :*)
      launch(ins, outs, types, in_shape, axes + kept, kept, out_size, red_size) if out_size > 0
      @out_params.size == 1 ? outs[0] : outs
    end

    private

    # NVRTC has no INFINITY or NAN without a header, so they go as bits.
    def identity_source(identity)
      return "__longlong_as_double(0x7ff0000000000000LL)" if identity == Float::INFINITY
      return "-__longlong_as_double(0x7ff0000000000000LL)" if identity == -Float::INFINITY
      return "__longlong_as_double(0x7ff8000000000000LL)" if identity.is_a?(Float) && identity.nan?
      identity.to_s
    end

    # A 16-bit float takes the identity through a float: before CUDA 12.2 and
    # below compute capability 8.0, __nv_bfloat16 has no constructor that an
    # integer picks without ambiguity. Any other type takes it as it is, which
    # keeps an integer identity past what a float holds exact.
    def identity_of(reduce_type, types)
      ctype = types.key?(reduce_type) ? CTYPE[types[reduce_type]] : reduce_type
      HEADERS.key?(ctype) ? "_type_reduce((float)(#{@identity}))" : "_type_reduce(#{@identity})"
    end

    # A letter of the parameters, a C type of the table or a Cumo type name.
    def check_reduce_type(t)
      return nil if t.nil?
      return t if t.size == 1 && (@in_params + @out_params).any? { |p| p.type == t }
      return t if CTYPE.value?(t)
      return TYPES[t][1] if TYPES.key?(t)
      raise ArgumentError, "reduce_type #{t.inspect} is not a type of the parameters, a C type or one of #{TYPES.keys.join(', ')}"
    end

    def normalize_axes(axis, ndim)
      return (0...ndim).to_a if axis.nil?
      list = axis.is_a?(Array) ? axis : [axis]
      axes = list.map do |a|
        raise TypeError, "axis: takes Integers, got #{a.inspect}" unless a.is_a?(Integer)
        d = a < 0 ? a + ndim : a
        raise ArgumentError, "axis #{a} is out of range for #{ndim} dimensions" unless (0...ndim).cover?(d)
        d
      end
      raise ArgumentError, "axis: names #{axis.inspect}, and an axis can be reduced once" if axes.uniq.size != axes.size
      axes.sort
    end

    def launch(ins, outs, types, in_shape, order, kept, out_size, red_size)
      params = @in_params + @out_params
      arrays = ins + outs
      layouts = ins.map { |a| a.is_a?(Cumo::NArray) ? input_layout(a, in_shape, outs, false) : nil }
      kinds = arrays.map { |a| a.is_a?(Cumo::NArray) ? :array : :scalar }
      walked = ins.each_index.select { |k| layouts[k] }
      cshape, cstrides = collapse(order.map { |d| in_shape[d] }, walked.map { |k| order.map { |d| layouts[k][1][d] } })
      stride_of = walked.zip(cstrides).to_h
      nd = cshape.size
      key = [current_device, params.map { |p| CTYPE[types[p.type]] }, kinds, nd]
      fn = (@functions[key] ||= compile(source(types, kinds, nd)))

      contiguous = walked.map { |k| contiguous_outputs(layouts[k][1], in_shape, kept) }.max
      block_stride = block_stride_for(red_size, contiguous)
      per_output = BLOCK / block_stride
      blocks = (out_size + block_stride - 1) / block_stride
      chunks = 1
      partial_dtype = reduce_dtype(types)
      if blocks < WANT_BLOCKS && partial_dtype
        chunks = [(WANT_BLOCKS + blocks - 1) / blocks, red_size / (per_output * MIN_PER_THREAD), MAX_GRID].min
        chunks = 1 if chunks < 2
      end
      partials = chunks > 1 ? partial_dtype.new(out_size * chunks) : nil
      args = []
      scalars = []
      @in_params.zip(arrays, layouts).each_with_index do |(p, a, l), k|
        if a.is_a?(Cumo::NArray)
          args << l[0]
          args << stride_of[k].pack("q*") if nd > 0
        else
          packed = pack_scalar(a, types[p.type], p.name)
          args << packed
          scalars << packed
        end
      end
      arrays[@in_params.size..].each { |a| args << a }
      args << (partials || [0].pack("q"))
      args << cshape.pack("q*") if nd > 0
      args << [out_size * red_size].pack("q")
      args << [out_size].pack("q")
      args << [block_stride].pack("l")
      fn.launch(args, grid: [[blocks, MAX_GRID].min, chunks], block: BLOCK)
      return if partials.nil?

      final = (@finals[key[0, 3]] ||= compile_final(types, kinds))
      final.launch([partials] + scalars + arrays[@in_params.size..] + [[out_size].pack("q"), [chunks].pack("l")],
                   grid: [(out_size + BLOCK - 1) / BLOCK, MAX_GRID].min, block: BLOCK)
    end

    # The dtype the partial sums of a second pass are kept in, or nil when
    # reduce_type names something no NArray holds.
    def reduce_dtype(types)
      return types[@out_params[0].type] if @reduce_type.nil?
      return types[@reduce_type] if @reduce_type.size == 1 && types.key?(@reduce_type)
      DTYPE_OF_CTYPE[@reduce_type]
    end

    # Outputs that lie end to end in the input, from the last kept axis.
    def contiguous_outputs(st, in_shape, kept)
      run = 1
      kept.reverse_each do |d|
        next if in_shape[d] == 1
        break unless st[d] == run
        run *= in_shape[d]
      end
      run
    end

    # Outputs per block: a warp reads up to 32 neighbouring outputs at one
    # reduced index, so their reads share a transaction.
    def block_stride_for(red_size, contiguous)
      by_layout = 1 << ([contiguous, 32].min.bit_length - 1)
      [BLOCK / [next_pow2(red_size), BLOCK].min, by_layout].max
    end

    def next_pow2(n)
      p = 1
      p *= 2 while p < n
      p
    end

    def source(types, kinds, nd)
      params = @in_params + @out_params
      placeholders = params.filter_map { |p| p.type unless TYPES.key?(p.type) }
      placeholders.uniq!
      reduce_type = @reduce_type || CTYPE[types[@out_params[0].type]]
      decl = []
      read = []
      @in_params.zip(kinds).each do |p, kind|
        ctype = CTYPE[types[p.type]]
        if kind == :scalar
          decl << "const #{ctype} #{p.name}"
        else
          decl << "const #{ctype}* _raw_#{p.name}"
          decl << "_Dims _st_#{p.name}" if nd > 0
          offset = nd > 0 ? (0...nd).map { |d| "_idx[#{d}] * _st_#{p.name}.v[#{d}]" }.join(" + ") : "0"
          read << "const #{ctype} #{p.name} = _raw_#{p.name}[#{offset}];"
        end
      end
      write = @out_params.map do |p|
        ctype = CTYPE[types[p.type]]
        decl << "#{ctype}* _raw_#{p.name}"
        "#{ctype}& #{p.name} = _raw_#{p.name}[_i];"
      end
      decl << "_type_reduce* _partials"
      decl << "_Dims _shape" if nd > 0
      decl << "long long _in_size"
      decl << "long long _out_size"
      decl << "int _block_stride"
      index = nd > 0 ? <<~CUDA : ""
        long long _idx[#{nd}];
        { long long _r = _j; for (int _d = #{nd} - 1; _d >= 0; _d--) { _idx[_d] = _r % _shape.v[_d]; _r /= _shape.v[_d]; } }
      CUDA
      <<~CUDA
        #{headers(params.map { |p| CTYPE[types[p.type]] } + [reduce_type])}
        #{placeholders.map { |t| "typedef #{CTYPE[types[t]]} #{t};" }.join("\n")}
        #{nd > 0 ? "struct _Dims { long long v[#{nd}]; };" : ""}
        #{@preamble}
        typedef #{reduce_type} _type_reduce;
        #define REDUCE(a, b) (#{@reduce_expr})
        extern "C" __global__ void #{@name}(#{decl.join(', ')}) {
          __shared__ _type_reduce _sdata[#{BLOCK}];
          const unsigned int _tid = threadIdx.x;
          const long long _j_offset = (long long)(_tid / _block_stride + blockIdx.y * (#{BLOCK} / _block_stride)) * _out_size;
          const long long _j_stride = (long long)(#{BLOCK} / _block_stride) * gridDim.y * _out_size;
          for (long long _i_base = (long long)blockIdx.x * _block_stride; _i_base < _out_size; _i_base += (long long)gridDim.x * _block_stride) {
            _type_reduce _s = #{identity_of(reduce_type, types)};
            const long long _i = _i_base + (_tid % _block_stride);
            #pragma unroll 1
            for (long long _j = _i + _j_offset; _j < _in_size; _j += _j_stride) {
              #{index}
              #{read.join("\n      ")}
              _type_reduce _a = static_cast<_type_reduce>(#{@map_expr});
              _s = REDUCE(_s, _a);
            }
            _sdata[_tid] = _s;
            __syncthreads();
            for (unsigned int _block = #{BLOCK} / 2; _block >= (unsigned int)_block_stride; _block >>= 1) {
              if (_tid < _block) {
                _type_reduce _a = _sdata[_tid], _b = _sdata[_tid + _block];
                _sdata[_tid] = REDUCE(_a, _b);
              }
              __syncthreads();
            }
            if (_tid < (unsigned int)_block_stride && _i < _out_size) {
              if (_partials) {
                _partials[_i * gridDim.y + blockIdx.y] = _sdata[_tid];
              } else {
                const _type_reduce a = _sdata[_tid];
                #{write.join("\n      ")}
                #{@post_map_expr};
              }
            }
            __syncthreads();
          }
        }
      CUDA
    end

    def compile_final(types, kinds)
      compile(final_source(types, kinds), "#{@name}_final")
    end

    # The second pass folds the chunks of every output and applies the post
    # expression, one thread per output.
    def final_source(types, kinds)
      placeholders = (@in_params + @out_params).filter_map { |p| p.type unless TYPES.key?(p.type) }
      placeholders.uniq!
      reduce_type = @reduce_type || CTYPE[types[@out_params[0].type]]
      decl = ["const _type_reduce* _partials"]
      @in_params.zip(kinds).each { |p, kind| decl << "const #{CTYPE[types[p.type]]} #{p.name}" if kind == :scalar }
      write = @out_params.map do |p|
        ctype = CTYPE[types[p.type]]
        decl << "#{ctype}* _raw_#{p.name}"
        "#{ctype}& #{p.name} = _raw_#{p.name}[_i];"
      end
      decl << "long long _out_size"
      decl << "int _chunks"
      <<~CUDA
        #{headers((@in_params + @out_params).map { |p| CTYPE[types[p.type]] } + [reduce_type])}
        #{placeholders.map { |t| "typedef #{CTYPE[types[t]]} #{t};" }.join("\n")}
        #{@preamble}
        typedef #{reduce_type} _type_reduce;
        #define REDUCE(a, b) (#{@reduce_expr})
        extern "C" __global__ void #{@name}_final(#{decl.join(', ')}) {
          for (long long _i = blockIdx.x * #{BLOCK} + threadIdx.x; _i < _out_size; _i += gridDim.x * #{BLOCK}) {
            _type_reduce _s = #{identity_of(reduce_type, types)};
            for (int _c = 0; _c < _chunks; _c++) {
              _type_reduce _b = _partials[_i * _chunks + _c];
              _s = REDUCE(_s, _b);
            }
            const _type_reduce a = _s;
            #{write.join("\n      ")}
            #{@post_map_expr};
          }
        }
      CUDA
    end
  end
end
