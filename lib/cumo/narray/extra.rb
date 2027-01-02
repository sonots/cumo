# frozen_string_literal: true

require_relative '../version'

module Cumo
  class NArray
    # The version of Cumo, the same as Cumo::VERSION.
    VERSION = Cumo::VERSION

    # Copies a host buffer into this array. A Cumo::CUDA::PinnedMemory is
    # copied asynchronously on the current stream, or on stream:, and a
    # String of bytes synchronously. An array with no memory yet is given it
    # here, and stream: then waits for the current stream first.
    def set(src, stream: nil)
      case src
      when Cumo::CUDA::PinnedMemory
        src.copy(self, :to_narray, stream)
      when String
        raise ArgumentError, "a String is copied synchronously, so it takes no stream:" unless stream.nil?
        store_binary(src)
      else
        raise TypeError, "set takes a Cumo::CUDA::PinnedMemory or a String, got a #{src.class}"
      end
      self
    end

    # Copies this array to the host. Into a Cumo::CUDA::PinnedMemory it is
    # asynchronous on the current stream, or on stream:, and returns the
    # buffer; with nothing to copy into it returns the bytes as a String, which
    # Cumo::RObject has no to_binary for.
    def get(out = nil, stream: nil)
      case out
      when nil
        raise ArgumentError, "a String is copied synchronously, so it takes no stream:" unless stream.nil?
        to_binary
      when Cumo::CUDA::PinnedMemory
        out.copy(self, :to_pinned, stream)
      else
        raise TypeError, "get takes a Cumo::CUDA::PinnedMemory or nothing, got a #{out.class}"
      end
    end

    # Returns an unallocated array of the same class and shape as self.
    def new_narray
      self.class.new(*shape)
    end

    # Return an array of zeros with the same shape and type as self.
    def new_zeros
      self.class.zeros(*shape)
    end

    # Return an array of ones with the same shape and type as self.
    def new_ones
      self.class.ones(*shape)
    end

    # Return an array filled with value with the same shape and type as self.
    def new_fill(value)
      self.class.new(*shape).fill(value)
    end

    # Returns each element converted from radians to degrees. An integer class gives a Cumo::DFloat.
    def rad2deg
      self * (180 / Math::PI)
    end

    # Returns each element converted from degrees to radians. An integer class gives a Cumo::DFloat.
    def deg2rad
      self * (Math::PI / 180)
    end

    # Flip each row in the left/right direction.
    # Same as `a[true, (-1..0).step(-1), false]`.
    def fliplr
      reverse(1)
    end

    # Flip each column in the up/down direction.
    # Same as `a[(-1..0).step(-1), false]`.
    def flipud
      reverse(0)
    end

    # Returns a view of self turned 90 degrees counterclockwise k times in the plane of the two axes. A negative k turns clockwise.
    # @example
    #   a = Cumo::Int32.new(2,2).seq
    #   # => Cumo::Int32#shape=[2,2]
    #   # [[0, 1],
    #   #  [2, 3]]
    #
    #   a.rot90
    #   # => Cumo::Int32(view)#shape=[2,2]
    #   # [[1, 3],
    #   #  [0, 2]]
    #
    #   a.rot90(2)
    #   # => Cumo::Int32(view)#shape=[2,2]
    #   # [[3, 2],
    #   #  [1, 0]]
    #
    #   a.rot90(3)
    #   # => Cumo::Int32(view)#shape=[2,2]
    #   # [[2, 0],
    #   #  [3, 1]]
    def rot90(k=1, axes=[0, 1])
      case k % 4
      when 0
        view
      when 1
        swapaxes(*axes).reverse(axes[0])
      when 2
        reverse(*axes)
      when 3
        swapaxes(*axes).reverse(axes[1])
      end
    end

    # Converts an array of one element to an Integer.
    # @return [Integer]
    # @raise [TypeError] unless self has exactly one element.
    def to_i
      if size == 1
        aref_cpu(0).to_i
      else
        # convert to Int?
        raise TypeError, "can't convert #{self.class} into Integer"
      end
    end

    # Converts an array of one element to a Float.
    # @return [Float]
    # @raise [TypeError] unless self has exactly one element.
    def to_f
      if size == 1
        aref_cpu(0).to_f
      else
        # convert to DFloat?
        raise TypeError, "can't convert #{self.class} into Float"
      end
    end

    # Converts an array of one element to a Complex.
    # @return [Complex]
    # @raise [TypeError] unless self has exactly one element.
    def to_c
      if size == 1
        Complex(aref_cpu(0))
      else
        # convert to DComplex?
        raise TypeError, "can't convert #{self.class} into Complex"
      end
    end

    # Convert the argument to an narray if not an narray.
    def self.cast(a)
      case a
      when NArray
        a
      when Array,Numeric
        type_to_cast(a).cast(a)
      else
        if a.respond_to?(:to_a)
          a = a.to_a
          type_to_cast(a).cast(a)
        else
          raise TypeError,"invalid type for NArray"
        end
      end
    end

    def self.type_to_cast(a)
      NArray.array_type(a) || raise(TypeError, "no type of NArray fits an Array of nils")
    end
    private_class_method :type_to_cast

    # Converts a to an NArray. An NArray is returned as it is, except that a
    # 0-dimensional one becomes a 1-dimensional view. A number or a Range
    # becomes the 1-dimensional array that self[a] makes. The Range needs
    # finite ends that convert to Float. Anything else is cast, and a
    # 0-dimensional result becomes 1-dimensional as well.
    def self.asarray(a)
      case a
      when NArray
        (a.ndim == 0) ? a[:new] : a
      when Numeric, Range
        self[a]
      else
        asarray(cast(a))
      end
    end

    NUMO_TYPE_NAMES = %w[Bit Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 SFloat DFloat SComplex DComplex].freeze
    private_constant :NUMO_TYPE_NAMES

    # Copies a Numo::NArray to the GPU as the Cumo type of the same name.
    # @param a [Numo::NArray]
    # @return [Cumo::NArray]
    def self.from_numo(a)
      type = NUMO_TYPE_NAMES.find { |n| a.is_a?(Numo.const_get(n)) } if defined?(Numo::NArray)
      klass = Cumo.const_get(type) if type
      raise TypeError, "can't convert #{a.class} into #{self}" unless klass && klass <= self
      return klass.new(*a.shape) if a.empty?

      host = type == "Bit" ? a.dup : a.to_host
      klass.from_binary(host.to_binary, a.shape)
    end

    # Copies a Cumo::NArray to the host as the Numo type of the same name.
    # @param a [Cumo::NArray]
    # @return [Numo::NArray]
    def self.to_numo(a)
      type = NUMO_TYPE_NAMES.find { |n| a.is_a?(Cumo.const_get(n)) }
      raise TypeError, "can't convert #{a.class} into #{name.sub('Cumo', 'Numo')}" unless type && a.is_a?(self)

      require "numo/narray"
      Numo.const_get(type).from_binary(a.to_host.to_binary, a.shape)
    end

    # Returns an array parsed from a string written like a MATLAB matrix.
    # Whitespace separates the elements of a row, a newline or a semicolon separates the rows, and a blank line separates the planes. split1d, split2d and split3d change those separators.
    # Cumo::NArray.parse picks the class from the values, and a class such as Cumo::DFloat.parse converts to itself. A single row still gives a 2-dimensional array.
    # @example
    #   a = Cumo::DFloat.parse %[
    #    2 -3 5
    #    4 9 7
    #    2 -1 6
    #   ]
    #   # => Cumo::DFloat#shape=[3,3]
    #   # [[2, -3, 5],
    #   #  [4, 9, 7],
    #   #  [2, -1, 6]]
    # @example
    #   a = Cumo::NArray.parse('true false nil')
    #   # => Cumo::Bit#shape=[1,3]
    #   # [[1, 0, 0]]

    def self.parse(str, split1d:/\s+/, split2d:/;?$|;/,
                   split3d:/\s*\n(\s*\n)+/m)
      a = []
      str.split(split3d).each do |block|
        b = []
        #print "b"; p block
        block.split(split2d).each do |line|
          #p line
          line.strip!
          if !line.empty?
            c = []
            line.split(split1d).each do |item|
              item = item.strip
              c << parse_token(item) if !item.empty?
            end
            b << c if !c.empty?
          end
        end
        a << b if !b.empty?
      end
      if a.size == 1
        self.cast(a[0])
      else
        self.cast(a)
      end
    end

    # Convert one token of {parse} input into a value.
    #
    # Only the literals that describe an element are accepted: integer, float
    # and complex numbers, and +true+, +false+ and +nil+, which {cast} turns
    # into a {Cumo::Bit}. Anything else -- an expression, a method call, a bare
    # word -- raises ArgumentError, so text handed to {parse} is never executed
    # as Ruby code.
    #
    # @param item [String] one whitespace-delimited token, already stripped
    # @return [Integer, Float, Complex, true, false, nil] the parsed value
    # @raise [ArgumentError] if the token is not one of those literals
    def self.parse_token(item)
      case item
      when 'true' then return true
      when 'false' then return false
      when 'nil' then return nil
      end

      v = Integer(item, exception: false)
      return v if v

      v = Float(item, exception: false)
      return v if v

      if item.end_with?('i')
        begin
          return Complex(item)
        rescue ArgumentError, TypeError
          nil
        end
      end

      raise ArgumentError, "invalid literal: #{item.inspect}"
    end
    private_class_method :parse_token


    # Yields a view of each slice of self along axis, the first one by default, and returns self. With no block it returns an Enumerator.
    # A 1-dimensional self yields 0-dimensional views, which compatible_mode turns into Ruby numbers.
    # @example
    #   > a = Cumo::DFloat.new(2,2,2).seq
    #   > p a
    #   Cumo::DFloat#shape=[2,2,2]
    #   [[[0, 1],
    #     [2, 3]],
    #    [[4, 5],
    #     [6, 7]]]
    #
    #   > a.each_over_axis{|i| p i}
    #   Cumo::DFloat(view)#shape=[2,2]
    #   [[0, 1],
    #    [2, 3]]
    #   Cumo::DFloat(view)#shape=[2,2]
    #   [[4, 5],
    #    [6, 7]]
    #
    #   > a.each_over_axis(1){|i| p i}
    #   Cumo::DFloat(view)#shape=[2,2]
    #   [[0, 1],
    #    [4, 5]]
    #   Cumo::DFloat(view)#shape=[2,2]
    #   [[2, 3],
    #    [6, 7]]

    def each_over_axis(axis=0)
      unless block_given?
        return to_enum(:each_over_axis, axis)
      end
      if ndim == 0
        if axis != 0
          raise ArgumentError, "axis=#{axis} is invalid"
        end
        niter = 1
      else
        axis = check_axis(axis)
        niter = shape[axis]
      end
      idx = [true] * ndim
      niter.times do |i|
        idx[axis] = i
        yield(self[*idx])
      end
      self
    end


    # Returns self followed by other, leaving self as it is. With no axis, both are flattened first.
    # With an axis, other has to have as many axes as self, or Cumo::NArray::DimensionError is raised. They are joined along that axis, and the lengths outside it have to agree.
    # @example
    #   a = Cumo::DFloat[1, 2, 3]
    #   a.append([[4, 5, 6], [7, 8, 9]])
    #   # => Cumo::DFloat#shape=[9]
    #   # [1, 2, 3, 4, 5, 6, 7, 8, 9]
    #
    #   a = Cumo::DFloat[[1, 2, 3]]
    #   a.append([[4, 5, 6], [7, 8, 9]],axis:0)
    #   # => Cumo::DFloat#shape=[3,3]
    #   # [[1, 2, 3],
    #   #  [4, 5, 6],
    #   #  [7, 8, 9]]
    #
    #   a = Cumo::DFloat[[1, 2, 3], [4, 5, 6]]
    #   a.append([7, 8, 9], axis:0)
    #   # in `append': dimension mismatch (Cumo::NArray::DimensionError)

    def append(other, axis:nil)
      other = self.class.cast(other)
      if axis
        if ndim != other.ndim
          raise DimensionError, "dimension mismatch"
        end
        return concatenate(other, axis:axis)
      else
        a = self.class.zeros(size + other.size)
        a[0...size] = self[true]
        a[size..-1] = other[true]
        return a
      end
    end

    # Return a new array with sub-arrays along an axis deleted.
    # If axis is not given, indice is applied to the flattened array.
    #
    # @example
    #   a = Cumo::DFloat[[1,2,3,4], [5,6,7,8], [9,10,11,12]]
    #   a.delete(1,0)
    #   # => Cumo::DFloat#shape=[2,4]
    #   # [[1, 2, 3, 4],
    #   #  [9, 10, 11, 12]]
    #
    #   a.delete((0..-1).step(2),1)
    #   # => Cumo::DFloat#shape=[3,2]
    #   # [[2, 4],
    #   #  [6, 8],
    #   #  [10, 12]]
    #
    #   a.delete([1,3,5])
    #   # => Cumo::DFloat#shape=[9]
    #   # [1, 3, 5, 7, 8, 9, 10, 11, 12]

    def delete(indice, axis=nil)
      raise ArgumentError, "axis=#{axis} is invalid" if axis && !shape[axis]
      gone = consecutive_positions(indice, axis ? shape[axis] : size)
      return replace_positions(gone, nil, axis) if gone

      if axis
        bit = Bit.ones(shape[axis])
        bit[indice] = 0
        idx = [true] * ndim
        idx[axis] = bit.where
        return self[*idx].copy
      else
        bit = Bit.ones(size)
        bit[indice] = 0
        return self[bit.where].copy
      end
    end

    # Insert values along the axis before the indices.
    # A negative index counts from the end as in Array#insert, so -1 is the place after the last element.
    # @example
    #   a = Cumo::DFloat[[1, 2], [3, 4]]
    #   a = Cumo::Int32[[1, 1], [2, 2], [3, 3]]
    #
    #   a.insert(1,5)
    #   # => Cumo::Int32#shape=[7]
    #   # [1, 5, 1, 2, 2, 3, 3]
    #
    #   a.insert(1, 5, axis:1)
    #   # => Cumo::Int32#shape=[3,3]
    #   # [[1, 5, 1],
    #   #  [2, 5, 2],
    #   #  [3, 5, 3]]
    #
    #   a.insert([1], [[11],[12],[13]], axis:1)
    #   # => Cumo::Int32#shape=[3,3]
    #   # [[1, 11, 1],
    #   #  [2, 12, 2],
    #   #  [3, 13, 3]]
    #
    #   a.insert(1, [11, 12, 13], axis:1)
    #   # => Cumo::Int32#shape=[3,3]
    #   # [[1, 11, 1],
    #   #  [2, 12, 2],
    #   #  [3, 13, 3]]
    #
    #   a.insert([1], [11, 12, 13], axis:1)
    #   # => Cumo::Int32#shape=[3,5]
    #   # [[1, 11, 12, 13, 1],
    #   #  [2, 11, 12, 13, 2],
    #   #  [3, 11, 12, 13, 3]]
    #
    #   b = a.flatten
    #   # => Cumo::Int32(view)#shape=[6]
    #   # [1, 1, 2, 2, 3, 3]
    #
    #   b.insert(2,[15,16])
    #   # => Cumo::Int32#shape=[8]
    #   # [1, 1, 15, 16, 2, 2, 3, 3]
    #
    #   b.insert([2,2],[15,16])
    #   # => Cumo::Int32#shape=[8]
    #   # [1, 1, 15, 16, 2, 2, 3, 3]
    #
    #   b.insert([2,1],[15,16])
    #   # => Cumo::Int32#shape=[8]
    #   # [1, 16, 1, 15, 2, 2, 3, 3]
    #
    #   b.insert([2,0,1],[15,16,17])
    #   # => Cumo::Int32#shape=[9]
    #   # [16, 1, 17, 1, 15, 2, 2, 3, 3]
    #
    #   b.insert(-1,[15,16])
    #   # => Cumo::Int32#shape=[8]
    #   # [1, 1, 2, 2, 3, 3, 15, 16]
    #
    #   b.insert(2..3, [15, 16])
    #   # => Cumo::Int32#shape=[8]
    #   # [1, 1, 15, 2, 16, 2, 3, 3]
    #
    #   b.insert(2, [7.13, 0.5])
    #   # => Cumo::Int32#shape=[8]
    #   # [1, 1, 7, 0, 2, 2, 3, 3]
    #
    #   x = Cumo::DFloat.new(2,4).seq
    #   # => Cumo::DFloat#shape=[2,4]
    #   # [[0, 1, 2, 3],
    #   #  [4, 5, 6, 7]]
    #
    #   x.insert([1,3],999,axis:1)
    #   # => Cumo::DFloat#shape=[2,6]
    #   # [[0, 999, 1, 2, 999, 3],
    #   #  [4, 999, 5, 6, 999, 7]]

    def insert(indice, values, axis:nil)
      raise ArgumentError, "axis=#{axis} is invalid" if axis && !shape[axis]
      # Reading the 0-dimensional array that asarray answers waits for the GPU.
      values = self.class.new(1).store(values) if values.is_a?(Numeric)
      if axis
        values = self.class.asarray(values)
        nd = values.ndim
        raise DimensionError, "dimension mismatch" if nd > ndim
        midx = [:new] * (ndim - nd) + [true] * nd
        # values has no axis for a single position, so a spare :new goes there.
        midx.insert(axis, midx.shift) if indice.is_a?(Numeric)
        values = values[*midx]
      else
        values = self.class.asarray(values).flatten
      end
      len = axis ? shape[axis] : size
      if indice.is_a?(Integer) && indice.between?(-len - 1, len)
        pos = indice % (len + 1)
        return replace_positions(pos...pos, values, axis)
      end
      idx = insert_positions(Int64.asarray(indice), len, values)
      nidx = idx.size
      if nidx == 1
        nidx = values.shape[axis || 0]
        idx = idx + Int64.new(nidx).seq
      else
        shift = Int64.zeros(nidx)
        shift[idx.sort_index] = Int64.new(nidx).seq
        idx += shift
      end
      if axis
        bit = Bit.ones(shape[axis] + nidx)
        bit[idx] = 0
        new_shape = shape
        new_shape[axis] += nidx
        a = self.class.zeros(new_shape)
        # The store below leaves the zeros where it stretches length 0 over 1.
        raise ShapeError, "cannot insert an empty array" if values.empty? && a.size > size
        mdidx = [true] * ndim
        mdidx[axis] = bit.where
        a[*mdidx] = self
        mdidx[axis] = idx
        a[*mdidx] = values
      else
        bit = Bit.ones(size + nidx)
        bit[idx] = 0
        a = self.class.zeros(size + nidx)
        a[bit.where] = self.flatten
        a[idx] = values
      end
      return a
    end

    class << self
    # Joins arrays along axis.
    # Cumo::NArray.concatenate picks the class by the same promotion as arithmetic, and a class such as Cumo::DFloat.concatenate converts them to itself.
    # An array with fewer axes gets leading axes of length 1 first. The lengths outside axis then have to agree, or Cumo::NArray::ShapeError is raised.
    # @param arrays [Array<Cumo::NArray, Numeric, Array>] the arrays to join.
    # @param axis [Integer] the axis to join along. A negative one counts from the last.
    # @return [Cumo::NArray]
    # @example
    #   a = Cumo::DFloat[[1, 2], [3, 4]]
    #   # => Cumo::DFloat#shape=[2,2]
    #   # [[1, 2],
    #   #  [3, 4]]
    #
    #   b = Cumo::DFloat[[5, 6]]
    #   # => Cumo::DFloat#shape=[1,2]
    #   # [[5, 6]]
    #
    #   Cumo::NArray.concatenate([a,b],axis:0)
    #   # => Cumo::DFloat#shape=[3,2]
    #   # [[1, 2],
    #   #  [3, 4],
    #   #  [5, 6]]
    #
    #   Cumo::NArray.concatenate([a,b.transpose], axis:1)
    #   # => Cumo::DFloat#shape=[2,3]
    #   # [[1, 2, 5],
    #   #  [3, 4, 6]]

    def concatenate(arrays, axis:0)
      klass = (self == NArray) ? type_to_cast(arrays) : self
      nd = 0
      arrays = arrays.map do |a|
        case a
        when NArray
          # ok
        when Numeric
          a = klass[a]
        when Array
          a = klass.cast(a)
        else
          raise TypeError, "not Cumo::NArray: #{a.inspect[0..48]}"
        end
        if a.ndim > nd
          nd = a.ndim
        end
        a
      end
      if axis < 0
        axis += nd
      end
      if axis < 0 || axis >= nd
        raise ArgumentError, "axis is out of range"
      end
      new_shape = nil
      sum_size = 0
      arrays.each do |a|
        a_shape = a.shape
        if nd != a_shape.size
          a_shape = Array.new(nd - a_shape.size, 1) + a_shape
        end
        sum_size += a_shape.delete_at(axis)
        if new_shape
          if new_shape != a_shape
            raise ShapeError, "shape mismatch"
          end
        else
          new_shape = a_shape
        end
      end
      new_shape.insert(axis, sum_size)
      result = klass.new(*new_shape).allocate
      return result if result.send(:concatenate_parts, arrays, axis)
      lst = 0
      refs = [true] * nd
      arrays.each do |a|
        fst = lst
        lst = fst + (a.shape[axis - nd] || 1)
        if lst > fst
          refs[axis] = fst...lst
          result[*refs] = a
        end
      end
      result
    end

    # Stacks arrays along the first axis, where a 1-dimensional array becomes a row.
    # Cumo::NArray.vstack converts each to an array and picks the class their classes promote to, and a class such as Cumo::DFloat.vstack converts them to itself.
    # @example
    #   a = Cumo::Int32[1,2,3]
    #   b = Cumo::Int32[2,3,4]
    #   Cumo::NArray.vstack([a,b])
    #   # => Cumo::Int32#shape=[2,3]
    #   # [[1, 2, 3],
    #   #  [2, 3, 4]]
    #
    #   a = Cumo::Int32[[1],[2],[3]]
    #   b = Cumo::Int32[[2],[3],[4]]
    #   Cumo::NArray.vstack([a,b])
    #   # => Cumo::Int32#shape=[6,1]
    #   # [[1],
    #   #  [2],
    #   #  [3],
    #   #  [2],
    #   #  [3],
    #   #  [4]]

    def vstack(arrays)
      arys = arrays.map do |a|
        _atleast_2d(cast(a))
      end
      concatenate(arys, axis:0)
    end

    # Stack arrays horizontally (column wise).
    # @example
    #   a = Cumo::Int32[1,2,3]
    #   b = Cumo::Int32[2,3,4]
    #   Cumo::NArray.hstack([a,b])
    #   # => Cumo::Int32#shape=[6]
    #   # [1, 2, 3, 2, 3, 4]
    #
    #   a = Cumo::Int32[[1],[2],[3]]
    #   b = Cumo::Int32[[2],[3],[4]]
    #   Cumo::NArray.hstack([a,b])
    #   # => Cumo::Int32#shape=[3,2]
    #   # [[1, 2],
    #   #  [2, 3],
    #   #  [3, 4]]

    def hstack(arrays)
      klass = (self == NArray) ? type_to_cast(arrays) : self
      nd = 0
      arys = arrays.map do |a|
        a = klass.cast(a)
        nd = a.ndim if a.ndim > nd
        a
      end
      arys.map! { |a| a.expand_dims(0) } if nd == 0
      dim = (nd >= 2) ? 1 : 0
      concatenate(arys, axis:dim)
    end

    # Stack arrays in depth wise (along third axis).
    # @example
    #   a = Cumo::Int32[1,2,3]
    #   b = Cumo::Int32[2,3,4]
    #   Cumo::NArray.dstack([a,b])
    #   # => Cumo::Int32#shape=[1,3,2]
    #   # [[[1, 2],
    #   #   [2, 3],
    #   #   [3, 4]]]
    #
    #   a = Cumo::Int32[[1],[2],[3]]
    #   b = Cumo::Int32[[2],[3],[4]]
    #   Cumo::NArray.dstack([a,b])
    #   # => Cumo::Int32#shape=[3,1,2]
    #   # [[[1, 2]],
    #   #  [[2, 3]],
    #   #  [[3, 4]]]

    def dstack(arrays)
      arys = arrays.map do |a|
        _atleast_3d(cast(a))
      end
      concatenate(arys, axis:2)
    end

    # Stack 1-d arrays into columns of a 2-d array.
    # @example
    #   x = Cumo::Int32[1,2,3]
    #   y = Cumo::Int32[2,3,4]
    #   Cumo::NArray.column_stack([x,y])
    #   # => Cumo::Int32#shape=[3,2]
    #   # [[1, 2],
    #   #  [2, 3],
    #   #  [3, 4]]

    def column_stack(arrays)
      arys = arrays.map do |a|
        a = cast(a)
        case a.ndim
        when 0; a[:new, :new]
        when 1; a[true, :new]
        else; a
        end
      end
      concatenate(arys, axis:1)
    end

    private
    # Return an narray with at least two dimension.
    def _atleast_2d(a)
      case a.ndim
      when 0; a[:new, :new]
      when 1; a[:new, true]
      else;   a
      end
    end

    # Return an narray with at least three dimension.
    def _atleast_3d(a)
      case a.ndim
      when 0; a[:new, :new, :new]
      when 1; a[:new, true, :new]
      when 2; a[true, true, :new]
      else;   a
      end
    end

    end # class << self

    # Returns self followed by the given arrays, joined along axis.
    # A Numeric or an Array is taken as an array too.
    # Each has to have as many axes as self, or the shape of one slice of self when joining along the first axis. The lengths outside axis have to agree, or Cumo::NArray::ShapeError is raised.
    # @param arrays [Cumo::NArray, Numeric, Array] the arrays to put after self.
    # @param axis [Integer] the axis to join along. A negative one counts from the last.
    # @return [Cumo::NArray]
    # @example
    #   a = Cumo::DFloat[[1, 2], [3, 4]]
    #   # => Cumo::DFloat#shape=[2,2]
    #   # [[1, 2],
    #   #  [3, 4]]
    #
    #   b = Cumo::DFloat[[5, 6]]
    #   # => Cumo::DFloat#shape=[1,2]
    #   # [[5, 6]]
    #
    #   a.concatenate(b,axis:0)
    #   # => Cumo::DFloat#shape=[3,2]
    #   # [[1, 2],
    #   #  [3, 4],
    #   #  [5, 6]]
    #
    #   a.concatenate(b.transpose, axis:1)
    #   # => Cumo::DFloat#shape=[2,3]
    #   # [[1, 2, 5],
    #   #  [3, 4, 6]]

    def concatenate(*arrays, axis:0)
      axis = check_axis(axis)
      self_shape = shape
      self_shape.delete_at(axis)
      sum_size = shape[axis]
      arrays.map! do |a|
        case a
        when NArray
          # ok
        when Numeric
          a = self.class.new(1).store(a)
        when Array
          a = self.class.cast(a)
        else
          raise TypeError, "not Cumo::NArray: #{a.inspect[0..48]}"
        end
        if a.ndim > ndim
          raise ShapeError, "dimension mismatch"
        end
        a_shape = a.shape
        sum_size += a_shape.delete_at(axis - ndim) || 1
        if self_shape != a_shape
          raise ShapeError, "shape mismatch"
        end
        a
      end
      self_shape.insert(axis, sum_size)
      result = self.class.new(*self_shape).allocate
      return result if result.send(:concatenate_parts, [self, *arrays], axis)
      lst = shape[axis]
      refs = [true] * ndim
      if lst > 0
        refs[axis] = 0...lst
        result[*refs] = self
      end
      arrays.each do |a|
        fst = lst
        lst = fst + (a.shape[axis - ndim] || 1)
        if lst > fst
          refs[axis] = fst...lst
          result[*refs] = a
        end
      end
      result
    end

    # Splits self along axis into an Array of views.
    # A positive Integer divides the axis into that many pieces as evenly as it can, and the earlier pieces take one more element where it does not divide.
    # An Array or an NArray of positions splits before each of them. A position at or past the end leaves an empty piece after it, and the piece before stops at the end.
    # @param indices_or_sections [Integer, Array<Integer>, Cumo::NArray] the number of pieces, or the positions to split at.
    # @param axis [Integer] the axis to split along.
    # @return [Array<Cumo::NArray>]
    # @example
    #   x = Cumo::DFloat.new(9).seq
    #   # => Cumo::DFloat#shape=[9]
    #   # [0, 1, 2, 3, 4, 5, 6, 7, 8]
    #
    #   x.split(3)
    #   # => [Cumo::DFloat(view)#shape=[3]
    #   # [0, 1, 2],
    #   #  Cumo::DFloat(view)#shape=[3]
    #   # [3, 4, 5],
    #   #  Cumo::DFloat(view)#shape=[3]
    #   # [6, 7, 8]]
    #
    #   x = Cumo::DFloat.new(8).seq
    #   # => Cumo::DFloat#shape=[8]
    #   # [0, 1, 2, 3, 4, 5, 6, 7]
    #
    #   x.split([3, 5, 6, 10])
    #   # => [Cumo::DFloat(view)#shape=[3]
    #   # [0, 1, 2],
    #   #  Cumo::DFloat(view)#shape=[2]
    #   # [3, 4],
    #   #  Cumo::DFloat(view)#shape=[1]
    #   # [5],
    #   #  Cumo::DFloat(view)#shape=[2]
    #   # [6, 7],
    #   #  Cumo::DFloat(view)#shape=[0][]]

    def split(indices_or_sections, axis:0)
      axis = check_axis(axis)
      size_axis = shape[axis]
      case indices_or_sections
      when Integer
        div_axis, mod_axis = size_axis.divmod(indices_or_sections)
        refs = [true] * ndim
        beg_idx = 0
        Array.new(mod_axis) do
          end_idx = beg_idx + div_axis + 1
          refs[axis] = beg_idx ... end_idx
          beg_idx = end_idx
          self[*refs]
        end +
        Array.new(indices_or_sections - mod_axis) do
          end_idx = beg_idx + div_axis
          refs[axis] = beg_idx ... end_idx
          beg_idx = end_idx
          self[*refs]
        end
      when NArray
        split(indices_or_sections.to_a, axis:axis)
      when Array
        refs = [true] * ndim
        fst = 0
        (indices_or_sections + [size_axis]).map do |lst|
          lst = size_axis if lst > size_axis
          refs[axis] = fst...lst
          fst = lst
          self[*refs]
        end
      else
        raise TypeError, "argument must be Integer or Array"
      end
    end

    # Splits self along the first axis, as split(indices_or_sections, axis: 0) does.
    def vsplit(indices_or_sections)
      split(indices_or_sections, axis:0)
    end

    # Splits self along the second axis, as split(indices_or_sections, axis: 1) does.
    # @example
    #   x = Cumo::DFloat.new(4,4).seq
    #   # => Cumo::DFloat#shape=[4,4]
    #   # [[0, 1, 2, 3],
    #   #  [4, 5, 6, 7],
    #   #  [8, 9, 10, 11],
    #   #  [12, 13, 14, 15]]
    #
    #   x.hsplit(2)
    #   # => [Cumo::DFloat(view)#shape=[4,2]
    #   # [[0, 1],
    #   #  [4, 5],
    #   #  [8, 9],
    #   #  [12, 13]],
    #   #  Cumo::DFloat(view)#shape=[4,2]
    #   # [[2, 3],
    #   #  [6, 7],
    #   #  [10, 11],
    #   #  [14, 15]]]
    #
    #   x.hsplit([3, 6])
    #   # => [Cumo::DFloat(view)#shape=[4,3]
    #   # [[0, 1, 2],
    #   #  [4, 5, 6],
    #   #  [8, 9, 10],
    #   #  [12, 13, 14]],
    #   #  Cumo::DFloat(view)#shape=[4,1]
    #   # [[3],
    #   #  [7],
    #   #  [11],
    #   #  [15]],
    #   #  Cumo::DFloat(view)#shape=[4,0][]]
    def hsplit(indices_or_sections)
      split(indices_or_sections, axis:1)
    end

    # Splits self along the third axis, as split(indices_or_sections, axis: 2) does.
    def dsplit(indices_or_sections)
      split(indices_or_sections, axis:2)
    end

    # Returns self repeated as a whole, a given number of times along each axis counted from the last.
    # More counts than self has axes add new leading axes. Each count has to be a positive Integer.
    # @return [Cumo::NArray]
    # @example
    #   a = Cumo::NArray[0,1,2]
    #   # => Cumo::Int32#shape=[3]
    #   # [0, 1, 2]
    #
    #   a.tile(2)
    #   # => Cumo::Int32#shape=[6]
    #   # [0, 1, 2, 0, 1, 2]
    #
    #   a.tile(2,2)
    #   # => Cumo::Int32#shape=[2,6]
    #   # [[0, 1, 2, 0, 1, 2],
    #   #  [0, 1, 2, 0, 1, 2]]
    #
    #   a.tile(2,1,2)
    #   # => Cumo::Int32#shape=[2,1,6]
    #   # [[[0, 1, 2, 0, 1, 2]],
    #   #  [[0, 1, 2, 0, 1, 2]]]
    #
    #   b = Cumo::NArray[[1, 2], [3, 4]]
    #   # => Cumo::Int32#shape=[2,2]
    #   # [[1, 2],
    #   #  [3, 4]]
    #
    #   b.tile(2)
    #   # => Cumo::Int32#shape=[2,4]
    #   # [[1, 2, 1, 2],
    #   #  [3, 4, 3, 4]]
    #
    #   b.tile(2,1)
    #   # => Cumo::Int32#shape=[4,2]
    #   # [[1, 2],
    #   #  [3, 4],
    #   #  [1, 2],
    #   #  [3, 4]]
    #
    #   c = Cumo::NArray[1,2,3,4]
    #   # => Cumo::Int32#shape=[4]
    #   # [1, 2, 3, 4]
    #
    #   c.tile(4,1)
    #   # => Cumo::Int32#shape=[4,4]
    #   # [[1, 2, 3, 4],
    #   #  [1, 2, 3, 4],
    #   #  [1, 2, 3, 4],
    #   #  [1, 2, 3, 4]]

    def tile(*arg)
      arg.each do |i|
        if !i.kind_of?(Integer) || i < 1
          raise ArgumentError, "argument should be positive integer"
        end
      end
      return copy if arg.empty?

      ns = arg.size
      nd = self.ndim
      shp = self.shape
      new_shp = []
      src_shp = []
      res_shp = []
      (nd - ns).times do
        new_shp << 1
        new_shp << (n = shp.shift)
        src_shp << :new
        src_shp << true
        res_shp << n
      end
      (ns - nd).times do
        new_shp << (m = arg.shift)
        new_shp << 1
        src_shp << :new
        src_shp << :new
        res_shp << m
      end
      [nd, ns].min.times do
        new_shp << (m = arg.shift)
        new_shp << (n = shp.shift)
        src_shp << :new
        src_shp << true
        res_shp << n * m
      end
      # The arrays below have up to twice the dimensions, which has a limit.
      return self.class.new(*res_shp) if empty?

      self.class.new(*new_shp).store(self[*src_shp]).reshape(*res_shp)
    end

    # Returns each element of self repeated.
    # With no axis, self is flattened first.
    # @param arg [Integer, #to_a] one positive count for every element, or a count for each element along the axis, where zero drops the element.
    # @param axis [Integer, nil] the axis to repeat along.
    # @return [Cumo::NArray]
    # @example
    #   Cumo::NArray[3].repeat(4)
    #   # => Cumo::Int32#shape=[4]
    #   # [3, 3, 3, 3]
    #
    #   x = Cumo::NArray[[1,2],[3,4]]
    #   # => Cumo::Int32#shape=[2,2]
    #   # [[1, 2],
    #   #  [3, 4]]
    #
    #   x.repeat(2)
    #   # => Cumo::Int32#shape=[8]
    #   # [1, 1, 2, 2, 3, 3, 4, 4]
    #
    #   x.repeat(3,axis:1)
    #   # => Cumo::Int32#shape=[2,6]
    #   # [[1, 1, 1, 2, 2, 2],
    #   #  [3, 3, 3, 4, 4, 4]]
    #
    #   x.repeat([1,2],axis:0)
    #   # => Cumo::Int32#shape=[3,2]
    #   # [[1, 2],
    #   #  [3, 4],
    #   #  [3, 4]]

    def repeat(arg, axis:nil)
      case axis
      when Integer
        axis = check_axis(axis)
        c = self
      when NilClass
        c = ndim == 0 ? expand_dims(0) : flatten
        axis = 0
      else
        raise ArgumentError, "invalid axis"
      end
      case arg
      when Integer
        if !arg.kind_of?(Integer) || arg < 1
          raise ArgumentError, "argument should be positive integer"
        end
        if (v = c.send(:repeated_view, axis, arg))
          shp = c.shape
          shp[axis] *= arg
          return v.copy.reshape!(*shp)
        end
        idx = Array.new(c.shape[axis] * arg) { |k| k / arg }
      else
        arg = arg.to_a
        if arg.size != c.shape[axis]
          raise ArgumentError, "repeat size should be equal to size along axis"
        end
        arg.each do |i|
          if !i.kind_of?(Integer) || i < 0
            raise ArgumentError, "argument should be non-negative integer"
          end
        end
        idx = arg.each_with_index.flat_map { |a, i| Array.new(a, i) }
      end
      ref = [true] * c.ndim
      ref[axis] = idx
      c[*ref].copy
    end

    # Calculate the n-th discrete difference along given axis.
    # @example
    #   x = Cumo::DFloat[1, 2, 4, 7, 0]
    #   # => Cumo::DFloat#shape=[5]
    #   # [1, 2, 4, 7, 0]
    #
    #   x.diff
    #   # => Cumo::DFloat#shape=[4]
    #   # [1, 2, 3, -7]
    #
    #   x.diff(2)
    #   # => Cumo::DFloat#shape=[3]
    #   # [1, 1, -10]
    #
    #   x = Cumo::DFloat[[1, 3, 6, 10], [0, 5, 6, 8]]
    #   # => Cumo::DFloat#shape=[2,4]
    #   # [[1, 3, 6, 10],
    #   #  [0, 5, 6, 8]]
    #
    #   x.diff
    #   # => Cumo::DFloat#shape=[2,3]
    #   # [[2, 3, 4],
    #   #  [5, 1, 2]]
    #
    #   x.diff(axis:0)
    #   # => Cumo::DFloat#shape=[1,4]
    #   # [[-1, 2, 0, -2]]

    def diff(n=1, axis:-1)
      axis = check_axis(axis)
      if n < 0 || n >= shape[axis]
        raise ShapeError, "n=#{n} is invalid for shape[#{axis}]=#{shape[axis]}"
      end
      # One subtraction is exact and takes one kernel. The sum below takes three
      # and turns a complex NaN or infinity into NaN parts. Subclasses and RObject
      # keep the sum, since - returns the base class and calls other methods.
      if n == 1 && self.class.superclass.equal?(NArray) && !is_a?(RObject)
        hi = [true] * ndim
        lo = [true] * ndim
        hi[axis] = 1..-1
        lo[axis] = 0..-2
        return self[*hi] - self[*lo]
      end
      # calculate polynomial coefficient
      c = self.class[-1, 1]
      2.upto(n) do |i|
        x = self.class.zeros(i + 1)
        x[0..-2] = c
        y = self.class.zeros(i + 1)
        y[1..-1] = c
        c = y - x
      end
      s = [true] * ndim
      s[axis] = n..-1
      result = self[*s].dup
      sum = result.inplace
      (n - 1).downto(0) do |i|
        s = [true] * ndim
        s[axis] = i..-n - 1 + i
        sum + self[*s] * c[i] # inplace addition
      end
      return result
    end


    # Upper triangular matrix.
    # Return a copy with the elements below the k-th diagonal filled with zero.
    def triu(k=0)
      dup.triu!(k)
    end

    # Upper triangular matrix.
    # Fill the self elements below the k-th diagonal with zero.
    def triu!(k=0)
      if ndim < 2
        raise NArray::ShapeError, "must be >= 2-dimensional array"
      end
      if !contiguous?
        store(triu(k))
      elsif !(k.is_a?(Integer) && zero_below_diagonal(k))
        *shp, m, n = shape
        idx = tril_indices(k - 1)
        reshape!(*shp, m * n)
        begin
          self[false, idx] = 0
        ensure
          reshape!(*shp, m, n)
        end
      end
      self
    end

    # Return the indices for the upper-triangle on and above the k-th diagonal.
    def triu_indices(k=0)
      if ndim < 2
        raise NArray::ShapeError, "must be >= 2-dimensional array"
      end
      m, n = shape[-2..-1]
      NArray.triu_indices(m, n, k)
    end

    # Return the indices for the upper-triangle on and above the k-th diagonal.
    def self.triu_indices(m, n, k=0)
      return triangle_positions(m, n, k, true) if k.is_a?(Integer)

      x = Cumo::Int64.new(m, 1).seq + k
      y = Cumo::Int64.new(1, n).seq
      (x <= y).where
    end

    # Lower triangular matrix.
    # Return a copy with the elements above the k-th diagonal filled with zero.
    def tril(k=0)
      dup.tril!(k)
    end

    # Lower triangular matrix.
    # Fill the self elements above the k-th diagonal with zero.
    def tril!(k=0)
      if ndim < 2
        raise NArray::ShapeError, "must be >= 2-dimensional array"
      end
      if !contiguous?
        store(tril(k))
      elsif !(k.is_a?(Integer) && zero_above_diagonal(k))
        idx = triu_indices(k + 1)
        *shp, m, n = shape
        reshape!(*shp, m * n)
        begin
          self[false, idx] = 0
        ensure
          reshape!(*shp, m, n)
        end
      end
      self
    end

    # Return the indices for the lower-triangle on and below the k-th diagonal.
    def tril_indices(k=0)
      if ndim < 2
        raise NArray::ShapeError, "must be >= 2-dimensional array"
      end
      m, n = shape[-2..-1]
      NArray.tril_indices(m, n, k)
    end

    # Return the indices for the lower-triangle on and below the k-th diagonal.
    def self.tril_indices(m, n, k=0)
      return triangle_positions(m, n, k, false) if k.is_a?(Integer)

      x = Cumo::Int64.new(m, 1).seq + k
      y = Cumo::Int64.new(1, n).seq
      (x >= y).where
    end

    # Returns the positions of the k-th diagonal of the last two axes of self, counted in one of those matrices flattened. self has to have at least two axes.
    def diag_indices(k=0)
      if ndim < 2
        raise NArray::ShapeError, "must be >= 2-dimensional array"
      end
      m, n = shape[-2..-1]
      NArray.diag_indices(m, n, k)
    end

    # Returns the positions of the k-th diagonal of an m by n matrix, counted in the matrix flattened. A positive k is above the main diagonal.
    def self.diag_indices(m, n, k=0)
      return diagonal_positions(m, n, k) if k.is_a?(Integer)

      x = Cumo::Int64.new(m, 1).seq + k
      y = Cumo::Int64.new(1, n).seq
      (x.eq y).where
    end

    # Return a matrix whose diagonal is constructed by self along the last axis.
    def diag(k=0)
      k = k.to_int
      *shp, n = shape
      n += k.abs
      a = self.class.zeros(*shp, n, n)
      a.diagonal(k).store(self) unless empty?
      a
    end

    # Returns the positions that sort self along an axis, the last one by default. With axis: nil, it sorts all the elements as one sequence and returns positions in self flattened.
    #
    # @example
    #   require 'cumo/narray'
    #
    #   a = Cumo::DFloat[[0.1, 0.7],
    #                    [0.4, 0.2],
    #                    [0.2, 0.5]]
    #   pp a.argsort
    #   # =>
    #   # Cumo::Int32#shape=[3,2]
    #   # [[0, 1],
    #   #  [1, 0],
    #   #  [0, 1]]
    #   pp a.argsort(axis: 0)
    #   # =>
    #   # Cumo::Int32#shape=[3,2]
    #   # [[0, 1],
    #   #  [2, 2],
    #   #  [1, 0]]
    #   pp a.argsort(axis: 1)
    #   # =>
    #   # Cumo::Int32#shape=[3,2]
    #   # [[0, 1],
    #   #  [1, 0],
    #   #  [0, 1]]
    #   pp a.argsort(axis: nil)
    #   # =>
    #   # Cumo::Int32#shape=[6]
    #   # [0, 3, 4, 2, 5, 1]
    #
    # @overload argsort(axis: -1)
    #   @param axis [Integer, nil] Axis along which to sort. Default is -1 (the last axis).
    #     If `nil` is given, the array is flattened before sorting.
    #   @return [Cumo::Int32, Cumo::Int64] An array of indices that would sort the array.
    # @overload argsort(axis)
    #   @param axis [Integer, nil] The same as the keyword.
    #   @return [Cumo::Int32, Cumo::Int64] An array of indices that would sort the array.
    def argsort(axis_ = 'none', axis: -1)
      raise NotImplementedError, "argsort is not implemented for #{self.class}" unless respond_to?(:sort_index)

      axis = axis_ unless axis_ == 'none'

      return flatten.sort_index if axis.nil?

      axis += ndim if axis < 0
      raise NArray::DimensionError, "dimension is out of range" if axis < 0 || axis >= ndim

      return sort_index if ndim == 1

      # sort_index answers with an index into the flattened array; the axes
      # after axis divide out of it and the ones before it fall to the modulo.
      idx = sort_index(axis)
      inner = shape[(axis + 1)..-1].reduce(1, :*)
      idx = idx / inner if inner > 1
      idx % shape[axis]
    end

    # Finds where values would go in a sorted 1-dimensional array to keep it
    # sorted, as numpy.searchsorted does. NaN sorts after every number.
    #
    # @example
    #   a = Cumo::DFloat[1, 2, 2, 3]
    #   a.searchsorted(2)
    #   # => Cumo::Int64#shape=[]
    #   # 1
    #   a.searchsorted(2, side: "right")
    #   # => Cumo::Int64#shape=[]
    #   # 3
    #   a.searchsorted([0, 2.5, 9])
    #   # => Cumo::Int64#shape=[3]
    #   # [0, 3, 4]
    #
    # @param v [Numeric, Array, Cumo::NArray] the values to place.
    # @param side ["left", "right"] "left" returns the first place each value
    #   can go, and "right" the last.
    # @param sorter [Cumo::NArray, Array, nil] the indices that sort self, as
    #   argsort returns them, for a self that is not sorted itself.
    # @return [Cumo::Int64, Integer] the places, shaped as v. An Integer under
    #   compatible mode when v is a number.
    def searchsorted(v, side: "left", sorter: nil)
      right = case side.to_s
              when "left" then false
              when "right" then true
              else raise ArgumentError, "side must be \"left\" or \"right\", not #{side.inspect}"
              end
      raise ShapeError, "searchsorted needs a 1-dimensional array" unless ndim == 1

      v = NArray.cast(v) unless v.is_a?(NArray)
      t = searchsorted_type(self.class, v.class)
      raise TypeError, "searchsorted does not compare #{self.class} with #{v.class}" if t.nil?

      unless sorter.nil?
        sorter = NArray.cast(sorter) unless sorter.is_a?(NArray)
        if sorter.is_a?(Bit) || !%i[int uint].include?(searchsorted_kind(sorter.class)&.first)
          raise TypeError, "sorter must hold integers, not #{sorter.class}"
        end

        sorter = Int64.cast(sorter)
      end
      t.cast(self).send(:insertion_points, t.cast(v), right, sorter).extract
    end

    # What searchsorted compares, and the bits of each: the width of an integer,
    # the precision of a float. Bit takes part as numpy's bool does.
    SEARCH_KINDS = {
      Bit => [:uint, 8],
      UInt8 => [:uint, 8],
      UInt16 => [:uint, 16],
      UInt32 => [:uint, 32],
      UInt64 => [:uint, 64],
      Int8 => [:int, 8],
      Int16 => [:int, 16],
      Int32 => [:int, 32],
      Int64 => [:int, 64],
      BFloat => [:float, 8],
      HFloat => [:float, 11],
      SFloat => [:float, 24],
      DFloat => [:float, 53]
    }.freeze
    SEARCH_INTEGERS = {
      int: { 8 => Int8, 16 => Int16, 32 => Int32, 64 => Int64 },
      uint: { 8 => UInt8, 16 => UInt16, 32 => UInt32, 64 => UInt64 }
    }.freeze
    SEARCH_FLOATS = [BFloat, HFloat, SFloat, DFloat].freeze
    # A Ractor other than the main one reads a constant only when what it holds
    # is frozen too.
    Ractor.make_shareable(SEARCH_KINDS)
    Ractor.make_shareable(SEARCH_INTEGERS)
    private_constant :SEARCH_KINDS, :SEARCH_INTEGERS, :SEARCH_FLOATS

    def searchsorted_kind(klass)
      SEARCH_KINDS[klass.ancestors.find { |k| SEARCH_KINDS.key?(k) }]
    end

    # The type numpy compares two operands in, one that holds both. UPCAST is
    # not that: it answers Int32 for UInt32 and Int32, and SFloat for SFloat and
    # Int64, where a value that wraps or rounds moves its place.
    def searchsorted_type(k1, k2)
      (kind1, bits1), (kind2, bits2) = [k1, k2].map { |k| searchsorted_kind(k) }
      return nil if kind1.nil? || kind2.nil?

      if kind1 != :float && kind2 != :float
        return SEARCH_INTEGERS[kind1][[bits1, bits2].max] if kind1 == kind2

        signed, unsigned = kind1 == :int ? [bits1, bits2] : [bits2, bits1]
        return SEARCH_INTEGERS[:int][signed] if signed > unsigned
        return SEARCH_INTEGERS[:int][unsigned * 2] if unsigned < 64

        return DFloat
      end

      # bfloat16 reaches as far as single precision, beyond what half holds
      floats = [k1, k2].any? { |k| k <= BFloat } ? SEARCH_FLOATS - [HFloat] : SEARCH_FLOATS
      need = [bits1, bits2].max
      floats.find { |f| SEARCH_KINDS[f][1] >= need } || DFloat
    end
    private :searchsorted_kind, :searchsorted_type

    # Return the sum along diagonals of the array.
    #
    # If 2-D array, computes the summation along its diagonal with the
    # given offset, i.e., sum of `a[i,i+offset]`.
    # If more than 2-D array, the diagonal is determined from the axes
    # specified by axis argument. The default is axis=[-2,-1].
    # @param offset [Integer] (optional, default=0) diagonal offset
    # @param axis [Array] (optional, default=[-2,-1]) diagonal axis
    # @param nan [Bool] (optional, default=false) nan-aware algorithm, i.e., if true then it ignores nan.

    def trace(offset=nil, axis=nil, nan:false)
      diagonal(offset, axis).sum(nan:nan, axis:-1)
    end


    # @private
    @@warn_slow_dot = false

    # The dtypes whose dot reaches cuBLAS through gemm. Every other dtype falls
    # to mulsum, which answers within an ulp but is orders of magnitude slower.
    GEMM_TYPES = [BFloat, HFloat, SFloat, DFloat, SComplex, DComplex].freeze
    private_constant :GEMM_TYPES

    # Returns the dot product of self and b. Two 1-dimensional arrays give their inner product. Otherwise it sums over the last axis of self and the second-to-last axis of b, or the only axis of a 1-dimensional b, as matrix multiplication does. Leading axes that stack matrices broadcast against each other. Two 0-dimensional arrays are multiplied. Otherwise a number or a 0-dimensional array counts as an array of length 1. A Cumo::Bit array counts as 0 and 1 of the other's type. A complex array is not conjugated.
    # @param b [Cumo::NArray, Array, Numeric]
    # @return [Cumo::NArray, Numeric]  return dot product, a Ruby number under
    #   compatible mode where the result is 0-dimensional and not a product of
    #   two 0-dimensional arrays
    # @raise [Cumo::NArray::ShapeError] if the two axes it sums over differ in
    #   length, even where one of them has length 1

    def dot(b)
      if is_a?(Bit)
        # Bit has neither * nor mulsum.
        b = NArray.asarray(b) unless b.is_a?(NArray)
        return b.class.cast(self).dot(b) unless b.is_a?(Bit)
      end
      t = self.class::UPCAST[b.class]
      # Cumo::Bit names every other type but no table names Bit, so a pair can be
      # declared on one side only. cumo_na_upcast reads both tables; do the same
      # here, or the pair silently takes the slow route.
      t ||= b.class::UPCAST[self.class] if b.is_a?(NArray)
      if ndim == 0 && b.is_a?(NArray) && b.ndim == 0
        # The product must not overwrite an array with the inplace flag. A view
        # is taken only then, because it moves a number kept on the host to the
        # device.
        a = inplace? ? view : self
        b = b.view if b.inplace?
        return a * b
      end
      if GEMM_TYPES.include?(t)
        a = t.cast(self)
        a = a[:new] if a.ndim == 0
        b = t.cast(b)
        b = b[:new] if b.ndim == 0
        case a.ndim
        when 1
          case b.ndim
          when 1
            check_dot_lengths(a, b)
            a.mulsum(b, axis:-1)
          else
            *batch, _, n = b.shape
            a[:new, false].gemm(b).reshape!(*batch, n)
          end
        else
          case b.ndim
          when 1
            a.gemm(b[false, :new]).reshape!(*a.shape[0...-1])
          else
            a.gemm(b)
          end
        end
      else
        a = self.class.asarray(self)
        b = self.class.asarray(b)
        check_dot_lengths(a, b)
        case b.ndim
        when 1
          a.mulsum(b, axis:-1)
        else
          case a.ndim
          when 1
            a[true, :new].mulsum(b, axis:-2)
          else
            unless @@warn_slow_dot
              nx = 200
              ns = 200000
              am, an = shape[-2..-1]
              bm, bn = b.shape[-2..-1]
              if am > nx && an > nx && bm > nx && bn > nx &&
                  size > ns && b.size > ns
                @@warn_slow_dot = true
                warn "\nwarning: matrix dot for #{t} is slow. Consider SFloat, DFloat, SComplex, or DComplex to use cuBLAS, or BFloat or HFloat where sixteen bits are enough.\n\n"
              end
            end
            a[false, :new].mulsum(b[false, :new, true, true], axis:-2)
          end
        end
      end
    end

    # mulsum would stretch an axis of length 1 to the length of the other.
    def check_dot_lengths(a, b)
      i = a.ndim - 1
      j = [b.ndim - 2, 0].max
      m = a.shape[i]
      n = b.shape[j]
      raise ShapeError, "shape1[#{i}](=#{m}) != shape2[#{j}](=#{n})" if m != n
    end
    private :check_dot_lengths

    # Inner product of two arrays.
    # Same as `mulsum(b, axis: axis)`, which accumulates in the dtype of the
    # product. `(a*b).sum(axis: axis)` differs, since sum of an integer dtype
    # accumulates in Int64 or UInt64. Both let the product itself overflow.
    # A 0-dimensional self counts as an array of length 1.
    # @param b [Cumo::NArray]
    # @param axis [Integer] applied axis
    # @return [Cumo::NArray, Numeric]  return mulsum(b, axis: axis), a Ruby number when the result is 0-dimensional under compatible mode

    def inner(b, axis:-1)
      (ndim == 0 ? expand_dims(0) : self).mulsum(b, axis:axis)
    end

    # Outer product of two arrays.
    # Same as `self[false,:new] * b[false,:new,true]`, or
    # `self[false,:new] * b` for a 0-dimensional b. A Cumo::Bit array counts as
    # 0 and 1 of the other's type.
    #
    # @param b [Cumo::NArray]
    # @param axis [Integer, nil] applied axis, which both arrays need, counted in the one with more axes (default=nil, the product above)
    # @return [Cumo::NArray]  return outer product
    # @example
    #   a = Cumo::DFloat.ones(5)
    #   # => Cumo::DFloat#shape=[5]
    #   # [1, 1, 1, 1, 1]
    #
    #   b = Cumo::DFloat.linspace(-2,2,5)
    #   # => Cumo::DFloat#shape=[5]
    #   # [-2, -1, 0, 1, 2]
    #
    #   a.outer(b)
    #   # => Cumo::DFloat#shape=[5,5]
    #   # [[-2, -1, 0, 1, 2],
    #   #  [-2, -1, 0, 1, 2],
    #   #  [-2, -1, 0, 1, 2],
    #   #  [-2, -1, 0, 1, 2],
    #   #  [-2, -1, 0, 1, 2]]

    def outer(b, axis:nil)
      b = NArray.cast(b)
      return b.class.cast(self).outer(b, axis: axis) if is_a?(Bit) && !b.is_a?(Bit)

      if axis.nil?
        self[false, :new] * ((b.ndim == 0) ? b : b[false, :new, true])
      else
        md, nd = [ndim, b.ndim].minmax
        pos = check_axis(axis, nd) - nd
        if pos < -md
          raise ArgumentError, "axis=#{axis} is out of range"
        end
        adim = [true] * ndim
        adim[pos + ndim + 1, 0] = :new
        bdim = [true] * b.ndim
        bdim[pos + b.ndim, 0] = :new
        self[*adim] * b[*bdim]
      end
    end

    # The unsigned type of the same width as each signed integer type.
    UNSIGNED_TYPES = { Int8 => UInt8, Int16 => UInt16, Int32 => UInt32, Int64 => UInt64 }.freeze
    private_constant :UNSIGNED_TYPES

    # Returns the q-th percentile of the elements, along axis if one is given, interpolated linearly between the two nearest elements.
    #
    # @param q [Integer, Float] from 0 to 100
    # @param axis [Integer, nil] applied axis (default=nil, the flattened array)
    # @return [Cumo::NArray, Numeric]  return percentile. It keeps the class of
    #   self only at q = 100 or along an axis of one element. Otherwise an
    #   integer self gives a DFloat. It is a Ruby number when compatible_mode
    #   makes the result one.
    def percentile(q, axis: nil)
      raise ArgumentError, "q is out of range" if q < 0 || q > 100

      # sort would order an array with the inplace flag in place.
      x = inplace? ? view : self
      unless axis
        axis = 0
        x = x.ndim == 0 ? x.expand_dims(0) : x.flatten
      end
      raise ShapeError, "cannot reduce empty NArray" if x.size == 0

      sorted = x.sort(axis: axis)
      x = q / 100.0 * (sorted.shape[axis] - 1)
      r = x % 1
      i = x.floor
      refs = [true] * sorted.ndim
      refs[axis] = i
      if i == sorted.shape[axis] - 1
        sorted[*refs]
      else
        refs_upper = refs.dup
        refs_upper[axis] = i + 1
        lower = sorted[*refs]
        upper = sorted[*refs_upper]
        # Two signed integers can lie further apart than their type holds, while
        # the unsigned type of the same width holds the difference of any two.
        if (unsigned = UNSIGNED_TYPES[lower.class.ancestors.find { |k| UNSIGNED_TYPES.key?(k) }])
          lower + r * (unsigned.cast(upper) - unsigned.cast(lower))
        else
          lower + r * (upper - lower)
        end
      end
    end

    # Kronecker product of two arrays.
    #
    #     kron(a,b)[k_0, k_1, ...] = a[i_0, i_1, ...] * b[j_0, j_1, ...]
    #        where:  k_n = i_n * b.shape[n] + j_n
    #
    # A Cumo::Bit array counts as 0 and 1 of the other's type.
    #
    # @param b [Cumo::NArray]
    # @return [Cumo::NArray]  return Kronecker product
    # @example
    #   Cumo::DFloat[1,10,100].kron([5,6,7])
    #   # => Cumo::DFloat#shape=[9]
    #   # [5, 6, 7, 50, 60, 70, 500, 600, 700]
    #
    #   Cumo::DFloat[5,6,7].kron([1,10,100])
    #   # => Cumo::DFloat#shape=[9]
    #   # [5, 50, 500, 6, 60, 600, 7, 70, 700]
    #
    #   Cumo::DFloat.eye(2).kron(Cumo::DFloat.ones(2,2))
    #   # => Cumo::DFloat#shape=[4,4]
    #   # [[1, 1, 0, 0],
    #   #  [1, 1, 0, 0],
    #   #  [0, 0, 1, 1],
    #   #  [0, 0, 1, 1]]

    def kron(b)
      b = NArray.cast(b)
      return b.class.cast(self).kron(b) if is_a?(Bit) && !b.is_a?(Bit)

      nda = ndim
      ndb = b.ndim
      return dot(b) if nda == 0 && ndb == 0

      shpa = shape
      shpb = b.shape
      adim = [:new] * (2 * [ndb - nda, 0].max) + [true, :new] * nda
      bdim = [:new] * (2 * [nda - ndb, 0].max) + [:new, true] * ndb
      shpr = (-[nda, ndb].max..-1).map { |i| (shpa[i] || 1) * (shpb[i] || 1) }
      (self[*adim] * b[*bdim]).reshape(*shpr)
    end


    # Returns the covariance matrix of the variables in the rows of self, and in those of y if it is given. A 1-dimensional self is one variable, so without y it gives its variance.
    #
    # @param y [Cumo::NArray, Array] (optional) If not nil, the covariance matrix of `self` and `y` is computed.
    # @param ddof [Integer] (optional) Delta degrees of freedom, 0 or 1. Without weights the divisor is `N - ddof`,
    #   where `N` represents the number of observations. Weights change the
    #   divisor.
    # @param fweights [Cumo::NArray, Array] (optional) 1-D array of integer frequency weights.
    # @param aweights [Cumo::NArray, Array] (optional) 1-D array of observation vector weights.
    # @return [Cumo::NArray, Numeric]  return covariance matrix. Integer self and
    #   y give a Cumo::DFloat. A 1-dimensional self without y gives a Ruby number
    #   under compatible mode.
    #
    # @example
    #   x = Cumo::DFloat[4, 5, 6]
    #   x.cov
    #   # => Cumo::DFloat#shape=[]
    #   # 1
    #
    #   x = Cumo::DFloat[[4, 5, 6], [3, 2, 1]]
    #   x.cov
    #   # => Cumo::DFloat#shape=[2,2]
    #   # [[1, -1],
    #   #  [-1, 1]]
    #
    #   y = Cumo::DFloat[7, 9, 8]
    #   x.cov(y)
    #   # => Cumo::DFloat#shape=[3,3]
    #   # [[1, -1, 0.5],
    #   #  [-1, 1, -0.5],
    #   #  [0.5, -0.5, 1]]
    def cov(y=nil, ddof:1, fweights:nil, aweights:nil)
      raise NArray::ShapeError, "ndim must be <= 2" if ndim > 2
      y = NArray.cast(y) unless y.nil?
      raise NArray::ShapeError, "y.ndim must be <= 2" if y && y.ndim > 2
      raise ArgumentError, "ddof must be 0 or 1" unless [0, 1].include?(ddof)

      # A view drops the inplace flag, which would make the arithmetic below
      # overwrite self.
      m = ndim == 0 ? expand_dims(0) : view
      # mean already promotes integer data. Promote it before weighting too, so
      # that centring and scaling do not divide in integers.
      m = m.class::UPCAST[Float].cast(m)
      type = m.class
      if y
        # The class of the answer may be too narrow for integers, so they count
        # as DFloat for the join.
        m = type.upcast(y.class::UPCAST[Float]).vstack([m, y])
        type = self.class.upcast(y.class)::UPCAST[Float]
      end
      weights = []
      if fweights
        fweights = cast_cov_weights(fweights, "fweights", m.shape[-1])
        raise ArgumentError, "fweights must be integer" unless fweights == fweights.floor
        weights << fweights
      end
      if aweights
        aweights = cast_cov_weights(aweights, "aweights", m.shape[-1])
        weights << aweights
      end
      objects = [m, *weights].any?(RObject)
      type = objects ? RObject : weights.reduce(type) { |acc, elem| acc.upcast(elem.class) }
      # Half precision is too narrow for the sums and the divisor.
      m = type.upcast(SFloat).upcast(m.class).cast(m)
      if weights.empty?
        fact = m.shape[-1] - ddof
      else
        # The products and the sums of the weights overflow or round in a narrow type.
        wide = weights.map { |v| (objects ? RObject : DFloat).cast(v) }
        w = wide.reduce(:*)
        w_sum = w.sum
        if ddof == 0
          fact = w_sum
        elsif !aweights
          fact = w_sum - ddof
        else
          # integer weights would divide in integers
          aw = weights.any?(RObject) ? wide.last : DFloat.cast(wide.last)
          fact = w_sum - ddof * (w * aw).sum / w_sum
        end
      end
      # numo's sum answers with a Ruby number, cumo's with a zero-dimensional
      # array, and every object is truthy.
      fact = fact.extract_cpu if fact.is_a?(NArray)
      if fact <= 0
        warn("Degrees of freedom <= 0 for slice")
        fact = 0.0
      end
      if w
        w = m.class.cast(w)
        w_sum = w.sum # of the rounded weights, as in the sums below
      end
      mean = ->(x) { w ? (x * w).sum(axis:-1, keepdims:true) / w_sum : x.mean(axis:-1, keepdims:true) }
      m -= mean.call(m)
      # What rounding left of the mean is the mean of the result. Where that is not
      # finite, rest * 0 makes it NaN for the sum along this axis of length 1 to
      # leave out. Assigning by a mask would wait for the GPU.
      rest = mean.call(m)
      m -= (rest + (rest * 0)).sum(axis:-1, keepdims:true, nan:true)
      mw = w ? m * w : m
      c = m.dot(mw.transpose.conj) / fact
      m.instance_of?(type) ? c : type.cast(c).extract
    end

    private

    # @!visibility private
    def cast_cov_weights(weights, name, size)
      weights = NArray.cast(weights) unless weights.is_a?(NArray)
      raise ArgumentError, "#{name} must be 1-D array" unless weights.ndim == 1
      raise ArgumentError, "#{name} size is wrong" unless weights.size == size
      # Bit has no comparison, and a view drops the inplace flag.
      weights = weights.is_a?(Bit) ? Int32.cast(weights) : weights.view
      raise ArgumentError, "#{name} must be non-negative" if (weights < 0).any?
      weights
    end

    # @!visibility private
    def insert_positions(idx, len, values)
      raise TypeError, "insert takes positions, not a mask" if idx.is_a?(Bit)

      # Arithmetic on the view does not overwrite an array with the inplace flag.
      idx = Int64.cast(idx).view
      min = idx.empty? ? 0 : Integer(idx.min)
      if min < -len - 1 && !values.empty?
        raise IndexError, "index #{min} is too small; minimum: #{-len - 1}"
      end

      min < 0 ? idx + (Int64.cast(idx < 0) * (len + 1)) : idx
    end

    # Answers the positions that indice names on an axis of len elements as a Range, or nil when only a subscript can tell.
    # @!visibility private
    def consecutive_positions(indice, len)
      from, to = indice.is_a?(Range) ? [indice.begin || 0, indice.end || -1] : [indice, indice]
      return unless from.is_a?(Integer) && to.is_a?(Integer)

      last = indice.is_a?(Range) && indice.end && indice.exclude_end? ? 0 : 1
      return unless from.between?(-len, len - 1) && to.between?(-len, len - last)

      from += len if from < 0
      to += len if to < 0
      from...[from, to + last].max
    end

    # Returns a new array with values, or nothing, in place of the positions along axis.
    # @!visibility private
    def replace_positions(positions, values, axis)
      source = axis ? self : flatten
      axis = axis ? axis.to_int % ndim : 0
      new_shape = source.ndim == 0 ? [1] : source.shape
      refs = [true] * new_shape.size
      head, tail = [0...positions.begin, positions.end...new_shape[axis]].map do |range|
        refs[axis] = range
        source[*refs]
      end
      parts = [head, values, tail].compact
      new_shape[axis] = parts.sum { |part| part.shape[axis] }
      result = self.class.new(new_shape)
      raise ShapeError, "cannot insert an empty array" if values&.empty? && result.size > size
      result.allocate
      return result if result.send(:concatenate_parts, parts, axis)

      start = 0
      parts.each do |part|
        refs[axis] = start...(start + part.shape[axis])
        result[*refs] = part
        start = refs[axis].end
      end
      result
    end

    # @!visibility private
    def check_axis(axis, ndim = self.ndim)
      unless Integer === axis
        raise ArgumentError, "axis=#{axis} must be Integer"
      end
      a = axis
      if a < 0
        a += ndim
      end
      if a < 0 || a >= ndim
        raise ArgumentError, "axis=#{axis} is invalid"
      end
      a
    end

  end
end
