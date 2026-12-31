# frozen_string_literal: true

require "objspace"
require_relative "test_helper"

class BitTest < Test::Unit::TestCase
  include CumoChildProcess

  dtype = Cumo::Bit

  test dtype do
    assert { dtype < Cumo::NArray }
  end

  procs = [
    [proc { |tp, a| tp[*a] }, ""],
    [proc { |tp, a| tp[*a][true] }, "[true]"],
    [proc { |tp, a| tp[*a][0..-1] }, "[0..-1]"]
  ]
  procs.each do |init, ref|

    test "#{dtype},[0,1,1,0,1,0,0,1]#{ref}" do
      src = [0, 1, 1, 0, 1, 0, 0, 1]
      n = src.size
      a = init.call(dtype, src)

      assert { a == src }
      assert { (a & 0) == [0] * n }
      assert { (a & 1) == src }
      assert { (a | 0) == src }
      assert { (a | 1) == [1] * n }
      assert { (a ^ 0) == src.map { |x| x ^ 0 } }
      assert { (a ^ 1) == src.map { |x| x ^ 1 } }
      assert { ~a == src.map { |x| 1 - x } }

      assert { a.count_true == 4 }
      assert { a.count_false == 4 }
      assert { a.where == [1, 2, 4, 7] }
      assert { a.where2 == [[1, 2, 4, 7], [0, 3, 5, 6]] }
      assert { a.mask(Cumo::DFloat[1, 2, 3, 4, 5, 6, 7, 8]) == [2, 3, 5, 8] }
      assert { !a.all? }
      assert { a.any? }
      assert { !a.none? }
    end
  end

  procs = [
    [proc { |tp, a| tp[*a] }, ""],
    [proc { |tp, a| tp[*a][true, 0..-1] }, "[true,true]"],
  ]
  procs.each do |init, ref|

    test "#{dtype},[[0,1,1,0],[1,0,0,1]]#{ref}" do
      src = [[0, 1, 1, 0], [1, 0, 0, 1]]
      a = init.call(dtype, src)

      assert { a[5] == 0 }
      assert { a[-1] == 1 }
      assert { a[1, 0] == src[1][0] }
      assert { a[1, 1] == src[1][1] }
      assert { a[1, 2] == src[1][2] }
      assert { a[3..4] == [0, 1] }
      assert { a[0, 1..2] == [1, 1] }
      assert { a[0, :*] == src[0] }
      assert { a[1, :*] == src[1] }
      assert { a[:*, 1] == [src[0][1], src[1][1]] }

      assert { a.count_true == 4 }
      assert { a.count_false == 4 }
      assert { a.where == [1, 2, 4, 7] }
      assert { a.where2 == [[1, 2, 4, 7], [0, 3, 5, 6]] }
      assert { a.mask(Cumo::DFloat[[1, 2, 3, 4], [5, 6, 7, 8]]) == [2, 3, 5, 8] }
      assert { !a.all? }
      assert { a.any? }
      assert { !a.none? }
    end

    test "#{dtype},[[0,1,1,0],[1,0,0,1]]#{ref},aset[]=" do
      src = [[0, 1, 1, 0], [1, 0, 0, 1]]

      a = init.call(dtype, src)
      a[5] = 1
      assert { a[5] == 1 }

      a = init.call(dtype, src)
      a[-1] = 0
      assert { a[-1] == 0 }

      a = init.call(dtype, src)
      a[1, 0] = 0
      assert { a[1, 0] == 0 }

      a = init.call(dtype, src)
      a[1, 1] = 1
      assert { a[1, 1] == 1 }

      a = init.call(dtype, src)
      a[1, 2] = 1
      assert { a[1, 2] == 1 }

      a = init.call(dtype, src)
      a[3..4] = [1, 0]
      assert { a[3..4] == [1, 0] }

      a = init.call(dtype, src)
      a[0, 1..2] = [0, 0]
      assert { a[0, 1..2] == [0, 0] }

      a = init.call(dtype, src)
      a[0, :*] = [1, 0, 0, 1]
      assert { a[0, :*] == [1, 0, 0, 1] }

      a = init.call(dtype, src)
      a[1, :*] = [0, 1, 1, 0]
      assert { a[1, :*] == [0, 1, 1, 0] }

      a = init.call(dtype, src)
      a[:*, 1] = [0, 1]
      assert { a[:*, 1] == [0, 1] }

      a = init.call(dtype, src)
      a[5] = dtype.cast(1)
      assert { a[5] == 1 }
      assert { a[5] == dtype.cast(1) }

      a = init.call(dtype, src)
      a[1, 0] = dtype.cast(0)
      assert { a[1, 0] == 0 }
      assert { a[1, 0] == dtype.cast(0) }

      a = init.call(dtype, src)
      a[3..4] = dtype.cast([1, 0])
      assert { a[3..4] == [1, 0] }
      assert { a[3..4] == dtype.cast([1, 0]) }

      a = init.call(dtype, src)
      a[:*, 1] = dtype.cast([0, 1])
      assert { a[:*, 1] == [0, 1] }
      assert { a[:*, 1] == dtype.cast([0, 1]) }
    end
  end

  procs = [
    [proc{|tp,a| tp[*a] },""],
  ]
  procs.each do |init, ref|

    test "#{dtype},[]#{ref}" do
      src = []
      n = src.size
      a = init.call(dtype, src)

      assert { a == src }
      assert { (a & 0) == [0] * n }
      assert { (a & 1) == src }
      assert { (a | 0) == src }
      assert { (a | 1) == [1] * n }
      assert { (a ^ 0) == src.map {|x| x ^ 0 } }
      assert { (a ^ 1) == src.map {|x| x ^ 1 } }
      assert { ~a == src.map {|x| 1 - x } }

      assert { a.count_true == 0 }
      assert { a.count_false == 0 }
      assert { a.where == [] }
      assert { a.where2 == [[], []] }
      assert { a.mask(Cumo::DFloat[]) == [] }
      assert { a.all? }
      assert { !a.any? }
      assert { a.none? }
    end

  end

  # The answer followed the number of arguments, which counts a keyword that
  # only restates a default, so writing one turned false into a zero-dimensional
  # Bit. That Bit is truthy whatever it holds, so the answer read as true.
  test "the documented defaults answer what leaving them out answers" do
    a = Cumo::Bit[1, 1, 0]

    assert_equal(false, a.all?)
    assert_equal(false, a.all?(axis: nil))
    assert_equal(false, a.all?(keepdims: false))
    assert_equal(false, a.all?(axis: nil, keepdims: false))
    assert_equal(true,  a.any?)
    assert_equal(true,  a.any?(axis: nil))
    assert_equal(true,  a.any?(nan: false))
    assert_equal(false, a.none?)
    assert_equal(false, a.none?(axis: nil))

    # Naming axes still asks for an array, whatever rank it leaves, which is
    # what Numo answers too.
    assert_equal([], a.all?(axis: 0).shape)
    assert_equal([0], a.all?(axis: 0).to_a)
    assert_equal([0], a.all?(keepdims: true).to_a)

    b = Cumo::Bit[[1, 1], [1, 0]]
    assert_equal([], b.all?(axis: [0, 1]).shape)
    assert_equal([1, 0], b.all?(axis: 0).to_a)
  end

  test "a reduction over an empty Bit answers its identity" do
    e = Cumo::Bit.new(0, 3)

    # == rather than a bare assert: a zero-dimensional Bit is truthy whatever
    # it holds, so a truthiness test would pass on the wrong type.
    assert { e.all? == true }
    assert { e.any? == false }
    assert { e.none? == true }
    assert { Cumo::Bit[].all? == true }
    assert { e.all?(axis: nil) == true }
    assert { e.all?(keepdims: false) == true }
    assert { e.any?(axis: nil) == false }
    assert { e.count_true.is_a?(Cumo::UInt64) }
    assert { e.count_true == 0 }
    assert { e.count_false == 0 }

    # The axes that are not reduced keep their length, so reducing the empty
    # one leaves three answers and reducing the other leaves none. numpy reads
    # np.ones((0, 3), bool).all(axis: 0) the same way.
    assert { e.all?(axis: 0).to_a == [1, 1, 1] }
    assert { e.any?(axis: 0).to_a == [0, 0, 0] }
    assert { e.none?(axis: 0).to_a == [1, 1, 1] }
    assert { e.count_true(axis: 0).to_a == [0, 0, 0] }
    assert { e.count_false(axis: 0).to_a == [0, 0, 0] }
    assert { e.all?(axis: 1).shape == [0] }
    assert { e.all?(keepdims: true).to_a == [[1]] }
    assert { e.all?(axis: 0, keepdims: true).to_a == [[1, 1, 1]] }
    assert { Cumo::Bit.new(3, 0).all?(axis: 1).to_a == [1, 1, 1] }

    # An index array makes a view the reduction gathers before it reads.
    v = Cumo::Bit.new(8).fill(1)[Cumo::Int32.new(0)]
    assert { v.all? == true }
    assert { v.any? == false }
    assert { v.count_true == 0 }
  end

  # An empty list names no axis. Numo reduces every axis for one, which is what
  # cumo does too; numpy reads an empty tuple the other way and reduces none.
  test "an empty axis list answers what naming no axis answers" do
    a = Cumo::Bit[1, 1, 0]
    b = Cumo::Bit[[1, 1], [1, 0]]

    assert_equal(false, a.all?(axis: []))
    assert_equal(true,  a.any?(axis: []))
    assert_equal(false, a.none?(axis: []))
    assert_equal(false, b.all?(axis: []))

    # keepdims leaves an axis to index, so this one still answers an array.
    assert_equal([0], a.all?(axis: [], keepdims: true).to_a)

    e = Cumo::Bit.new(0, 3)
    assert_equal(true, e.all?(axis: []))
    assert_equal(false, e.any?(axis: []))
    assert_equal([[1]], e.all?(axis: [], keepdims: true).to_a)
  end

  test "a reduction over an empty Bit reserves nothing where it answers a value" do
    omit("needs the memory pool to count with") unless Cumo::CUDA::MemoryPool.enabled?
    omit_unless_total_bytes_counts_arrays
    e = Cumo::Bit.new(0, 3)
    grew = lambda do |work|
      GC.start
      Cumo::CUDA::MemoryPool.free_all_blocks
      before = Cumo::CUDA::MemoryPool.total_bytes
      work.call
      Cumo::CUDA::Runtime.cudaDeviceSynchronize
      Cumo::CUDA::MemoryPool.total_bytes - before
    end

    assert_equal(0, grew.call(-> { e.all? }), "all?")
    assert_equal(0, grew.call(-> { e.any? }), "any?")
    assert_equal(0, grew.call(-> { e.none? }), "none?")
    assert_equal(0, grew.call(-> { e.all?(axis: []) }), "all? axis []")

    # These answer an array, so one has to be made whatever it holds.
    assert_operator(grew.call(-> { e.all?(axis: 0) }), :>, 0, "all? axis 0")
    assert_operator(grew.call(-> { e.all?(keepdims: true) }), :>, 0, "all? keepdims")
  end

  test "an empty Bit is told about an argument it cannot take" do
    e = Cumo::Bit.new(0, 3)

    assert_raise(Cumo::NArray::DimensionError) { e.all?(axis: 99) }
    assert_raise(Cumo::NArray::DimensionError) { e.any?(axis: 99) }
    assert_raise(Cumo::NArray::DimensionError) { e.count_true(axis: 99) }
    assert_raise(ArgumentError) { e.all?(bogus: 1) }

    # These have no identity to answer an empty receiver with.
    assert_raise(Cumo::NArray::ShapeError) { e.mean }
    assert_raise(Cumo::NArray::ShapeError) { e.var }
  end

  # A child, because the failure this guards against is a segmentation fault:
  # ndloop hands a host loop an array with no elements rather than skipping it.
  test "the host loop count of an empty Bit is answered before the loop" do
    script = <<~'RUBY'
      require "cumo/narray"
      print [Cumo::Bit.new(0, 3).count_true_cpu,
             Cumo::Bit.new(0, 3).count_true_cpu(axis: 0)].inspect
    RUBY
    assert_equal("[0, 0]", run_child(script))
    assert_equal("[0, 0]", run_child(script, env: { "CUMO_COMPATIBLE_MODE" => "ON" }))
  end

  test "store to view" do
    n = 14
    x = Cumo::Bit.zeros(n + 2, n + 2, 3)
    ~(x[1..-2, 1..-2, 0].inplace)
    assert { x.where.size == n * n }

    x1 = Cumo::Bit.ones(n, n)
    x0 = Cumo::Bit.zeros(n, n)
    y0 = Cumo::Bit.zeros(n + 2, n + 2)
    x = Cumo::NArray.dstack([x1, x0, x0])
    y = Cumo::NArray.dstack([y0, y0, y0])
    y[1..-2, 1..-2, true] = x
    assert { (~y[1..-2, 1..-2, 0]).where.size == 0 }
    assert { y[true, true, 1].where.size == 0 }
  end

  test "assign nil" do
    x = Cumo::RObject.cast([1, 2, 3])
    x[Cumo::Bit.cast([0, 1, 0])] = nil
    assert { x.to_a == [1, nil, 3] }
  end

  test "store a Range element once" do
    assert_equal([0] + [1] * 63, Cumo::Bit.cast([(0...64)]).to_a)
  end

  test "store fills every slot after a Range" do
    assert_equal([1, 0, 1, 0], Cumo::Bit.cast([1, 0...2, 0]).to_a)
    assert_equal([0, 1, 0, 0], Cumo::Bit.ones(4).store([(0...2), 0, 0]).to_a)
  end

  test "store a Range does not write past the destination" do
    a = Cumo::Bit.new(128)
    a.store(0)
    a[0...64].store([(0...64)])
    assert_equal(0, a[64].to_a.first)
  end

  bits = proc { |n| (0...n).map { |i| (i * 7 + 3) % 5 == 0 ? 1 : 0 } }

  [31, 32, 33, 63, 64, 65, 1000].each do |n|
    test "count_true counts a whole array of #{n}" do
      src = bits.call(n)
      a = Cumo::Bit.cast(src)
      assert { a.count_true == src.count(1) }
      assert { a.count_false == src.count(0) }
    end

    test "count_true counts a view of #{n} that starts mid-word" do
      src = bits.call(n)
      a = Cumo::Bit.cast(src)
      [1, 5, 30].each do |off|
        assert { a[off..-1].count_true == src[off..-1].count(1) }
        assert { a[off..-1].count_false == src[off..-1].count(0) }
      end
    end

    test "count_true counts a view of #{n} that is not contiguous" do
      src = bits.call(n)
      a = Cumo::Bit.cast(src)
      [2, 3, 7].each do |step|
        want = (0...n).step(step).map { |i| src[i] }
        assert { a[(0...n).step(step)].count_true == want.count(1) }
        assert { a[(0...n).step(step)].count_false == want.count(0) }
      end
      assert { a[(n - 1).step(0, -1)].count_true == src[1..-1].count(1) }
      idx = (0...n).select { |i| i % 11 == 4 }
      assert { a[idx].count_true == idx.count { |i| src[i] == 1 } }
      assert { a[idx].count_false == idx.count { |i| src[i] == 0 } }
    end
  end

  test "count_true reduces along an axis across word boundaries" do
    rows = 5
    cols = 70
    src = (0...rows).map { |r| bits.call(cols).rotate(r) }
    a = Cumo::Bit.cast(src)
    assert_equal(src.map { |row| row.count(1) }, a.count_true(axis: 1).to_a)
    assert_equal(src.map { |row| row.count(0) }, a.count_false(axis: 1).to_a)
    assert_equal(src.transpose.map { |col| col.count(1) }, a.count_true(axis: 0).to_a)
    assert_equal(src.transpose.map { |col| col.count(1) }, a.transpose.count_true(axis: 1).to_a)
    assert { a.count_true == src.flatten.count(1) }
  end

  # A Bit count ran its whole loop once per output element, so both an axis
  # reduction and a view ndloop cannot flatten cost a kernel launch per row.
  # The reduce axis is addressed in the kernel now, which is what the layouts
  # below check: each row of a column slice starts at a different bit of its
  # word, and a stepped or indexed row is not a run of bits at all.
  test "count_true reduces a view along an axis" do
    rows = 9
    cols = 37
    src = (0...rows).map { |r| bits.call(cols * 2).rotate(r) }
    a = Cumo::Bit.cast(src)

    slice = a[true, 0...cols]
    want = src.map { |row| row[0, cols] }
    assert_equal(want.map { |row| row.count(1) }, slice.count_true(axis: 1).to_a)
    assert_equal(want.map { |row| row.count(0) }, slice.count_false(axis: 1).to_a)
    assert_equal(want.transpose.map { |col| col.count(1) }, slice.count_true(axis: 0).to_a)
    assert_equal(want.flatten.count(1), slice.count_true.to_i)

    stepped = a[true, (0...(cols * 2)).step(3)]
    want = src.map { |row| (0...(cols * 2)).step(3).map { |i| row[i] } }
    assert_equal(want.map { |row| row.count(1) }, stepped.count_true(axis: 1).to_a)
    assert_equal(want.map { |row| row.count(0) }, stepped.count_false(axis: 1).to_a)
    assert_equal(want.flatten.count(1), stepped.count_true.to_i)

    idx = (0...(cols * 2)).select { |i| i % 5 == 2 }
    picked = a[true, idx]
    want = src.map { |row| idx.map { |i| row[i] } }
    assert_equal(want.map { |row| row.count(1) }, picked.count_true(axis: 1).to_a)
    assert_equal(want.transpose.map { |col| col.count(1) }, picked.count_true(axis: 0).to_a)
    assert_equal(want.flatten.count(1), picked.count_true.to_i)
  end

  test "count_true reduces three dimensions over any set of axes" do
    shape = [4, 5, 66]
    src = bits.call(shape.inject(:*))
    a = Cumo::Bit.cast(src).reshape(*shape)

    [[0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]].each do |axis|
      kept = (0...3).to_a - axis
      counts = Hash.new(0)
      shape[0].times do |i|
        shape[1].times do |j|
          shape[2].times do |k|
            next unless src[(i * shape[1] + j) * shape[2] + k] == 1
            counts[kept.map { |d| [i, j, k][d] }] += 1
          end
        end
      end
      want = kept.map { |d| shape[d] }
                 .inject([[]]) { |acc, n| acc.flat_map { |p| (0...n).map { |v| p + [v] } } }
                 .map { |key| counts[key] }
      assert_equal(want, a.count_true(axis: axis).flatten.to_a, "axis #{axis.inspect}")
    end
  end

  # An elementwise Bit operation on views whose axes are out of order is walked
  # along memory rather than along its shape.
  test "elementwise operations on Bit views with axes out of order" do
    src_a = bits.call(7 * 66)
    src_b = bits.call(7 * 66).rotate(5)
    a = Cumo::Bit.cast(src_a).reshape(66, 7).transpose
    b = Cumo::Bit.cast(src_b).reshape(66, 7).transpose
    ac = a.copy
    bc = b.copy
    assert_equal((ac & bc).to_a, (a & b).to_a)
    assert_equal((ac | bc).to_a, (a | b).to_a)
    assert_equal((~ac).to_a, (~a).to_a)
    d = Cumo::Bit.new(66, 7).fill(0).transpose
    d.store(b)
    assert_equal(bc.to_a, d.to_a)
    d.fill(1)
    assert_equal(7 * 66, Integer(d.count_true))
    three = Cumo::Bit.cast(bits.call(3 * 4 * 5)).reshape(5, 4, 3).transpose(2, 0, 1)
    assert_equal((three.copy & three.copy).to_a, (three & three).to_a)
    assert_equal([3, 5, 4], (three & three).shape)
  end

  # A short row shares a block with other rows, and the group of threads a row
  # gets shrinks with its length. Every group size from one thread up to a
  # whole block, with row counts that leave a block a partial tail.
  test "count_true, all? and any? along short rows" do
    [1, 2, 3, 31, 32, 33, 64, 65, 100, 257].each do |cols|
      [1, 3, 1030].each do |rows|
        src = (0...rows).map { |r| bits.call(cols).rotate(r) }
        a = Cumo::Bit.cast(src)
        assert_equal(src.map { |row| row.count(1) }, a.count_true(axis: 1).to_a, "count_true #{rows}x#{cols}")
        assert_equal(src.map { |row| row.count(0) }, a.count_false(axis: 1).to_a, "count_false #{rows}x#{cols}")
        assert_equal(src.map { |row| row.all?(1) ? 1 : 0 }, a.all?(axis: 1).to_a, "all? #{rows}x#{cols}")
        assert_equal(src.map { |row| row.any?(1) ? 1 : 0 }, a.any?(axis: 1).to_a, "any? #{rows}x#{cols}")
        assert_equal(src.map { |row| row.count(1).fdiv(cols) }, a.mean(axis: 1).to_a, "mean #{rows}x#{cols}")
      end
    end
  end

  # Few outputs and a long axis leave the grid one block per output, so the
  # count runs the axis in chunks and combines them in a second pass. 200000
  # bits is past the point where that starts.
  test "count_true splits a long axis across blocks" do
    rows = 2
    cols = 200_003
    src = bits.call(rows * cols)
    a = Cumo::Bit.cast(src).reshape(rows, cols)
    want = (0...rows).map { |r| src[r * cols, cols].count(1) }
    assert_equal(want, a.count_true(axis: 1).to_a)
    assert_equal(want.map { |c| cols - c }, a.count_false(axis: 1).to_a)
    assert_equal(src.count(1), a.count_true.to_i)
    assert_equal(src.count(1), a[true, 1...cols].count_true.to_i + a[true, 0].count_true.to_i)
  end

  # all? and any? had the same loop as the count, one launch per output element,
  # and they answer a Bit rather than a number. Both reduce a whole axis now,
  # which is why the patterns here have their odd element out at either end.
  test "all? and any? reduce along an axis" do
    rows = 6
    cols = 70
    [->(r, c) { 1 },
     ->(r, c) { 0 },
     ->(r, c) { c == cols - 1 && r.even? ? 0 : 1 },
     ->(r, c) { c.zero? && r.odd? ? 1 : 0 },
     ->(r, c) { (r + c) % 3 == 0 ? 1 : 0 }].each_with_index do |gen, k|
      src = (0...rows).map { |r| (0...cols).map { |c| gen.call(r, c) } }
      a = Cumo::Bit.cast(src)
      at = "pattern #{k}"

      assert_equal(src.map { |row| row.all?(1) ? 1 : 0 }, a.all?(axis: 1).to_a, "#{at} all? axis 1")
      assert_equal(src.map { |row| row.any?(1) ? 1 : 0 }, a.any?(axis: 1).to_a, "#{at} any? axis 1")
      assert_equal(src.map { |row| row.any?(1) ? 0 : 1 }, a.none?(axis: 1).to_a, "#{at} none? axis 1")
      assert_equal(src.transpose.map { |col| col.all?(1) ? 1 : 0 }, a.all?(axis: 0).to_a, "#{at} all? axis 0")
      assert_equal(src.transpose.map { |col| col.any?(1) ? 1 : 0 }, a.any?(axis: 0).to_a, "#{at} any? axis 0")

      assert_equal(src.flatten.all?(1), a.all?, "#{at} all?")
      assert_equal(src.flatten.any?(1), a.any?, "#{at} any?")
      assert_equal(!src.flatten.any?(1), a.none?, "#{at} none?")

      slice = a[true, 1...(cols - 1)]
      want = src.map { |row| row[1, cols - 2] }
      assert_equal(want.map { |row| row.all?(1) ? 1 : 0 }, slice.all?(axis: 1).to_a, "#{at} view all?")
      assert_equal(want.map { |row| row.any?(1) ? 1 : 0 }, slice.any?(axis: 1).to_a, "#{at} view any?")
      assert_equal(want.flatten.any?(1), slice.any?, "#{at} view any? of the whole")
    end
  end

  # A [:sum, true] mark names the axes without passing an argument, and the
  # reduction read argc to tell whether it had been given one. A mark that left
  # an axis behind reached rb_bug, which aborts the interpreter.
  test "all?, any? and none? take axes from a reduce mark" do
    rows = 4
    cols = 6
    [->(r, c) { 1 },
     ->(r, c) { 0 },
     ->(r, c) { (r + c) % 3 == 0 ? 1 : 0 },
     ->(r, c) { c == cols - 1 && r.even? ? 0 : 1 },
     ->(r, c) { r.zero? ? 1 : 0 }].each_with_index do |gen, k|
      src = (0...rows).map { |r| (0...cols).map { |c| gen.call(r, c) } }
      down = src.transpose
      a = Cumo::Bit.cast(src)
      at = "pattern #{k}"

      assert_equal(down.map { |col| col.all?(1) ? 1 : 0 }, a[:sum, true].all?.to_a, "#{at} all? mark on axis 0")
      assert_equal(down.map { |col| col.any?(1) ? 1 : 0 }, a[:sum, true].any?.to_a, "#{at} any? mark on axis 0")
      assert_equal(down.map { |col| col.any?(1) ? 0 : 1 }, a[:sum, true].none?.to_a, "#{at} none? mark on axis 0")
      assert_equal(src.map { |row| row.all?(1) ? 1 : 0 }, a[true, :sum].all?.to_a, "#{at} all? mark on axis 1")
      assert_equal(src.map { |row| row.any?(1) ? 1 : 0 }, a[true, :sum].any?.to_a, "#{at} any? mark on axis 1")
      assert_equal(src.map { |row| row.any?(1) ? 0 : 1 }, a[true, :sum].none?.to_a, "#{at} none? mark on axis 1")

      # A mark that covers every axis leaves nothing, which is the boolean.
      assert_equal(src.flatten.all?(1), a[:sum, :sum].all?, "#{at} all? mark on both axes")
      assert_equal(src.flatten.any?(1), a[:sum, :sum].any?, "#{at} any? mark on both axes")
      assert_equal(!src.flatten.any?(1), a[:sum, :sum].none?, "#{at} none? mark on both axes")
      assert_equal(src.flatten.all?(1), a.flatten[:sum].all?, "#{at} all? mark on the only axis")

      # A view carrying an index array reaches the reduction through a copy, and
      # keepdims still comes from the argument.
      picked = [src[1], src[0]].transpose
      assert_equal(picked.map { |col| col.all?(1) ? 1 : 0 }, a[[1, 0], true][:sum, true].all?.to_a, "#{at} all? mark on an index view")
      assert_equal([down.map { |col| col.all?(1) ? 1 : 0 }], a[:sum, true].all?(keepdims: true).to_a, "#{at} all? mark with keepdims")

      # An axis argument that covers every axis keeps answering a Bit.
      assert_equal([], a.all?(axis: [0, 1]).shape, "#{at} all? axis 0 and 1")
      assert_equal(src.flatten.all?(1) ? 1 : 0, a.all?(axis: [0, 1]).to_a.first, "#{at} all? axis 0 and 1 value")
    end
  end

  # An operand whose rows are runs of bits but which sit apart -- a column slice
  # -- was read one bit at a time through the indexer, two runtime divisions an
  # element, while the output took whole words from one thread each. The word is
  # gathered from the operand's own rows now. A row length that is not a whole
  # number of words makes a word straddle two rows, which is the case that has
  # to come out right.
  test "Bit elementwise ops take a word from a view whose rows are runs" do
    [[5, 70], [9, 37], [7, 31], [4, 96], [2, 33], [3, 200]].each do |rows, cols|
      wide = cols * 2
      s1 = (0...(rows * wide)).map { |i| (i * 7 + 3) % 5 == 0 ? 1 : 0 }
      s2 = (0...(rows * wide)).map { |i| (i * 3 + 1) % 4 == 0 ? 1 : 0 }
      a = Cumo::Bit.cast(s1).reshape(rows, wide)
      b = Cumo::Bit.cast(s2).reshape(rows, wide)
      take = ->(src, off) { (0...rows).map { |r| (0...cols).map { |c| src[r * wide + off + c] } } }
      zip = ->(x, y, &op) { x.zip(y).map { |u, v| u.zip(v).map { |m, n| op.call(m, n) } } }

      [0, 1].each do |off|
        va = a[true, off...(off + cols)]
        vb = b[true, off...(off + cols)]
        wa = take.call(s1, off)
        wb = take.call(s2, off)
        at = "#{rows}x#{cols} off #{off}"

        dst = Cumo::Bit.new(rows, cols).fill(1)
        dst.store(va)
        assert_equal(wa, dst.to_a, "#{at} store")
        assert_equal(wa, va.copy.to_a, "#{at} copy")
        assert_equal(wa.map { |row| row.map { |v| 1 - v } }, (~va).to_a, "#{at} not")
        assert_equal(zip.call(wa, wb) { |u, v| u & v }, (va & vb).to_a, "#{at} and")
        assert_equal(zip.call(wa, wb) { |u, v| u | v }, (va | vb).to_a, "#{at} or")
        assert_equal(zip.call(wa, wb) { |u, v| u ^ v }, (va ^ vb).to_a, "#{at} xor")
        assert_equal(wa.flatten.count(1), va.count_true.to_i, "#{at} count_true")
      end
    end
  end

  test "Bit elementwise ops keep the bit-at-a-time path for a scattered operand" do
    n = 96
    src = (0...(n * n)).map { |i| (i * 7 + 3) % 5 == 0 ? 1 : 0 }
    a = Cumo::Bit.cast(src).reshape(n, n)
    at = ->(i, j) { src[i * n + j] }

    t = a.transpose
    assert_equal((0...n).map { |i| (0...n).map { |j| at.call(j, i) } }, t.copy.to_a, "transposed copy")
    assert_equal((0...n).map { |i| (0...n).map { |j| at.call(j, i) ^ at.call(i, j) } }, (t ^ a).to_a, "transposed xor")

    step = a[true, (0...n).step(2)]
    assert_equal((0...n).map { |i| (0...n).step(2).map { |j| at.call(i, j) } }, step.copy.to_a, "stepped copy")

    idx = (0...n).to_a.rotate(7)
    picked = a[true, idx]
    assert_equal((0...n).map { |i| idx.map { |j| at.call(i, j) } }, picked.copy.to_a, "indexed copy")
  end

  # A view whose rows are each a run of bits but sit apart -- a column slice --
  # is not flat over the whole reduce group, and the fold within a row was given
  # up along with it. These rows start at a different bit of their word from one
  # another and do not end on a word boundary, which is what the fold has to
  # carry now.
  test "count_true folds words within a row of a view it cannot flatten" do
    [[9, 37], [5, 32], [7, 31], [4, 96], [3, 200]].each do |rows, cols|
      src = (0...rows).map { |r| bits.call(cols * 2).rotate(r * 3) }
      a = Cumo::Bit.cast(src)
      slice = a[true, 0...cols]
      want = src.map { |row| row[0, cols] }.flatten
      at = "#{rows}x#{cols}"

      assert_equal(want.count(1), slice.count_true.to_i, "#{at} count_true")
      assert_equal(want.count(0), slice.count_false.to_i, "#{at} count_false")
      assert_equal(want.count(1), slice.count_true(axis: [0, 1]).to_i, "#{at} both axes")
      assert_equal(want.all? { |v| v == 1 }, slice.all?, "#{at} all?")
      assert_equal(want.any? { |v| v == 1 }, slice.any?, "#{at} any?")
    end
  end

  test "count_true folds words within the trailing axes of a 3-D view" do
    rows, mid, cols = 4, 5, 66
    wide = cols * 2
    src = bits.call(rows * mid * wide)
    a = Cumo::Bit.cast(src).reshape(rows, mid, wide)[true, true, 0...cols]
    at = ->(i, j, k) { src[(i * mid + j) * wide + k] }

    want = (0...rows).map do |i|
      (0...mid).sum { |j| (0...cols).count { |k| at.call(i, j, k) == 1 } }
    end
    assert_equal(want, a.count_true(axis: [1, 2]).to_a)
    assert_equal(want.sum, a.count_true.to_i)
    assert_equal(want.map { |c| mid * cols - c }, a.count_false(axis: [1, 2]).to_a)
  end

  # A reduction addresses its operands itself, so mulsum makes one that carries
  # an index array contiguous first -- with a copy that moves whole bytes, where
  # a Bit element is one bit. The sum came out of the wrong bits.
  test "mulsum over an indexed Bit operand reads the bits it was given" do
    n = 12
    src = (0...n).map { |i| i % 3 == 1 ? 1 : 0 }
    a = Cumo::SFloat.new(n).seq(1)
    b = Cumo::Bit.cast(src)

    assert_equal(src.each_index.sum { |i| (i + 1) * src[i] }.to_f, Float(a.mulsum(b)))

    [[1, 4, 7, 10], [0, 1, 2], [11, 10, 9], [4, 4, 4]].each do |idx|
      want = idx.sum { |i| (i + 1) * src[i] }.to_f
      at = "idx #{idx.inspect}"
      assert_equal(idx.map { |i| src[i] }, b[idx].to_a, "#{at} view")
      assert_equal(want, Float(a[idx].mulsum(b[idx])), at)
      assert_equal(want, Float(a[idx].mulsum(b[idx].copy)), "#{at} copied")
    end
  end

  test "NArray#copy of a Bit copies bits, not bytes" do
    src = (0...40).map { |i| i % 3 == 1 ? 1 : 0 }
    b = Cumo::Bit.cast(src)
    na_copy = Cumo::NArray.instance_method(:copy)
    assert_equal(src, na_copy.bind(b).call.to_a)
    idx = (0...40).select { |i| i % 7 == 2 }
    assert_equal(idx.map { |i| src[i] }, na_copy.bind(b[idx]).call.to_a)
    assert_equal(src[5, 20], na_copy.bind(b[5...25]).call.to_a)
  end

  test "all? and any? split a long axis across blocks" do
    rows = 2
    cols = 200_003
    [[cols - 1, 0], [0, 1]].each do |flip, fill|
      src = (0...rows).map { |r| a = Array.new(cols, fill); a[flip] = 1 - fill; a }
      a = Cumo::Bit.cast(src)
      assert_equal(src.map { |row| row.all?(1) ? 1 : 0 }, a.all?(axis: 1).to_a, "fill #{fill}")
      assert_equal(src.map { |row| row.any?(1) ? 1 : 0 }, a.any?(axis: 1).to_a, "fill #{fill}")
      assert_equal(src.flatten.all?(1), a.all?, "fill #{fill} whole")
      assert_equal(src.flatten.any?(1), a.any?, "fill #{fill} whole")
    end
  end

  # A short array takes one block of the compaction and ends inside a word.
  # 4096 elements is one block's range, so the long ones take several and
  # straddle their edges.
  [1, 31, 33, 100, 4097, 8192, 8193, 12_289, 100_003].each do |n|
    patterns = {
      "all true" => proc { |i| 1 },
      "all false" => proc { |i| 0 },
      "sparse" => proc { |i| i % 97 == 3 ? 1 : 0 },
      "mixed" => proc { |i| (i * 7 + i / 13) % 3 == 0 ? 1 : 0 }
    }
    patterns.each do |kind, gen|
      test "where and mask over #{n} #{kind} bits" do
        src = (0...n).map { |i| gen.call(i) }
        a = Cumo::Bit.cast(src)
        f = Cumo::SFloat.new(n).seq
        ones = (0...n).select { |i| src[i] == 1 }
        zeros = (0...n).select { |i| src[i].zero? }
        assert_equal(ones, a.where.to_a)
        assert_equal([ones, zeros], a.where2.map(&:to_a))
        assert_equal(ones.map(&:to_f), f[a].to_a)
        assert_equal(ones.size, a.count_true[0])
      end
    end

    test "where and mask over a view of #{n} bits" do
      src = (0...(2 * n + 33)).map { |i| (i * 5 + 2) % 4 == 0 ? 1 : 0 }
      a = Cumo::Bit.cast(src)
      f = Cumo::SFloat.new(2 * n + 33).seq
      [2, 3].each do |st|
        r = (0...(2 * n)).step(st)
        want = r.each_with_index.select { |j, _| src[j] == 1 }.map { |_, k| k }
        assert_equal(want, a[r].where.to_a)
        assert_equal(want.map { |k| (k * st).to_f }, f[r][a[r]].to_a)
      end
      [1, 5, 33].each do |off|
        want = (0...n).select { |i| src[off + i] == 1 }
        assert_equal(want, a[off...(off + n)].where.to_a)
        assert_equal(want.map { |i| (off + i).to_f }, f[off...(off + n)][a[off...(off + n)]].to_a)
      end
      rev = (2 * n - 1).step(0, -1)
      assert_equal((0...(2 * n)).select { |k| src[2 * n - 1 - k] == 1 }, a[rev].where.to_a)
    end
  end

  test "where and mask over a multi-dimensional mask" do
    r, c = 70, 1000
    src = (0...(r * c)).map { |i| (i * 3 + 1) % 5 == 0 ? 1 : 0 }
    a = Cumo::Bit.cast(src).reshape(r, c)
    f = Cumo::DFloat.new(r * c).seq.reshape(r, c)
    ones = (0...(r * c)).select { |i| src[i] == 1 }
    assert_equal(ones, a.where.to_a)
    assert_equal(ones.map(&:to_f), f[a].to_a)
    t = (0...(r * c)).select { |k| src[(k % r) * c + k / r] == 1 }
    assert_equal(t, a.transpose.where.to_a)
    assert_equal(t.map { |k| ((k % r) * c + k / r).to_f }, f.transpose[a.transpose].to_a)
  end

  # An Int32 holds positions only up to 2**31 - 1, and where kept it up to
  # 2**32 elements, so a position past that came back negative.
  test "where switches to Int64 once a position no longer fits an Int32" do
    omit_unless_room(2)
    [[2**31, Cumo::Int32], [2**31 + 1, Cumo::Int64]].each do |n, klass|
      b = Cumo::Bit.zeros(n)
      b[5] = 1
      b[n - 1] = 1
      w = b.where
      assert_equal(klass, w.class, "#{n} bits")
      assert_equal([5, n - 1], w.to_a, "#{n} bits")
    end
  end

  test "where and mask over short rows indexed on the inner axis" do
    src = (0...64).map { |i| (i * 5 + 3) % 7 < 3 ? 1 : 0 }
    cols = [7, 0, 3, 5]
    want = (0...8).flat_map { |r| cols.map { |c| src[r * 8 + c] } }
    vals = (0...8).flat_map { |r| cols.map { |c| (r * 8 + c).to_f } }
    ones = want.each_index.select { |i| want[i] == 1 }
    zeros = want.each_index.select { |i| want[i].zero? }
    v = Cumo::Bit.cast(src).reshape(8, 8)[true, cols]
    f = Cumo::DFloat.new(8, 8).seq[true, cols]
    assert_equal(ones, v.where.to_a)
    assert_equal([ones, zeros], v.where2.map(&:to_a))
    assert_equal(ones.map { |k| vals[k] }, f[v].to_a)
    assert_equal(ones.map(&:to_f), Cumo::DFloat.new(8, 4).seq[v].to_a)
    assert_equal(ones.map { |k| vals[k] }, f[Cumo::Bit.cast(want).reshape(8, 4)].to_a)
  end

  # The mask and the values each come in any layout. A contiguous mask is read
  # where it lies, which here starts in the middle of a word.
  test "where, where2 and mask over every pair of layouts" do
    layouts = {
      "contiguous" => [[4, 5, 300], ->(a) { a[1..3, false] }],
      "transposed" => [[300, 3, 5], ->(a) { a.transpose(1, 2, 0) }],
      "reversed" => [[3, 5, 300], lambda(&:reverse)],
      "column slice" => [[3, 5, 333], ->(a) { a[true, true, 30..-4] }],
      "stepped" => [[5, 5, 899], ->(a) { a[(0..-1) % 2, true, (0..-1) % 3] }],
      "indexed" => [[4, 5, 301], ->(a) { a[[3, 0, 2], true, (0...300).map { |i| (i * 7 + 2) % 301 }] }]
    }
    from = ->(type, base) { type.cast((0...base.inject(:*)).to_a).reshape(*base) }
    values = layouts.flat_map do |of, (base, view)|
      [from[Cumo::Int32, base], from[Cumo::RObject, base], (from[Cumo::Int32, base] % 3).eq(0)].map do |a|
        v = view.call(a)
        ["#{of} #{a.class}", v, v.to_a.flatten]
      end
    end
    layouts.each do |at, (base, view)|
      mask = view.call(Cumo::Bit.cast(bits.call(base.inject(:*))).reshape(*base))
      flags = mask.to_a.flatten
      ones, zeros = flags.each_index.partition { |i| flags[i] == 1 }
      assert_equal(ones, mask.where.to_a, at)
      assert_equal([ones, zeros], mask.where2.map(&:to_a), at)
      values.each do |of, v, elements|
        assert_equal(elements.values_at(*ones), mask.mask(v).to_a, "#{at} mask of #{of}")
      end
    end
  end

  # The kernels are written out up to 8 dimensions, and take the rest in a loop.
  test "where and mask over ten dimensions that do not fold into fewer" do
    src = bits.call(1024)
    a = Cumo::Bit.cast(src).reshape(*[2] * 10)
    v = Cumo::Int32.new(*[2] * 10).seq
    order = (0...1024).map { |i| format("%010b", i).reverse.to_i(2) }
    ones = src.each_index.select { |i| src[i] == 1 }
    turned = order.each_index.select { |i| src[order[i]] == 1 }
    assert_equal(turned, a.transpose.where.to_a)
    assert_equal(ones.map { |i| order[i] }, v.transpose[a].to_a)
    assert_equal(turned, v[a.transpose].to_a)
    assert_equal(turned.map { |i| order[i] }, v.transpose[a.transpose].to_a)
  end

  # There are 1024 blocks at most. Past what they take in one round of chunks
  # each takes more, and the last ones can be left with none.
  test "where, where2 and mask over more bits than one round of every block" do
    full = 4096 * 1024
    [full, full + 1, 2 * full + 4097].each do |n|
      seq = Cumo::Int32.new(n + 5).seq
      every_third = (seq % 3).eq(0)
      k = Cumo::Int32.new(n).seq
      [[0, k * 3, k + k / 2 + 1], [5, k * 3 + 1, k + (k + 1) / 2]].each do |off, ones, zeros|
        a = every_third[off...(off + n)]
        v = seq[off...(off + n)]
        got = [a.where, *a.where2, v[a] - off]
        count = (n + (off.zero? ? 2 : 1)) / 3
        want = [ones, ones, zeros, ones].zip([count, count, n - count, count])
        got.zip(want).each_with_index do |(g, (w, size)), i|
          assert_equal(size, g.size, "#{n} bits from #{off}, #{i}")
          assert_true(g.eq(w[0...size]).all?, "#{n} bits from #{off}, #{i}")
        end
      end
    end
  end

  test "where, where2 and mask over one bit from the middle of a word" do
    omit "compatible mode answers with an Integer" if Cumo.compatible_mode_enabled?

    a = Cumo::Bit.cast(bits.call(70))
    v = Cumo::Int32.new(70).seq
    { 36 => [[0], []], 37 => [[], [0]] }.each do |i, (ones, zeros)|
      assert_equal(ones, a[i].where.to_a)
      assert_equal([ones, zeros], a[i].where2.map(&:to_a))
      assert_equal(ones.map { i }, a[i].mask(v[i]).to_a)
    end
  end

  # The kernel must be given the index array itself and not the copy a host loop
  # reads, whatever memory the values are in.
  test "mask over a long index view, of values in host and in device memory" do
    n = 20_000
    order = Array.new(n) { |i| ((i * 7) + 1) % n }
    mask = Cumo::Bit.cast(Array.new(n) { |i| (i % 3).zero? ? 1 : 0 })
    want = (0...n).step(3).map { |i| order[i] }
    [Cumo::RObject.cast((0...n).to_a), Cumo::Int32.new(n).seq].each do |a|
      view = a[order]
      flags = mask[(0...n).to_a]
      sizes = [view, flags].map { |v| ObjectSpace.memsize_of(v) }
      assert_equal(want, view[mask].to_a)
      assert_equal(want, view[flags].to_a)
      assert_equal(sizes, [view, flags].map { |v| ObjectSpace.memsize_of(v) })
    end
  end

  test "a masked view keeps the byte order of the values" do
    flags = [[true, false, true], [false, true, true]]
    mask = Cumo::Bit[[1, 0, 1], [0, 1, 1]]
    [Cumo::Int16, Cumo::Int32, Cumo::DFloat, Cumo::DComplex].each do |klass|
      a = klass.new(2, 3).seq
      swapped = a.swap_byte
      { "[]" => swapped[mask], "mask" => mask.mask(swapped), "[] with an Array" => swapped[flags] }.each do |name, view|
        assert_equal([true, [0, 2, 4, 5]], [view.byte_swapped?, view.to_host.to_a], "#{name} of #{klass}")
        assert_equal([0, 2, 4, 5], Marshal.load(Marshal.dump(view)).to_a, "Marshal, #{name} of #{klass}")
      end
      view = klass.new(2, 3).seq.reverse.inplace.swap_byte
      assert_equal([5, 3, 1, 0], view[mask].to_host.to_a, "a view of #{klass} that alone is swapped")
      assert_equal([false, [0, 2, 4, 5]], [a[mask].byte_swapped?, a[mask].to_a], "#{klass} in the order of the host")
    end
    view = Cumo::Bit[[1, 0, 0], [1, 1, 0]].swap_byte[mask]
    assert_equal([true, [1, 0, 1, 0]], [view.byte_swapped?, view.to_host.to_a])
    assert { !Cumo::Int32.new(2, 3).seq[mask.swap_byte].byte_swapped? }
  end

  test "count_true_cpu and count_false_cpu over views, along any axis" do
    a = Cumo::Bit.cast(bits.call(6 * 70)).reshape(6, 70)
    cols = [69, 0, 33, 31, 32, 5]
    views = {
      "whole" => a,
      "transposed" => a.transpose,
      "reversed" => a.reverse,
      "from the middle of a word" => a[1..-1, 3..-1],
      "stepped" => a[true, (0..-1) % 3],
      "indexed" => a[true, cols],
      "indexed and transposed" => a[[4, 1], cols].transpose
    }
    views.each do |at, view|
      rows = view.to_a
      { count_true_cpu: 1, count_false_cpu: 0 }.each do |name, bit|
        total = rows.flatten.count(bit)
        assert_equal(total, view.public_send(name), "#{name}, #{at}")
        assert_kind_of(Integer, view.public_send(name))
        [rows.transpose, rows].each_with_index do |lines, axis|
          got = view.public_send(name, axis: axis)
          assert_equal([Cumo::Int64, lines.map { |line| line.count(bit) }], [got.class, got.to_a], "#{name}, #{at}, axis #{axis}")
        end
        assert_equal(total, view.public_send(name, axis: [0, 1]), "#{name}, #{at}, both axes")
        kept = view.public_send(name, keepdims: true)
        assert_equal([Cumo::Int64, [[total]]], [kept.class, kept.to_a], "#{name}, #{at}, keepdims")
      end
    end
  end

  test "where, where2, mask and count along an axis do not synchronize" do
    script = <<~'RUBY'
      require "cumo/narray"
      $stderr.sync = true
      x = Cumo::SFloat.new(100).seq
      a = x.gt(40)
      a.where
      a.where2
      x[a]
      x = x.reshape(10, 10).transpose
      a = a.reshape(10, 10).transpose
      a.where
      a.where2
      x[a]
      a.count_true_cpu(axis: 0)
      print "done"
    RUBY
    out = run_child(script, env: { "RUBYOPT" => nil, "CUMO_SHOW_WARNING" => "1" })
    assert_equal("done", out.lines.last)
    assert_not_include(out, "synchronizes with CPU")
  end

  test "[]= on a frozen view raises whatever the subscript is" do
    # the store goes to a view derived from self, whose data object is the
    # root, so the check inside get_pointer_for_rw never reaches self
    a = Cumo::Bit.new(5).fill(0)
    v = a[1..3]
    v.freeze
    assert_raise(RuntimeError) { v[0] = 1 }
    assert_raise(RuntimeError) { v[0..1] = 1 }
    assert_raise(RuntimeError) { v[[0, 1]] = 1 }
    assert_raise(RuntimeError) { v.store(1) }
    assert_equal([0, 0, 0, 0, 0], a.to_a)
    # and still writes when nothing is frozen
    w = a[1..3]
    w[0] = 1
    w[1..2] = 1
    assert_equal([0, 1, 1, 1, 0], a.to_a)
  end

  # The word at a time store needs only the output contiguous, so these check
  # the operand shapes that used to fall back to one atomic per element.
  [1, 31, 32, 33, 64, 65, 1000].each do |n|
    make = proc { Cumo::Bit.cast((0...(2 * n)).map { |i| (i * 5 + 1) % 3 == 0 ? 1 : 0 }) }

    test "a bit operation on a strided operand of #{n}" do
      a = make.call
      [2, 3, 7].each do |st|
        v = a[(0...(2 * n)).step(st)]
        rows = v.to_a
        assert_equal(rows.map { |x| 1 - x }, (~v).to_a)
        assert_equal(rows, (v & v).to_a)
        assert_equal([0] * v.size, (v ^ v).to_a)
        assert_equal(rows, Cumo::Bit.new(v.size).store(v).to_a)
      end
      rev = a[(2 * n - 1).step(0, -1)]
      assert_equal(rev.to_a.map { |x| 1 - x }, (~rev).to_a)
      idx = (0...(2 * n)).select { |i| i % 13 == 2 }
      assert_equal(a[idx].to_a.map { |x| 1 - x }, (~a[idx]).to_a)
      assert_equal(a[idx].to_a, Cumo::Bit.new(idx.size).store(a[idx]).to_a)
    end

    test "a bit operation on an operand of #{n} that starts mid-word" do
      a = make.call
      [1, 5, 31, 33].each do |off|
        next if off + n > 2 * n
        v = a[off...(off + n)]
        assert_equal(v.to_a.map { |x| 1 - x }, (~v).to_a)
        assert_equal(v.to_a, Cumo::Bit.new(n).store(v).to_a)
      end
    end

    # The destination is not contiguous here, so the atomic has to stay: the
    # elements it does not own belong to the rest of the array.
    test "a bit operation writing into a view of #{n} leaves the rest alone" do
      a = make.call[0...n]
      want = a.to_a.map { |x| 1 - x }
      [0, 1, 5, 32, 33, 64].each do |off|
        d = Cumo::Bit.ones(n + 128)
        d[off...(off + n)] = ~a
        assert_equal([1] * off + want + [1] * (128 - off), d.to_a)
      end
      d = Cumo::Bit.ones(2 * n)
      d[(0...(2 * n)).step(2)] = ~a
      assert_equal((0...(2 * n)).map { |i| i.odd? ? 1 : want[i / 2] }, d.to_a)
    end
  end

  test "a bit operation on a transposed operand" do
    r, c = 33, 65
    a = Cumo::Bit.cast((0...r).map { |i| (0...c).map { |j| (i + j) % 3 == 0 ? 1 : 0 } })
    t = a.transpose
    assert_equal(t.to_a.map { |row| row.map { |x| 1 - x } }, (~t).to_a)
    assert_equal(t.to_a, (t & t).to_a)
    assert_equal(t.to_a, Cumo::Bit.new(c, r).store(t).to_a)
  end

  # A contiguous bit output is built a word at a time by a whole warp, so the
  # sizes that matter are the ones around a word and the operands whose output
  # is not contiguous and has to fall back.
  [1, 31, 32, 33, 63, 64, 65, 129, 1000].each do |n|
    src = proc { (0...n).map { |i| (i % 7) - 3 } }

    test "a comparison fills #{n} bits" do
      want = src.call.map { |x| x > 0 ? 1 : 0 }
      a = Cumo::Int32.cast(src.call)
      assert_equal(want, (a > 0).to_a)
      assert_equal(want.map { |x| 1 - x }, (a <= 0).to_a)
      assert_equal(want, Cumo::SFloat.cast(src.call).gt(0).to_a)
      assert_equal(src.call.map { |x| x == 1 ? 1 : 0 }, a.eq(1).to_a)
      assert_equal(want, (0 < a).to_a)
    end

    test "a cast to Bit fills #{n} bits" do
      assert_equal(src.call.map { |x| x.zero? ? 0 : 1 }, Cumo::Bit.cast(Cumo::Int32.cast(src.call)).to_a)
    end

    test "a comparison of a non-contiguous operand fills #{n} bits" do
      wide = (0...(2 * n)).map { |i| (i % 7) - 3 }
      a = Cumo::Int32.cast(wide).reshape(n, 2)
      assert_equal((0...n).map { |i| wide[2 * i] > 0 ? 1 : 0 }, (a[true, 0] > 0).to_a)
      assert_equal((0...n).map { |i| wide[2 * i + 1] > 0 ? 1 : 0 }, (a[true, 1] > 0).to_a)
      assert_equal(wide.map { |x| x > 0 ? 1 : 0 }, (a.transpose > 0).transpose.flatten.to_a)
    end

    test "a comparison writing into a bit view fills #{n} bits" do
      a = Cumo::Int32.cast(src.call)
      [0, 1, 5, 32].each do |off|
        b = Cumo::Bit.zeros(n + 64)
        b[off...(off + n)] = (a > 0)
        want = [0] * off + src.call.map { |x| x > 0 ? 1 : 0 } + [0] * (64 - off)
        assert_equal(want, b.to_a)
      end
      b = Cumo::Bit.zeros(2 * n)
      b[(0...(2 * n)).step(2)] = (a > 0)
      assert_equal((0...(2 * n)).map { |i| i.odd? ? 0 : (src.call[i / 2] > 0 ? 1 : 0) }, b.to_a)
    end

    # The elements past the end of the last word belong to the rest of the
    # array, so filling that word must leave them as they were. A destination
    # of ones is what makes an unmasked store show up.
    test "a store into a bit view of #{n} leaves the rest of it alone" do
      a = Cumo::Int32.cast(src.call)
      want = src.call.map { |x| x.zero? ? 0 : 1 }
      [0, 1, 5, 31, 32, 33, 64].each do |off|
        b = Cumo::Bit.ones(n + 128)
        b[off...(off + n)] = a
        assert_equal([1] * off + want + [1] * (128 - off), b.to_a)
        b = Cumo::Bit.ones(n + 128)
        b[off...(off + n)].store(a)
        assert_equal([1] * off + want + [1] * (128 - off), b.to_a)
      end
    end
  end

  # Every element is 0 or 1, so the four statistics come out of the same bit
  # count all? and any? reduce, and DFloat is what says the count is right.
  test "mean, var, stddev and rms of a bit array" do
    [[1000], [64, 129], [7, 33, 17], [1 << 22]].each do |shape|
      srand(7)
      a = Cumo::Bit.cast(Array.new(shape.reduce(:*)) { rand(2) }).reshape(*shape)
      ref = Cumo::DFloat.cast(a)

      ([[]] + (0...shape.size).map { |axis| [axis] }).each do |axis|
        assert { a.mean(*axis).instance_of?(Cumo::DFloat) }
        assert { (a.mean(*axis) - ref.mean(*axis)).abs.max.extract_cpu < 1e-12 }
        assert { (a.var(*axis) - ref.var(*axis)).abs.max.extract_cpu < 1e-12 }
        assert { (a.stddev(*axis) - ref.stddev(*axis)).abs.max.extract_cpu < 1e-12 }
        assert { (a.rms(*axis) - ref.rms(*axis)).abs.max.extract_cpu < 1e-12 }
      end
    end

    a = Cumo::Bit[[1, 0, 1], [1, 1, 0]]
    assert { (a.mean.extract_cpu - (2.0 / 3)).abs < 1e-15 }
    assert { a.mean(0) == [1, 0.5, 0.5] }
    assert { a.mean(axis: 1, keepdims: true).shape == [2, 1] }

    assert { Cumo::Bit[0, 0, 0, 0].mean.extract_cpu.zero? }
    assert { Cumo::Bit[0, 0, 0, 0].var.extract_cpu.zero? }
    assert { (Cumo::Bit[1, 1, 1, 1].mean.extract_cpu - 1).abs < 1e-15 }
    assert { Cumo::Bit[1, 1, 1, 1].var.extract_cpu.zero? }
    assert { (Cumo::Bit[1].mean.extract_cpu - 1).abs < 1e-15 }
    assert { Cumo::Bit[1].var.extract_cpu.nan? }
    assert { Cumo::Bit[1].stddev.extract_cpu.nan? }
    assert { (Cumo::Bit[1].rms.extract_cpu - 1).abs < 1e-15 }
  end

  test "mean, var, stddev and rms of a bit view" do
    srand(11)
    base = Cumo::Bit.cast(Array.new(64 * 65) { rand(2) }).reshape(64, 65)

    [base[true, 1..-2], base[(0..-1).step(2), true], base[[3, 1, 2, 0], true]].each do |v|
      ref = Cumo::DFloat.cast(v)
      [[], [0], [1]].each do |axis|
        assert { (v.mean(*axis) - ref.mean(*axis)).abs.max.extract_cpu < 1e-12 }
        assert { (v.var(*axis) - ref.var(*axis)).abs.max.extract_cpu < 1e-12 }
        assert { (v.stddev(*axis) - ref.stddev(*axis)).abs.max.extract_cpu < 1e-12 }
        assert { (v.rms(*axis) - ref.rms(*axis)).abs.max.extract_cpu < 1e-12 }
      end
    end
  end

  test "an array of a Bit subclass selects as a mask, not as indices" do
    sub = Class.new(Cumo::Bit)
    m1 = sub.new(3).store([0, 1, 1])
    m2 = sub.new(2, 3).store([[0, 1, 1], [1, 0, 0]])

    a = Cumo::DFloat[10, 20, 30]
    assert_equal([20, 30], a[m1].to_a)
    assert_equal([10], a.delete(m1).to_a)
    a[m1] = [1, 2]
    a.add_at(m1, 5)
    assert_equal([10, 6, 7], a.to_a)

    a = Cumo::DFloat.new(2, 3).seq
    assert_equal([1, 2, 3], a[m2].to_a)
    assert_equal([2, 3, 4], a[m2[[1, 0], :reverse]].to_a)
    assert_equal([[1, 2], [4, 5]], a[true, m1].to_a)
    assert_equal([[2], [5]], a[true, sub.new(3).store([0, 0, 1])].to_a)
    assert_equal([2, 0], a[true, sub.zeros(3)].shape)
    a[m2] = 9
    a.add_at(m2, 1)
    assert_equal([[0, 10, 10], [10, 4, 5]], a.to_a)
    a[true, m1] = 0
    assert_equal([[0, 0, 0], [10, 0, 0]], a.to_a)

    b = Cumo::Bit.zeros(3)
    b[m1] = 1
    assert_equal([0, 1, 1], b.to_a)
    assert_raise(IndexError) { a[true, sub.new(2).fill(1)] }
    assert_raise(Cumo::NArray::ShapeError) { a[m1] }
  end

  test "a nested Array of true and false selects as the Bit it makes" do
    [[Cumo::DFloat, 2], [Cumo::Int8, 2], [Cumo::Bit, 1]].each do |type, val|
      a = type.zeros(2, 3)
      a[[[true, false, false], [false, false, false]]] = val
      assert_equal([[val, 0, 0], [0, 0, 0]], a.to_a)
      a[[[false, true, false], [true, false, true]]] = [0, val, val]
      assert_equal([[val, 0, 0], [val, 0, val]], a.to_a)
      a[[[true] * 3] * 2] = val
      assert_equal([[val] * 3] * 2, a.to_a)
      a[[[false] * 3] * 2] = 0
      assert_equal([[val] * 3] * 2, a.to_a)
    end

    a = Cumo::DFloat.new(2, 3).seq
    a.add_at([[false, false, true], [false, false, false]], 10)
    assert_equal([[0, 1, 12], [3, 4, 5]], a.to_a)
    assert_equal([12], a[[[false, false, true], [false, false, false]]].to_a)
    assert_equal([1, 3], a.slice([[false, true, false], [true, false, false]]).to_a)
    assert_equal([0, 1, 12, 3, 4, 5], a[[[true] * 3] * 2].to_a)
    assert_equal([1, 5], a[[Cumo::Bit[0, 1, 0], Cumo::Bit[0, 0, 1]]].to_a)
    a[[[true, false, false], [false, false, true]]].store([7, 8])
    assert_equal([[7, 1, 12], [3, 4, 8]], a.to_a)
    a.transpose[[[false, true], [false, false], [false, false]]] = 9
    assert_equal([[7, 1, 12], [9, 4, 8]], a.to_a)
    assert_raise(Cumo::NArray::ShapeError) { a[[[true, false], [false, false], [false, false]]] }
  end

  test "[]= and add_at convert a nested Array to a mask once" do
    ops = [[Cumo::DFloat, :[]=], [Cumo::Bit, :[]=], [Cumo::DFloat, :add_at]]
    ops.each do |type, op|
      index = []
      # What the second conversion would be given.
      sub = Class.new(Cumo::Bit) do
        define_singleton_method(:cast) { |ary| super(ary).tap { index.replace([[0, 1]]) } }
      end
      index << sub.new(2).store([1, 0])
      a = type.zeros(1, 2)
      a.public_send(op, index, 1)
      assert_equal([[[0, 1]], [[1, 0]]], [index, a.to_a], "#{type}##{op}")
    end
  end

  test "add_at takes a nested Array of true and false as a mask" do
    a = Cumo::DFloat.new(2, 3).seq
    a.add_at([[false, true, false], [true, false, true]], [10, 20, 30])
    assert_equal([[0, 11, 2], [23, 4, 35]], a.to_a)
    a.add_at([[false] * 3] * 2, 99)
    assert_equal([[0, 11, 2], [23, 4, 35]], a.to_a)
    assert_raise(Cumo::NArray::ShapeError) { a.add_at([[true, false], [false, false], [false, false]], 1) }
  end

  test "an Array of 0-dimensional bits stays an index array" do
    flags = Cumo::Bit[0, 1]
    index = [flags[1], flags[0]]
    a = Cumo::DFloat[10, 20]
    a[index] = [100, 200]
    assert_equal([200, 100], a.to_a)
    a.add_at(index, [1, 2])
    assert_equal([202, 101], a.to_a)
    b = Cumo::Bit[0, 0]
    b[index] = [1, 0]
    assert_equal([0, 1], b.to_a)
  end

  test "an Array of true and false selects as the Bit it makes" do
    mask = [true, false, true]
    [Cumo::DFloat, Cumo::Bit, Cumo::RObject].each do |type|
      a = type.cast([1, 1, 0])
      assert_equal([1, 0], a[mask].to_a, type.to_s)
      assert_equal([1, 0], a.at(mask).to_a, type.to_s)
      assert_equal([1, 0], a.slice(mask).to_a, type.to_s)
      assert_equal([], a[[false] * 3].to_a, type.to_s)
      a[mask] = [0, 1]
      assert_equal([0, 1, 1], a.to_a, type.to_s)
      a[[false, false, true]].store(0)
      assert_equal([0, 1, 0], a.to_a, type.to_s)
    end
    a = Cumo::DFloat[10, 20, 30]
    a.add_at(mask, [1, 2])
    assert_equal([11, 20, 32], a.to_a)
    assert_equal([20], a.delete(mask).to_a)
  end

  test "an Array of true and false selects along its axis" do
    mask = [true, false, true]
    a = Cumo::DFloat.new(2, 3).seq
    assert_equal([[0, 2], [3, 5]], a[true, mask].to_a)
    assert_equal([3, 5], a[1, mask].to_a)
    assert_equal([[3, 5]], a[[false, true], mask].to_a)
    assert_equal([[3], [5]], a.transpose[mask, 1..1].to_a)
    assert_equal([0, 5], a.at([true, true], mask).to_a)
    assert_equal([1, 5], a.at([false, true, false, false, false, true]).to_a)
    assert_equal([[1], [4]], a.delete(mask, 1).to_a)
    a[true, mask] = 9
    assert_equal([[9, 1, 9], [9, 4, 9]], a.to_a)
    a.add_at(1, mask, [1, 2])
    assert_equal([[9, 1, 9], [10, 4, 11]], a.to_a)
  end

  test "an Array of true and false has to be of the shape it selects from" do
    a = Cumo::DFloat.new(2, 3).seq
    [[true], [true] * 4].each do |mask|
      assert_raise(Cumo::NArray::ShapeError) { a[0, true][mask] }
      assert_raise(Cumo::NArray::ShapeError) { a[0, true][mask] = 1 }
      assert_raise(IndexError) { a[0, mask] }
    end
    assert_raise(Cumo::NArray::ShapeError) { a[[true] * 6] }
    assert_raise(Cumo::NArray::ShapeError) { a.add_at([true] * 6, 1) }
    assert_raise(Cumo::NArray::ShapeError) { Cumo::DFloat.cast(1)[[true]] }
    assert_raise(TypeError) { a[0, [true, 1, false]] }
    assert_raise(TypeError) { a[0, [true, nil, false]] }
    assert_raise(TypeError) { a[0, true][[true, nil, false]] }
  end

  test "an index that turns into a mask while it is read has to be of the shape too" do
    index = []
    range = Class.new(Range) do
      define_method(:begin) do
        index.replace([true, false, true, false, false, true])
        super()
      end
    end
    a = Cumo::DFloat.new(2, 3).seq
    index << [] << range.new(0, 1)
    assert_raise(Cumo::NArray::ShapeError) { a[index] }
    assert_equal(6, index.size)
    index.replace([[range.new(0, 1)]])
    assert_equal([[0, 1]], a[index].to_a)
    assert_equal(6, index.size)
  end

  test "[]= leaves a nested Array an Enumerator keeps as it is" do
    [Cumo::DFloat, Cumo::Bit].each do |type|
      a = type.zeros(1, 2)
      index = [[true, false]]
      set = a.enum_for(:[]=, index, 1)
      set.each { nil }
      index.replace([[false, true]])
      set.each { nil }
      assert_equal([[1, 1]], a.to_a, type.to_s)
    end
  end

  test "at refuses a mask of more than one dimension" do
    a = Cumo::DFloat.new(2, 3).seq
    one = [[false, true, false], [false, false, false]]
    [Cumo::Bit[*one], Cumo::Bit.ones(3, 2), Class.new(Cumo::Bit).ones(2, 3), one].each do |mask|
      assert_raise(ArgumentError) { a.at(mask) }
    end
    assert_equal([1, 5], a.at(Cumo::Bit[1, 1], Cumo::Bit[0, 1, 1]).to_a)
    assert_equal([1, 5], a.at(Cumo::Bit[0, 1, 0, 0, 0, 1]).to_a)
    assert_equal([[0, 5]], a.at(Cumo::Int32[[0, 5]]).to_a)
  end

  # What an overridden method answered was written to, or read, whatever its type
  # and size. It raises here, since such a write can stop the GPU for every test.
  test "[]= and add_at write to the receiver when mask is overridden" do
    m = Cumo::Bit[0, 1, 1]
    m.define_singleton_method(:mask) { |_| raise "mask was called" }

    a = Cumo::DFloat.zeros(3)
    a[m] = 1
    a.add_at(m, Cumo::DFloat[1, 2])
    assert_equal([0, 2, 3], a.to_a)
    assert_equal([2, 3], a[m].to_a)
    b = Cumo::Bit.zeros(3)
    b[m] = 1
    assert_equal([0, 1, 1], b.to_a)
  end

  test "a bit array is copied as it is when copy is overridden" do
    overridden = lambda do |x|
      x.define_singleton_method(:copy) { raise "copy was called" }
      x
    end

    a = Cumo::Bit[1, 0, 0]
    assert_equal([1, 0, 1], (a.inplace | overridden.call(a.reverse)).to_a)

    a = Cumo::Bit[1, 0, 0]
    a.store(overridden.call(a.reverse))
    assert_equal([0, 0, 1], a.to_a)

    s = overridden.call(Cumo::Bit[1, 0, 1]).swap_byte
    assert_instance_of(Cumo::Bit, s)
    assert_equal([1, 0, 1], s.to_a)
  end

  test "swap_byte on a bit array only moves the endian flag" do
    srand(13)
    a = Cumo::Bit.cast(Array.new(3 * 8) { rand(2) }).reshape(3, 8)
    values = a.to_a

    s = a.swap_byte
    assert_equal(values, s.to_a)
    assert { s.byte_swapped? }
    assert { !s.host_order? }
    assert { !a.byte_swapped? }
    assert { !s.swap_byte.byte_swapped? }
    assert_equal(values, a.hton.to_a)
    assert_equal(values, a.to_swapped.to_a)
    assert { a.to_host.equal?(a) }
    assert { a.to_swapped.to_host.host_order? }

    view = a[true, 2...6]
    assert_equal(view.to_a, view.swap_byte.to_a)
    assert_equal(values, a.to_a)

    x = a.inplace
    assert { x.swap_byte.equal?(x) }
    assert { x.byte_swapped? }
    assert_equal(values, x.to_a)
  end

  # Before this guard the loop stepped one byte per bit, eight times past the
  # end of the packed buffer, and a large array took the process down.
  test "swap_byte on a large bit array does not run past the buffer" do
    script = <<~RUBY
      require "cumo/narray"
      b = Cumo::Bit.new(1 << 26).fill(1)
      done = %i[swap_byte hton to_network to_swapped].select do |m|
        v = b.send(m)
        Integer(v.count_true) == (1 << 26) && v.byte_swapped?
      end
      print done.join(",")
    RUBY
    lib = File.expand_path("../lib", __dir__)
    r, w = IO.pipe
    pid = Process.spawn(RbConfig.ruby, "-I#{lib}", "-e", script, out: w, err: File::NULL)
    w.close
    reader = Thread.new { r.read }
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 60
    until Process.waitpid(pid, Process::WNOHANG)
      if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        Process.kill("KILL", pid)
        Process.waitpid(pid)
        reader.kill
        flunk("swap_byte on a large bit array did not finish in 60 seconds")
      end
      sleep 0.05
    end
    assert { Process.last_status.success? }
    assert_equal("swap_byte,hton,to_network,to_swapped", reader.value)
  end

  # A byte is the smallest thing memcpy moves, so a view that does not begin
  # and end on one is written a bit at a time instead, which leaves the rest of
  # the base alone.
  test "store_binary reaches a bit view that does not start at bit 0" do
    a = Cumo::Bit.new(16).fill(0)
    a[8..15].store_binary("\xFF".b)
    assert_equal("0" * 8 + "1" * 8, a.to_a.join)

    b = Cumo::Bit.new(16).fill(0)
    b[1..8].store_binary("\xFF".b)
    assert_equal("0" + "1" * 8 + "0" * 7, b.to_a.join)
  end

  test "store_binary reaches a bit view that ends mid-byte" do
    a = Cumo::Bit.new(16).fill(0)
    a[0..3].store_binary("\xFF".b)
    assert_equal("1" * 4 + "0" * 12, a.to_a.join)

    b = Cumo::Bit.new(16).fill(0)
    b[0..11].store_binary("\xFF\xFF".b)
    assert_equal("1" * 12 + "0" * 4, b.to_a.join)
  end

  test "store_binary and to_binary round trip a bit view" do
    a = Cumo::Bit.new(24).fill(0)
    a[4..7] = 1
    v = a[4..7]
    # Bit zero of the byte is element zero, so 0b0101 lands as 1, 0, 1, 0.
    v.store_binary([0b0101].pack("C"))
    assert_equal("0" * 4 + "1010" + "0" * 16, a.to_a.join)
    v.store_binary(v.to_binary)
    assert_equal("0" * 4 + "1010" + "0" * 16, a.to_a.join)
  end

  test "store_binary fills a whole byte of a bit view" do
    a = Cumo::Bit.new(16).fill(0)
    a[0..7].store_binary("\xFF".b)
    assert_equal 8, Integer(a.count_true)
    assert_equal "1111111100000000", a.to_a.join
  end

  test "to_binary reads a whole-byte bit view from its own offset" do
    a = Cumo::Bit.new(24).fill(0)
    a[0..7] = 1                       # byte 0 = 0xFF
    a[8] = 1
    a[9] = 1                          # byte 1 = 0x03
    a[16] = 1                         # byte 2 = 0x01
    assert_equal([255], a[0..7].to_binary.bytes)
    assert_equal([3], a[8..15].to_binary.bytes)
    assert_equal([1], a[16..23].to_binary.bytes)
    assert_equal([255], a[1..8].to_binary.bytes)
    a[7] = 0
    assert_equal([127], a[0..7].to_binary.bytes)
    assert_equal([191], a[1..8].to_binary.bytes)
  end

  # The rest of the last byte used to hold whatever lay beside the array: the
  # base's bits for a view read in place, the memory pool's for one copied
  # first, which made the same expression answer differently between runs.
  test "to_binary clears the bits past the end of a bit array" do
    assert_equal([255, 15], Cumo::Bit.new(12).fill(1).to_binary.bytes)
    assert_equal([13], Cumo::Bit.cast([1, 0, 1, 1, 0]).to_binary.bytes)

    a = Cumo::Bit.new(24).fill(1)
    assert_equal([15], a[0..3].to_binary.bytes)
    assert_equal([15], a[4..7].to_binary.bytes)
    assert_equal([255, 15], a[0..11].to_binary.bytes)
    assert_equal([255], a[0..7].to_binary.bytes)
    assert_equal([255, 255, 255], a.to_binary.bytes)
  end

  # Not byte aligned, so the bytes have to come from the dup. Reading them as
  # one run needs the dup to hold the same elements in the same layout, which
  # is what the checks below ask for rather than assume.
  test "to_binary refuses a dup that does not answer the same array" do
    other_class = Class.new(Cumo::Bit) do
      def dup = Cumo::Bit.new(12).fill(1)
    end
    assert_raise(TypeError) { other_class.new(24).fill(0)[1..12].to_binary }

    other_shape = Class.new(Cumo::Bit) do
      def dup = self.class.new(16).fill(1)
    end
    assert_raise(Cumo::NArray::ShapeError) { other_shape.new(24).fill(0)[1..12].to_binary }

    still_a_view = Class.new(Cumo::Bit) do
      def dup = self.class.new(24).fill(1)[1..12]
    end
    assert_raise(RuntimeError) { still_a_view.new(24).fill(0)[1..12].to_binary }
  end

  test "store_binary fills a whole bit array" do
    a = Cumo::Bit.new(8).fill(0)
    a[true].store_binary("\xFF".b)
    assert_equal 8, Integer(a.count_true)
  end

  def assert_where_refuses(shape, body, setup: "")
    assert_child_raises("the bit array and its index array no longer agree", <<~RUBY, prelude: MUTATING_ALLOCATE)
      $a = Cumo::Bit.new(#{shape.join(', ')}).fill(1)
      #{setup}
      [Cumo::Int32, Cumo::Int64].each { |k| k.prepend(Mutating) }
      #{body}
    RUBY
  end

  # A view would not reach this check: a base that shrinks under a view is
  # refused for that instead.
  test "where refuses a bit array its index array's allocate shrank" do
    assert_where_refuses([1024], "$mutate = ->(_) { $a.send(:initialize, [4]); $a.fill(1) }\n$a.where")
  end

  # The bits are counted once, before the index array is made, so a change there
  # goes unnoticed. No index may then be left as the pool had it.
  def assert_where_fills(expected, change, body, setup: "")
    script = <<~RUBY
      require "cumo/narray"
      #{MUTATING_ALLOCATE}
      $a = Cumo::Bit.new(16_384).fill(1)
      #{setup}
      $x = Cumo::DFloat.new(16_400).seq[16..-1]
      [Cumo::Int32, Cumo::Int64].each { |k| 4.times { k.new(16_384).fill(-1) } }
      GC.start
      $mutate = ->(_) { #{change} }
      [Cumo::Int32, Cumo::Int64].each { |k| k.prepend(Mutating) }
      result = #{body}
      print result.map { |r| [r.size, r.to_a.uniq] }, $fired
    RUBY
    assert_equal "#{expected}true", run_child(script)
  end

  test "where, where2 and a masked aref fill their index arrays when an allocate turns the bits off" do
    assert_where_fills([[16_384, [0]]], "$a.fill(0)", "[$a.where]")
    assert_where_fills([[16_384, [0]], [0, []]], "$a.fill(0)", "$a.where2")
    assert_where_fills([[16_384, [16.0]]], "$a.fill(0)", "[$x[$a]]")
  end

  test "where, where2 and a masked aref fill their index arrays when an allocate turns the bits on" do
    setup = "$a.fill(0); $a[0] = 1"
    assert_where_fills([[1, [0]]], "$a.fill(1)", "[$a.where]", setup: setup)
    assert_where_fills([[1, [0]], [16_383, [0]]], "$a.fill(1)", "$a.where2", setup: setup)
    assert_where_fills([[1, [16.0]]], "$a.fill(1)", "[$x[$a]]", setup: setup)
  end

  # cast is Ruby, which must not run once the pointers to write to are taken.
  test "where, where2 and a masked aref read the bits of a subclass without cast" do
    assert_child_raises("no error", <<~RUBY, prelude: "class Mask < Cumo::Bit; end")
      Cumo::Bit.define_singleton_method(:cast) { |_| raise "cast was called" }
      m = Mask.new(131).fill(0)[31..-1]
      m[7] = 1
      x = Cumo::DFloat.new(100).seq
      got = [m.where.to_a, m.where2.map(&:size), m.mask(x).to_a, x[m].to_a]
      raise got.inspect unless got == [[7], [1, 99], [7.0], [7.0]]
    RUBY
  end

  # The two would broadcast against each other. A mask that is not contiguous
  # is copied, which allocates a Bit before the index array.
  test "mask refuses values an allocate reshaped" do
    { "$a" => "Cumo::Int64", "$a.transpose(0, 2, 1)" => "Cumo::Bit" }.each do |mask, allocated|
      ["$v.reshape!(12, 1, 1)", "$v.send(:initialize, [1, 1, 1]); $v.fill(9)"].each do |change|
        assert_child_raises("mask and masked arrays must have the same shape", <<~RUBY, prelude: MUTATING_ALLOCATE)
          $a = Cumo::Bit.new(1, 3, 4).fill(1)
          $v = Cumo::DFloat.new(*#{mask}.shape).seq
          $mutate = ->(_) { #{change} }
          #{allocated}.prepend(Mutating)
          #{mask}.mask($v)
        RUBY
      end
    end
  end

  # Such a mask is copied before the index array is made.
  test "where, where2 and mask of a transposed bit array read it as it was when they were called" do
    {
      "$a.transpose.where" => [0],
      "$a.transpose.where2.first" => [0],
      "$a.transpose.mask(Cumo::DFloat.new(32, 32).fill(7))" => [7.0]
    }.each do |call, want|
      assert_child_raises("no error", <<~RUBY, prelude: MUTATING_ALLOCATE)
        $a = Cumo::Bit.new(32, 32).fill(0)
        $a[0] = 1
        $mutate = ->(_) { $a.fill(1) }
        [Cumo::Int32, Cumo::Int64].each { |k| k.prepend(Mutating) }
        got = #{call}.to_a
        raise got.inspect unless got == #{want}
        raise "allocate never ran" unless $fired
      RUBY
    end
  end

  { "contiguous" => [[16_384], ""], "transposed" => [[32, 32], ".transpose"] }.each do |layout, (shape, view)|
    test "where refuses an index array its own allocate shrank, #{layout}" do
      assert_where_refuses(shape, "$mutate = ->(idx) { idx.send(:initialize, 1) }\n$a#{view}.where")
    end

    test "where still answers when allocate replaced the index array's buffer, #{layout}" do
      assert_child_raises("no error", <<~RUBY, prelude: MUTATING_ALLOCATE)
        a = Cumo::Bit.new(#{shape.join(', ')}).fill(1)#{view}
        $mutate = ->(idx) { idx.send(:initialize, idx.size) }
        [Cumo::Int32, Cumo::Int64].each { |k| k.prepend(Mutating) }
        raise "wrong" unless a.where.to_a == (0...#{shape.inject(:*)}).to_a
        raise "allocate never ran" unless $fired
      RUBY
    end
  end

  test "masked aref allocates a lazily cast operand before it counts" do
    assert_child_raises("no error", <<~RUBY, prelude: MUTATING_ALLOCATE)
      $a = Cumo::Bit.cast(0)
      $mutate = ->(_) { $a.fill(1) }
      Cumo::DFloat.prepend(Mutating)
      Cumo::DFloat.cast(1.0)[$a]
      raise "allocate never ran" unless $fired
    RUBY
  end

  test "each_with_index on a zero-dimensional bit array yields one index" do
    yielded = []
    Cumo::Bit.cast(1).each_with_index { |x, *i| yielded << [x, i] }
    assert_equal [[1, [0]]], yielded
  end

  test "each_with_index on a zero-dimensional bit view yields one index" do
    omit "compatible mode answers with an Integer" if Cumo.compatible_mode_enabled?

    yielded = []
    Cumo::Bit[1, 0, 1][1].each_with_index { |x, *i| yielded << [x, i] }
    assert_equal [[0, [0]]], yielded

    a = Cumo::Bit.new(40).fill(0)
    a[33] = 1
    yielded = []
    a[33].each_with_index { |x, *i| yielded << [x, i] }
    assert_equal [[1, [0]]], yielded

    yielded = []
    (Cumo::DFloat[1.0, 2.0, 3.0][1] > 0).each_with_index { |x, *i| yielded << [x, i] }
    assert_equal [[1, [0]]], yielded
  end

  test "each_with_index on a bit array yields one index per axis" do
    a = Cumo::Bit[[1, 0, 1], [0, 1, 1]]

    yielded = []
    a.each_with_index { |x, *i| yielded << [x, i] }
    assert_equal [[1, [0, 0]], [0, [0, 1]], [1, [0, 2]],
                  [0, [1, 0]], [1, [1, 1]], [1, [1, 2]]], yielded

    yielded = []
    a[true, 1..2].each_with_index { |x, *i| yielded << [x, i] }
    assert_equal [[0, [0, 0]], [1, [0, 1]], [1, [1, 0]], [1, [1, 1]]], yielded

    yielded = []
    a[[1, 0], [2, 0]].each_with_index { |x, *i| yielded << [x, i] }
    assert_equal [[1, [0, 0]], [0, [0, 1]], [1, [1, 0]], [1, [1, 1]]], yielded
  end

  # copy carried the loop spec that lets ndloop answer with its own input, so an
  # inplace receiver got itself back. Writing to the copy then reached the
  # original, and every reduction that copies an index-backed view first walked
  # the view it meant to have copied.
  test "copy of an inplace bit array is a new array" do
    src = [[0, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 1, 1, 1, 1], [1, 1, 1, 0, 1]]

    flagged = Cumo::Bit.cast(src).inplace!
    refute_same(flagged, flagged.copy, "the copy of an inplace array is a new one")
    refute_predicate(flagged.copy, :inplace?, "and does not carry the flag itself")
    plain = Cumo::Bit.cast(src)
    refute_same(plain, plain.copy, "and so is the copy of a plain one")

    ones = Cumo::Bit.cast([[1, 1, 1]]).inplace!
    written = ones.copy
    written[0, 0] = 0
    assert_equal([[1, 1, 1]], ones.to_a, "writing to the copy leaves the original")
    assert_equal([[0, 1, 1]], written.to_a, "and reaches the copy")

    v = Cumo::Bit.cast(src)[Cumo::Int32[1, 3], true]
    rows = [src[1], src[3]]
    assert_equal(rows.map { |r| r.all?(1) ? 1 : 0 }, v.inplace.all?(axis: 1).to_a, "all?")
    assert_equal(rows.map { |r| r.any?(1) ? 1 : 0 }, v.inplace.any?(axis: 1).to_a, "any?")
    assert_equal(rows.map { |r| r.any?(1) ? 0 : 1 }, v.inplace.none?(axis: 1).to_a, "none?")
    assert_equal(rows.map { |r| r.count(1) }, v.inplace.count_true(axis: 1).to_a, "count_true")
    assert_equal(rows.map { |r| r.count(0) }, v.inplace.count_false(axis: 1).to_a, "count_false")
    assert_equal(rows.map { |r| r.count(1).fdiv(r.size) }, v.inplace.mean(axis: 1).to_a, "mean")
    # var, stddev and rms have no exact answer to write down, and the plain
    # receiver never took the path that broke, so it stands as the reference.
    %i[var stddev rms].each do |name|
      assert_equal(v.send(name, axis: 1).to_a, v.inplace.send(name, axis: 1).to_a, name.to_s)
    end
  end

  test "not still writes an inplace bit receiver" do
    flagged = Cumo::Bit.cast([1, 0, 1])
    assert_equal([0, 1, 0], flagged.inplace.~.to_a)
    assert_equal([0, 1, 0], flagged.to_a, "inplace not writes the receiver")

    plain = Cumo::Bit.cast([1, 0, 1])
    assert_equal([0, 1, 0], (plain.~).to_a)
    assert_equal([1, 0, 1], plain.to_a, "plain not leaves it")
  end

  test "comparing a bit array marked inplace leaves it as it was" do
    base = Cumo::Bit.cast(Array.new(200) { |i| i % 3 == 0 ? 1 : 0 })
    [base[0..1], base, base[3..70], base[(0..-1) % 7], base[[5, 6, 9]], base.reshape(20, 10).transpose].each do |view|
      want = view.to_a
      same = Cumo::Bit.cast(want)
      other = ~same
      [view.inplace, view.dup.inplace!, view.inplace.freeze, view.dup.inplace!.freeze, view.dup.freeze.inplace].each do |marked|
        2.times do
          assert_true(marked == same)
          assert_true(same == marked)
          assert_true(marked == same.inplace)
          assert_true(marked == want)
          assert_true(marked == Cumo::DFloat.cast(want))
          assert_true(marked == marked)
          assert_false(marked != same)
          assert_false(marked == other)
          assert_true(marked != other)
        end
        assert_equal([want, true, want], [marked.to_a, marked.inplace?, same.to_a])
      end
    end
    zero = Cumo::Bit.cast(0).inplace
    assert_equal([true, true], [zero == 0, zero == 0])
  end

  test "eq still writes into a bit array marked inplace" do
    other = Cumo::Bit[0, 0, 1]
    left = Cumo::Bit[0, 1, 1].inplace
    right = Cumo::Bit[0, 1, 1].inplace
    assert_equal([[1, 0, 1]] * 2, [left.eq(other).to_a, left.to_a])
    assert_equal([[1, 0, 1]] * 2, [other.eq(right).to_a, right.to_a])
  end
end
