# frozen_string_literal: true

require_relative "test_helper"

class SortTest < Test::Unit::TestCase
  INTEGERS = [
    Cumo::Int8,
    Cumo::Int16,
    Cumo::Int32,
    Cumo::Int64,
    Cumo::UInt8,
    Cumo::UInt16,
    Cumo::UInt32,
    Cumo::UInt64
  ].freeze
  FLOATS = [Cumo::HFloat, Cumo::BFloat, Cumo::SFloat, Cumo::DFloat].freeze

  # Rows of up to 2048 elements are merged from runs of 4 in shared memory, and
  # longer ones go to cub. A single row of a narrow type goes there sooner.
  LENGTHS = [1, 2, 3, 4, 5, 7, 8, 9, 31, 33, 128, 129, 256, 257, 1000, 1025, 2047, 2048, 2049].freeze

  def rows_of(n_rows, row_len, values, seed)
    rng = Random.new(seed)
    Array.new(n_rows) { Array.new(row_len) { values.sample(random: rng) } }
  end

  # The places of a row in sorted order, equal elements in the order they came.
  def order_of(row)
    row.each_index.sort_by { |i| [row[i], i] }
  end

  def positions_of(rows)
    rows.each_with_index.map { |row, r| order_of(row).map { |i| (r * row.size) + i } }
  end

  def median_of(row)
    low, high = row.sort.values_at((row.size - 1) / 2, row.size / 2)
    row[0].is_a?(Integer) ? Rational(low + high, 2).truncate : (low + high) / 2
  end

  def assert_sorts(type, rows, message)
    rows = rows.map { |row| row.map(&:to_f) } if FLOATS.include?(type)
    a = type.cast(rows)
    assert_equal(rows.map(&:sort), a.sort(axis: 1).to_a, "sort #{message}")
    assert_equal(positions_of(rows), a.sort_index(axis: 1).to_a, "sort_index #{message}")
    assert_equal(rows.map { |row| median_of(row) }, a.median(axis: 1).to_a, "median #{message}")
    assert_equal(rows, a.to_a, "the receiver of #{message}")
  end

  (INTEGERS + FLOATS).each do |type|
    test "#{type} rows of every length" do
      values = type.name.include?("UInt") ? (0..100).to_a : (-50..50).to_a
      values += [type::MAX, type::MIN] if INTEGERS.include?(type)
      LENGTHS.each do |row_len|
        [1, 3].each do |n_rows|
          assert_sorts(type, rows_of(n_rows, row_len, values, row_len), "#{n_rows}x#{row_len}")
        end
      end
    end

    test "#{type} more rows than a block holds" do
      [[1100, 1], [700, 3], [300, 9], [20, 130]].each do |n_rows, row_len|
        assert_sorts(type, rows_of(n_rows, row_len, [0, 1, 2, 3, 100], n_rows), "#{n_rows}x#{row_len}")
      end
    end
  end

  test "sort puts every NaN of a row last and -0.0 before 0.0" do
    FLOATS.each do |type|
      nan = type[Float::NAN]
      a = type.hstack([type[0.0, -0.0], -nan, type[Float::INFINITY], nan, type[-Float::INFINITY, 1, -1]])
      rows = type.vstack([a, a.reverse, a])
      rows.sort(axis: 1).to_a.each do |row|
        assert_equal([-Float::INFINITY, -1.0, 0.0, 0.0, 1.0, Float::INFINITY], row[0, 6], type)
        assert_equal([-Float::INFINITY, Float::INFINITY], row[2, 2].map { |v| 1 / v }, type)
        assert_equal([true, true], row[6, 2].map(&:nan?), type)
      end
      assert_equal([[5, 7, 1, 0, 6, 3, 2, 4], [10, 8, 14, 15, 9, 12, 11, 13], [21, 23, 17, 16, 22, 19, 18, 20]],
                   rows.sort_index(axis: 1).to_a, type)
      assert_equal([0.0] * 3, rows.median(axis: 1).to_a, type)
      assert_equal([true] * 3, rows.median(axis: 1, nan: true).to_a.map(&:nan?), type)
    end
  end

  test "sort keeps the bits of every NaN and sort_index their order" do
    {
      Cumo::HFloat => ["S*", 0x7c00, 0x7e00, 0x8000],
      Cumo::BFloat => ["S*", 0x7f80, 0x7fc0, 0x8000],
      Cumo::SFloat => ["L*", 0x7f800000, 0x7fc00000, 1 << 31],
      Cumo::DFloat => ["Q*", 0x7ff0 << 48, 0x7ff8 << 48, 1 << 63]
    }.each do |type, (format, infinity, quiet, sign)|
      row = [quiet + 1, sign + quiet + 2, 0, infinity + 3, sign, sign + infinity + 1]
      a = type.from_binary((row * 2).pack(format), [2, 6])
      sorted = [sign, 0, infinity + 3, quiet + 1, sign + quiet + 2, sign + infinity + 1]
      assert_equal(sorted * 2, a.sort(axis: 1).to_binary.unpack(format), type)
      assert_equal([[4, 2, 0, 1, 3, 5], [10, 8, 6, 7, 9, 11]], a.sort_index(axis: 1).to_a, type)
    end
  end

  test "sort along the other axes" do
    src = rows_of(30, 40, (0..20).to_a, 3)
    a = Cumo::Int32.cast(src)
    columns = src.transpose
    order = columns.each_with_index.map { |column, c| order_of(column).map { |r| (r * 40) + c } }
    assert_equal(columns.map(&:sort).transpose, a.sort(axis: 0).to_a)
    assert_equal(order.transpose, a.sort_index(axis: 0).to_a)
    assert_equal(columns.map { |column| median_of(column) }, a.median(axis: 0).to_a)
    assert_equal(src, a.to_a)

    b = a.reshape(30, 5, 8)
    assert_equal(src.map { |row| row.each_slice(8).to_a.transpose.map(&:sort).transpose }, b.sort(axis: 1).to_a)
    assert_equal(src.map { |row| row.each_slice(8).to_a.transpose.map { |r| median_of(r) } }, b.median(axis: 1).to_a)
  end

  test "sort of rows that are not laid out end to end" do
    src = rows_of(40, 30, (0..100).to_a, 7)
    a = Cumo::Int32.cast(src)
    picked = [3, 0, 7, 29]
    views = {
      transposed: [a.transpose, src.transpose],
      stepped: [a[true, (0...30) % 2], src.map { |row| row.each_slice(2).map(&:first) }],
      reversed: [a[true, (29..0) % -1], src.map(&:reverse)],
      by_an_index_array: [a[true, picked], src.map { |row| row.values_at(*picked) }]
    }
    views.each do |name, (view, rows)|
      assert_equal(rows.map(&:sort), view.sort(axis: 1).to_a, "sort #{name}")
      assert_equal(positions_of(rows), view.sort_index(axis: 1).to_a, "sort_index #{name}")
      assert_equal(rows.map { |row| median_of(row) }, view.median(axis: 1).to_a, "median #{name}")
    end
    assert_equal(src, a.to_a)
  end

  test "sort in place writes only what the view picks" do
    src = rows_of(5, 12, (0..100).to_a, 11)
    a = Cumo::SFloat.cast(src)
    a[true, 2..8].inplace.sort(axis: 1)
    assert_equal(src.map { |row| row[0, 2] + row[2..8].sort + row[9..] }, a.to_a)

    a = Cumo::SFloat.cast(src)
    a[true, [1, 10, 4]].inplace.sort(axis: 1)
    expected = src.map do |row|
      row.dup.tap { |r| r[1], r[10], r[4] = row.values_at(1, 10, 4).sort }
    end
    assert_equal(expected, a.to_a)
  end
end
