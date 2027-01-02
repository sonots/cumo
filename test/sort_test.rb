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
  # longer ones go to cub.
  LENGTHS = [1, 2, 3, 4, 5, 7, 8, 9, 31, 33, 128, 129, 1000, 2047, 2048, 2049].freeze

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

  def assert_sorts(type, rows, message)
    a = type.cast(rows)
    assert_equal(rows.map(&:sort), a.sort(axis: 1).to_a, "sort #{message}")
    assert_equal(positions_of(rows), a.sort_index(axis: 1).to_a, "sort_index #{message}")
    assert_equal(a.sort(axis: 1)[true, (rows[0].size - 1) / 2].to_a, a.median(axis: 1).to_a, "median #{message}") if rows[0].size.odd?
    assert_equal(rows, a.to_a, "the receiver of #{message}")
  end

  (INTEGERS + FLOATS).each do |type|
    test "#{type} rows of every length" do
      values = type.name.include?("UInt") || type == Cumo::Int8 ? (0..100).to_a : (-50..50).to_a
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
      assert_equal(rows.map { |row| Cumo::Int32.cast(row).median.to_i }, view.median(axis: 1).to_a, "median #{name}")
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
