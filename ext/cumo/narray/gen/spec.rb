# frozen_string_literal: true

def_id "cast"
def_id "_pending_scalar", "pending_scalar"
def_id "mulsum"
def_id "to_a"
if is_complex
  def_id "real"
  def_id "imag"
else
  def_id "divmod"
end
if is_float
  def_id "nearly_eq"
  def_id "copysign"
end
if is_int
  def_id "<<", "left_shift"
  def_id ">>", "right_shift"
end
if is_comparable && !is_object
  def_id "gt"
  def_id "ge"
  def_id "lt"
  def_id "le"
end
if is_comparable
  def_id "nan"
end
if is_object
  def_id "&", "bit_and"
  def_id "|", "bit_or"
  def_id "^", "bit_xor"
  def_id "~", "bit_not"
  def_id "abs"
  def_id "conj"
  def_id "square"
  def_id "floor"
  def_id "round"
  def_id "ceil"
  def_id "truncate"
  def_id "nan?"
  def_id "infinite?"
  def_id "finite?"
  def_id "to_s"
  def_id "-@", "minus"
  def_id "==", "eq"
  def_id "!=", "ne"
  def_id ">" , "gt"
  def_id ">=", "ge"
  def_id "<" , "lt"
  def_id "<=", "le"
  def_id "<=>", "ufo"
else
  def_id "eq"
  def_id "ne"
end
if (is_float || is_complex) && !is_object
  def_id "gemm"
end
# cudnn
if is_float && !is_complex && !is_object && !cudnn_dtype.empty?
  def_id "conv"
  def_id "conv_transpose"
  def_id "conv_grad_w"
  def_id "batch_norm"
  def_id "batch_norm_backward"
  def_id "fixed_batch_norm"
  def_id "pooling_forward"
  def_id "pooling_backward"
end

if is_int && !is_object
  def_id "minlength" # for bincount
end

# Constants

cn = get(:class_name)

# A doc tool shows the C expression of a constant as its value, which tells a
# reader nothing, so each description below opens with "value: ". RObject holds
# a VALUE, which is 64 bits wide on every build Cumo supports.
doc_value = {
  bit: { bits: 1 },
  int8: { bits: 8, max: "127", min: "-128" },
  int16: { bits: 16, max: "32767", min: "-32768" },
  int32: { bits: 32, max: "2147483647", min: "-2147483648" },
  int64: { bits: 64, max: "9223372036854775807", min: "-9223372036854775808" },
  uint8: { bits: 8, max: "255", min: "0" },
  uint16: { bits: 16, max: "65535", min: "0" },
  uint32: { bits: 32, max: "4294967295", min: "0" },
  uint64: { bits: 64, max: "18446744073709551615", min: "0" },
  bfloat: { bits: 16, max: "3.3895313892515355e+38", min: "1.1754943508222875e-38", epsilon: "0.0078125" },
  hfloat: { bits: 16, max: "65504.0", min: "6.103515625e-05", epsilon: "0.0009765625" },
  sfloat: { bits: 32, max: "3.4028234663852886e+38", min: "1.1754943508222875e-38", epsilon: "1.1920928955078125e-07" },
  dfloat: { bits: 64, max: "1.7976931348623157e+308", min: "2.2250738585072014e-308", epsilon: "2.220446049250313e-16" },
  scomplex: { bits: 64, max: "3.4028234663852886e+38", min: "1.1754943508222875e-38", epsilon: "1.1920928955078125e-07" },
  dcomplex: { bits: 128, max: "1.7976931348623157e+308", min: "2.2250738585072014e-308", epsilon: "2.220446049250313e-16" },
  robject: { bits: 64 }
}[get(:type_name).to_sym]
raise "spec.rb: no documented constant values for #{get(:type_name)}" if doc_value.nil?
# A missing entry would quietly put the C expression back in the docs.
doc_value.default_proc = proc { |_, key| raise "spec.rb: #{get(:type_name)} has no documented #{key}" }

if is_bit
  def_const "ELEMENT_BIT_SIZE",  "INT2FIX(1)", desc: "#{doc_value[:bits]}: Element size of #{cn} in bits."
  def_const "ELEMENT_BYTE_SIZE", "rb_float_new(1.0/8)", desc: "0.125: Element size of #{cn} in bytes, 1/8 as a Float."
  def_const "CONTIGUOUS_STRIDE", "INT2FIX(1)", desc: "#{doc_value[:bits]}: Stride of a contiguous #{cn} array, in bits."
else
  bytes = doc_value[:bits] / 8
  def_const "ELEMENT_BIT_SIZE",  "INT2FIX(sizeof(dtype)*8)", desc: "#{doc_value[:bits]}: Element size of #{cn} in bits."
  def_const "ELEMENT_BYTE_SIZE", "INT2FIX(sizeof(dtype))", desc: "#{bytes}: Element size of #{cn} in bytes."
  def_const "CONTIGUOUS_STRIDE", "INT2FIX(sizeof(dtype))", desc: "#{bytes}: Stride of a contiguous #{cn} array, in bytes."
end

if !is_object
  part = is_complex ? "a real or imaginary part of #{cn}" : cn
  if is_float
    def_const "EPSILON", "M_EPSILON", desc: "#{doc_value[:epsilon]}: Machine epsilon of #{part}, the difference between 1 and the next larger number it holds."
    def_const "MAX", "M_MAX", desc: "#{doc_value[:max]}: The largest finite number #{part} holds."
    def_const "MIN", "M_MIN", desc: "#{doc_value[:min]}: The smallest positive normalized number #{part} holds, as MIN of Float is. The most negative finite one is -MAX."
  elsif is_int
    def_const "MAX", "M_MAX", desc: "#{doc_value[:max]}: The largest value #{cn} holds."
    def_const "MIN", "M_MIN", desc: "#{doc_value[:min]}: The smallest value #{cn} holds."
  end
end

# Un-define

if is_object
  undef_singleton_method "from_binary"
  undef_singleton_method "from_string"
  undef_method "store_binary"
  undef_method "to_binary"
  undef_method "to_string"
  undef_method "swap_byte"
  undef_method "hton"
  undef_method "to_network"
  undef_method "to_vacs"
  undef_method "to_host"
  undef_method "to_swapped"
end

# Allocation

def_alloc_func "alloc_func"
def_method "allocate"

# Type conversion

def_method "extract"
def_method "extract_cpu"
def_method "new_dim0"

# Ruby converts an Integer to a C int, unsigned int, long or unsigned long
# first, raising RangeError where it does not fit, and the class cuts the rest.
integer_range =
  case get(:type_name)
  when "int8", "int16"
    " An Integer from -2**31 to 2**31 - 1 that lies outside the range of the class wraps around, and one beyond that raises RangeError."
  when "uint8", "uint16"
    " An Integer from -2**31 to 2**32 - 1 that lies outside the range of the class wraps around, and one beyond that raises RangeError."
  when "uint32"
    " A negative Integer down to -2**31 wraps around, and one below that or above the range of the class raises RangeError."
  when "uint64"
    " A negative Integer down to -2**63 wraps around, and one below that or above the range of the class raises RangeError."
  else
    " An Integer outside the range of the class raises RangeError."
  end
converted =
  if is_bit
    " A nonzero number sets a bit, and zero clears it. In an Array, true sets a bit and false and nil clear it, but on their own they raise Cumo::NArray::CastError. A complex NArray raises Cumo::NArray::CastError."
  elsif is_int && !is_object
    " A float within the range of the class is truncated toward zero." + integer_range + " A complex NArray raises Cumo::NArray::CastError."
  elsif is_float && !is_complex && !is_object
    " A Ruby Complex converts as Complex#to_f does, raising RangeError unless its imaginary part is an exact zero, and a complex NArray raises Cumo::NArray::CastError. In an Array, nil gives a NaN."
  else
    ""
  end

store_desc = "Copies other into self and returns self. An NArray is broadcast to the shape of self, raising Cumo::NArray::ShapeError where it cannot be. A Ruby Array is laid out from the first axis: positions it does not reach are set to zero, and elements beyond the shape of self are dropped. A single number is set to every element." + converted
def_method "store", desc: store_desc do
  extend StoreFrom
  store_numeric
  store_from "Bit"
  if is_complex || is_object
    store_from "DComplex", "cumo_dcomplex", "m_from_dcomplex"
    store_from "SComplex", "cumo_scomplex", "m_from_scomplex"
  end
  store_from "HFloat", "cumo_half", "m_from_half"
  store_from "BFloat", "cumo_bfloat", "m_from_bfloat"
  store_from "DFloat", "double",   "m_from_real"
  store_from "SFloat", "float",    "m_from_real"
  store_from "Int64", "int64_t",  "m_from_int64"
  store_from "Int32", "int32_t",  "m_from_int32"
  store_from "Int16", "int16_t",  "m_from_sint"
  store_from "Int8",  "int8_t",   "m_from_sint"
  store_from "UInt64", "u_int64_t", "m_from_uint64"
  store_from "UInt32", "u_int32_t", "m_from_uint32"
  store_from "UInt16", "u_int16_t", "m_from_sint"
  store_from "UInt8", "u_int8_t", "m_from_sint"
  store_from "RObject", "VALUE",  "m_num_to_data"
  store_array
end

def_method "extract_data"

def_method "cast_array"
def_singleton_method "cast", desc: "Returns the given elements as a Cumo::#{cn}. A nested Array gives an array of its shape. An NArray of another class is converted. cast returns an array of this class as it is and gives an empty array for nil. [] instead takes its arguments as the elements of a new array, so [nil] holds one element and [a] adds an axis to a." + converted

def_method "aref", op:"[]"
def_method "aref_cpu"
def_method "aset", op:"[]="
def_method "at"

def_method "coerce_cast"
element_kind =
  if is_bit
    "Each bit is the Integer 0 or 1."
  elsif is_object
    "Each element is the stored object itself."
  elsif is_complex
    "Each element is a Complex."
  elsif is_int
    "Each element is an Integer."
  else
    "Each element is a Float."
  end
def_method "to_a", desc: "Returns the elements as nested Ruby Arrays of the shape of self. A 0-dimensional array gives an Array of its one element. " + element_kind
fill_desc =
  if is_bit
    "Sets every bit of self to other and returns self."
  elsif is_object
    "Sets every element of self to other and returns self. Every element refers to the same object."
  else
    fill_converted =
      if is_int
        converted
      elsif !is_complex
        " A complex value converts as Complex#to_f does, raising RangeError unless its imaginary part is an exact zero, and nil sets a NaN."
      else
        ""
      end
    "Sets every element of self to other and returns self. other has to be a single value, not an Array." + fill_converted
  end
def_method "fill", desc: fill_desc
default_format =
  if is_bit
    "as 0 or 1"
  elsif is_object
    "with to_s"
  elsif is_complex
    "with %g for each part, like 1+2i"
  elsif is_int
    "in decimal"
  else
    "with %g"
  end
format_tail = " With no format, each element is formatted #{default_format}. Otherwise String#% applies format to each element."
format_tail += " For a complex class that is the whole Complex, so a format for a float raises RangeError, as String#% does." if is_complex
def_method "format", desc: "Returns each element formatted as a String, in a Cumo::RObject of the shape of self." + format_tail
def_method "format_to_a", desc: "Returns each element formatted as a String, in nested Ruby Arrays of the shape of self. A 0-dimensional array gives an Array of its one String." + format_tail
def_method "inspect"


# Array manipulation

def_method "each"
if !is_bit
  map_desc = "Returns an array of the same class holding the result of the block for each element."
  map_desc += " A float the block returns is truncated toward zero, and a value too large for the class wraps around." if is_int && !is_object
  map_desc += " A nonempty array raises LocalJumpError when no block is given."
  def_method "map", desc: map_desc
end
def_method "each_with_index"

if is_bit
  bit_tail = " It reads other as a bit set first, where a nonzero number sets a bit and zero, false or nil clears it."
  unary  "copy", desc: "Returns a new bit set holding the same bits as self, as an array of its own rather than a view."
  unary  "not", "~", desc: "Returns a bit set with every bit of self flipped."
  binary "and", "&", desc: "Returns the bitwise and of self and other." + bit_tail
  binary "or" , "|", desc: "Returns the bitwise or of self and other." + bit_tail
  binary "xor", "^", desc: "Returns the bitwise exclusive or of self and other." + bit_tail
  binary "eq", desc: "Returns a bit set where self and other hold the same bit." + bit_tail
  bit_count "count_true"
  def_alias "count_1", "count_true"
  def_alias "count", "count_true"
  bit_count "count_false"
  def_alias "count_0", "count_false"
  bit_count_cpu "count_true_cpu"
  def_alias "count_1_cpu", "count_true_cpu"
  def_alias "count_cpu", "count_true_cpu"
  bit_count_cpu "count_false_cpu"
  def_alias "count_0_cpu", "count_false_cpu"
  bit_reduce "all?", 1
  bit_reduce "any?", 0
  bit_stat "mean", "CUMO_BIT_STAT_MEAN"
  bit_stat "var", "CUMO_BIT_STAT_VAR"
  bit_stat "stddev", "CUMO_BIT_STAT_STDDEV"
  bit_stat "rms", "CUMO_BIT_STAT_RMS"
  def_method "none?", "none_p"
  def_method "where"
  def_method "where2"
  def_method "mask"
else

def_method "map_with_index", "map"

# Arithmetic

abs_desc =
  if is_complex
    "Returns the magnitude of each element, as a real array."
  elsif is_object
    "Returns the result of calling abs on each element."
  elsif is_unsigned
    "Returns the absolute value of each element, which is the element itself for this unsigned class."
  elsif is_int
    "Returns the absolute value of each element. The most negative value of this class raises Cumo::NArray::ValueError, since its absolute value does not fit."
  else
    "Returns the absolute value of each element."
  end
unary2 "abs", "rtype", "cRT", desc: abs_desc

binary "add", "+", desc: "Returns the elementwise sum of self and other."
binary "sub", "-", desc: "Returns the elementwise difference of self and other."
binary "mul", "*", desc: "Returns the elementwise product of self and other."
div_desc =
  if is_object
    "Returns the elementwise quotient of self and other, taken with the division of each element, so two Integer elements round the quotient down as Ruby does."
  elsif is_unsigned
    "Returns the elementwise quotient of self and other. An integer zero in other raises ZeroDivisionError, and a float in other promotes the division to floating point."
  elsif is_int
    "Returns the elementwise quotient of self and other. Two integers divide with the quotient rounded down as Ruby's Integer division does, so -7 divided by 2 is -4. An integer zero in other raises ZeroDivisionError, and a float in other promotes the division to floating point."
  elsif is_complex
    "Returns the elementwise quotient of self and other. A zero in other gives a NaN rather than raising."
  else
    "Returns the elementwise quotient of self and other. A zero in other gives an infinity or a NaN rather than raising."
  end
binary "div", "/", desc: div_desc

if !is_complex
  mod_desc =
    if is_object
      "Returns the elementwise modulo of self and other, taken with the modulo of each element, so an Integer element gives the remainder the sign of other as Ruby does."
    elsif is_unsigned
      "Returns the elementwise remainder of self divided by other. A zero in other raises ZeroDivisionError."
    elsif is_int
      "Returns the elementwise modulo of self and other, where a nonzero remainder takes the sign of other as Ruby's modulo does. A zero in other raises ZeroDivisionError."
    else
      "Returns the elementwise modulo of self and other, where a nonzero remainder takes the sign of other as Ruby's modulo does. An exact zero keeps the sign of self, and a zero in other gives a NaN where Ruby raises."
    end
  binary "mod", "%", desc: mod_desc
  divmod_desc =
    if is_object
      "Returns the elementwise quotient and remainder of self divided by other, taken with the divmod of each element."
    elsif is_unsigned
      "Returns the elementwise quotient and remainder of self divided by other. A zero in other raises ZeroDivisionError."
    elsif is_int
      "Returns the elementwise quotient and remainder of self divided by other, as Ruby's divmod does: the quotient is rounded down and the remainder takes the sign of other. A zero in other raises ZeroDivisionError."
    else
      "Returns the elementwise quotient and remainder of self divided by other, as Ruby's divmod does: the quotient is rounded down and a nonzero remainder takes the sign of other. A zero in other gives two NaNs where Ruby raises."
    end
  binary2 "divmod", desc: divmod_desc
end


if !is_bit
  pow_desc = "Returns each element of self raised to the matching element of other."
  pow_desc += " A negative integer exponent raises Cumo::NArray::ValueError, even where the result would be an integer." if is_int && !is_object
  pow_desc += " A negative element raised to a fractional power gives a NaN." if is_float && !is_complex && !is_object
  pow desc: pow_desc
  def_id "**","pow"
  def_alias "pow","**"
end

minus_desc = "Returns the elementwise negation of self."
if is_int && !is_object
  minus_desc += is_unsigned ? " The result wraps around, since this unsigned class holds no negative value." : " The most negative value of this class negates to itself, since its positive counterpart does not fit."
end
unary "minus", "-@", desc: minus_desc

reciprocal_desc =
  if is_unsigned
    "Returns one divided by each element in integer arithmetic, so 1 gives 1 and every larger element becomes zero. A zero element raises ZeroDivisionError."
  elsif is_int && !is_object
    "Returns one divided by each element in integer arithmetic, so every element but 1 and -1 becomes zero. A zero element raises ZeroDivisionError."
  elsif is_object
    "Returns one divided by each element, taken with the division of Ruby, so an Integer element rounds the quotient down."
  else
    "Returns one divided by each element."
  end
unary "reciprocal", desc: reciprocal_desc

sign_desc =
  if is_complex
    "Returns the sign of each element."
  elsif is_unsigned
    "Returns 0 for a zero element and 1 for any other, since this class holds no negative value."
  elsif is_object
    "Returns -1, 0 or 1 according to the sign of each element, found by comparing it with zero."
  elsif is_int
    "Returns -1, 0 or 1 according to the sign of each element."
  else
    "Returns -1, 0 or 1 according to the sign of each element. A zero, a negative zero included, gives zero, and a NaN gives a NaN."
  end
unary "sign", desc: sign_desc

square_desc = "Returns each element multiplied by itself."
square_desc += " The result wraps around when the product does not fit." if is_int && !is_object
unary "square", desc: square_desc

# Complex

if is_complex
  unary "conj", desc: "Returns the complex conjugate of each element."
  unary "im", desc: "Returns each element multiplied by the imaginary unit."
  unary2 "real", "rtype", "cRT", desc: "Returns the real part of each element, as a real array."
  unary2 "imag", "rtype", "cRT", desc: "Returns the imaginary part of each element, as a real array."
  unary2 "arg",  "rtype", "cRT", desc: "Returns the argument of each element, the angle in radians from the positive real axis, as a real array."
  def_alias "angle", "arg"
  set2 "set_imag", "rtype", "cRT"
  set2 "set_real", "rtype", "cRT"
  def_alias "imag=", "set_imag"
  def_alias "real=", "set_real"
else
  if is_object
    unary "conj", desc: "Returns the result of calling conj on each element."
  else
    def_alias "conj", "view", desc: "Returns a view of self. A real number is its own complex conjugate."
  end
  def_alias "im", "view"
end

def_alias "conjugate", "conj"

# base_cond

eq_desc = "Returns a bit set where self and other hold equal values. It compares elementwise, unlike the == operator, which answers one true or false for the whole array."
ne_desc = "Returns a bit set where self and other hold different values."
if is_float
  eq_desc += " A NaN equals nothing, itself included."
  ne_desc += " A NaN differs from everything, itself included."
end
cond_binary "eq", desc: eq_desc
cond_binary "ne", desc: ne_desc

# nearly_eq  : x=~y is true if |x-y| <= (|x|+|y|)*epsilon
if is_float
  nearly_eq_desc =
    if is_object
      "Returns a bit set where self and other are within the rounding error of a double: the difference is at most the sum of the two magnitudes times twice the epsilon of a double. Each element is read as a float first, so one that does not convert raises whatever the conversion raises."
    else
      "Returns a bit set where self and other are within the rounding error of the type the two promote to: the difference is at most the sum of the two magnitudes times twice its EPSILON."
    end
  cond_binary "nearly_eq", desc: nearly_eq_desc
else
  def_alias "nearly_eq", "eq"
end
def_alias "close_to", "nearly_eq"

# Integer
if is_int
  if is_object
    binary "bit_and", "&", desc: "Returns the elementwise bitwise and of self and other, taken with the & of each element."
    binary "bit_or" , "|", desc: "Returns the elementwise bitwise or of self and other, taken with the | of each element."
    binary "bit_xor", "^", desc: "Returns the elementwise bitwise exclusive or of self and other, taken with the ^ of each element."
    unary  "bit_not", "~", desc: "Returns the elementwise bitwise complement of self, taken with the ~ of each element."
    binary "left_shift", "<<", desc: "Returns each element with its bits shifted left by the matching element of other, taken with the shift of each element, so a Ruby Integer grows rather than dropping the bits."
    binary "right_shift", ">>", desc: "Returns each element with its bits shifted right by the matching element of other, taken with the shift of each element."
  else
    binary "bit_and", "&", desc: "Returns the elementwise bitwise and of self and other."
    binary "bit_or" , "|", desc: "Returns the elementwise bitwise or of self and other."
    binary "bit_xor", "^", desc: "Returns the elementwise bitwise exclusive or of self and other."
    unary  "bit_not", "~", desc: "Returns the elementwise bitwise complement of self."
    binary "left_shift", "<<", desc: "Returns each element with its bits shifted left by the matching element of other. Bits shifted past the width of the type the two promote to are dropped, where a Ruby Integer would grow instead."
    binary "right_shift", ">>", desc: "Returns each element with its bits shifted right by the matching element of other. " + (is_unsigned ? "Zeros fill the places left empty." : "The sign bit fills the places left empty, so a negative element stays negative.")
  end
  if !is_object
    whole = "Returns a view of self. An integer is already whole, so rounding leaves it as it is."
    def_alias "floor", "view", desc: whole
    def_alias "round", "view", desc: whole
    def_alias "ceil",  "view", desc: whole
    def_alias "trunc", "view", desc: whole
    def_alias "rint",  "view", desc: whole
  end
end

if is_float
  rounded = is_complex ? "Returns each element with its real and its imaginary part " : "Returns each element "
  if is_object
    unary "floor", desc: "Returns the result of calling floor on each element."
    unary "round", desc: "Returns the result of calling round on each element."
    unary "ceil", desc: "Returns the result of calling ceil on each element."
    unary "trunc", desc: "Returns the result of calling truncate on each element."
  else
    unary "floor", desc: rounded + "rounded down to an integral value."
    unary "round", desc: rounded + "rounded to the nearest integral value, with a half rounded away from zero."
    unary "ceil", desc: rounded + "rounded up to an integral value."
    unary "trunc", desc: rounded + "rounded toward zero to an integral value."
  end
  if !is_object
    unary "rint", desc: rounded + "rounded to the nearest integral value, with a half rounded to the even neighbour."
    binary "copysign", desc: is_complex ? "Returns each element with the sign of its real and of its imaginary part taken from the matching part of other." : "Returns each element of self with the sign of the matching element of other. A negative zero in other counts as a negative sign."
    if !is_complex
      cond_unary "signbit", desc: "Returns a bit set where the sign bit of the element is set, which a negative zero has."
      def_method "modf", "unary_ret2", desc: "Returns the fractional and the integral parts of each element."
    end
  end
end

if is_comparable
  compared_with = is_object ? " Elements are compared with their own comparison operator, and an exception it raises is passed on, such as the ArgumentError that comparing a String with an Integer raises." : ""
  cond_binary "gt", desc: "Returns a bit set where each element of self is greater than the matching element of other." + compared_with
  cond_binary "ge", desc: "Returns a bit set where each element of self is greater than or equal to the matching element of other." + compared_with
  cond_binary "lt", desc: "Returns a bit set where each element of self is less than the matching element of other." + compared_with
  cond_binary "le", desc: "Returns a bit set where each element of self is less than or equal to the matching element of other." + compared_with
  def_alias ">", "gt"
  def_alias ">=", "ge"
  def_alias "<", "lt"
  def_alias "<=", "le"
  def_method "clip"
end

# Float

if is_float
  if is_object
    unanswered = " An element that does not answer it counts as a no."
    cond_unary "isnan", desc: "Returns a bit set where the element answers nan? with true." + unanswered
    cond_unary "isinf", desc: "Returns a bit set where the element answers infinite? with a truthy value." + unanswered
    cond_unary "isposinf", desc: "Returns a bit set where the element answers infinite? with a truthy value and is greater than zero." + unanswered
    cond_unary "isneginf", desc: "Returns a bit set where the element answers infinite? with a truthy value and is less than zero." + unanswered
    cond_unary "isfinite", desc: "Returns a bit set where the element answers finite? with true." + unanswered
  else
    tested = is_complex ? "either part of the element is" : "the element is"
    cond_unary "isnan", desc: "Returns a bit set where #{tested} a NaN."
    cond_unary "isinf", desc: "Returns a bit set where #{tested} an infinity."
    cond_unary "isposinf", desc: "Returns a bit set where #{tested} a positive infinity."
    cond_unary "isneginf", desc: "Returns a bit set where #{tested} a negative infinity."
    cond_unary "isfinite", desc: is_complex ? "Returns a bit set where both parts of the element are finite." : "Returns a bit set where the element is neither an infinity nor a NaN."
  end
end

empty_raises = " An empty array raises Cumo::NArray::ShapeError."
nan_by_element = is_object ? " An element is a NaN if it answers nan? with true." : ""
nan_spreads = is_float ? " A NaN makes the result a NaN. With nan: true, a NaN is left out." + nan_by_element : ""
nan_left_out = is_float ? " A NaN is left out unless every element is a NaN. With nan: true, a NaN makes the result a NaN." + nan_by_element : ""
compared_by_element = is_object ? " Elements are compared with their own comparison operator. An exception it raises is passed on." : ""
# Int64 and UInt64 are already as wide as an integer sum gets.
wide_int = is_int && !is_object && !%w[int64 uint64].include?(get(:type_name))
wide_name = is_unsigned ? "UInt64" : "Int64"

if is_int && !is_object
  widened = lambda do |noun|
    if wide_int
      "Returns the #{noun} of the elements, computed in #{wide_name}, so it does not wrap around at the range of this class. It still wraps around past the range of #{wide_name}." + empty_raises
    else
      "Returns the #{noun} of the elements. It wraps around past the range of #{wide_name}." + empty_raises
    end
  end
  if is_unsigned
    accum "sum", "u_int64_t", "cumo_cUInt64", desc: widened.call("sum")
    accum "prod", "u_int64_t", "cumo_cUInt64", desc: widened.call("product")
  else
    accum "sum", "int64_t", "cumo_cInt64", desc: widened.call("sum")
    accum "prod", "int64_t", "cumo_cInt64", desc: widened.call("product")
  end
elsif is_object
  accum "sum", "dtype", "cT", desc: "Returns the sum of the elements. Each element is the receiver of + with the sum so far, which starts as the Integer 0. A String element therefore raises TypeError." + nan_spreads + empty_raises
  accum "prod", "dtype", "cT", desc: "Returns the product of the elements. Each element is the receiver of * with the product so far, which starts as the Integer 1." + nan_spreads + empty_raises
else
  accum "sum", "dtype", "cT", desc: "Returns the sum of the elements." + nan_spreads + empty_raises
  accum "prod", "dtype", "cT", desc: "Returns the product of the elements." + nan_spreads + empty_raises
end

if is_double_precision
  kahan_desc = "Returns the sum of the elements by compensated summation, in Neumaier's variant of Kahan's method. It keeps low-order digits that a plain sum can lose."
  kahan_desc += " For example, Cumo::DFloat[1e16, 1, -1e16].kahan_sum is 1.0, where sum returns 0.0." unless is_complex
  accum "kahan_sum", "dtype", "cT", desc: kahan_desc + nan_spreads + empty_raises
end

if is_float || (is_int && !is_object)
  spread_as =
    if is_complex
      " The result is real."
    elsif is_int && !is_object
      " It is computed in double precision."
    else
      ""
    end
  squared = is_complex || is_object ? "squared magnitudes" : "squares"
  mean_desc = "Returns the arithmetic mean of the elements."
  mean_desc += " It is computed in double precision, so a sum too large for the class does not wrap around." if is_int && !is_object
  var_desc = "Returns the sample variance of the elements. It divides the sum of the #{squared} of their distances from the mean by one less than the count. A single element gives a NaN." + spread_as
  stddev_desc = "Returns the sample standard deviation of the elements, the square root of the sample variance." + spread_as
  rms_desc = "Returns the root mean square of the elements. It is the square root of the mean of their #{squared}." + spread_as
  if is_float
    accum "mean", "dtype", "cT", desc: mean_desc + nan_spreads + empty_raises
    accum "stddev", "rtype", "cRT", desc: stddev_desc + nan_spreads + empty_raises
    accum "var", "rtype", "cRT", desc: var_desc + nan_spreads + empty_raises
    accum "rms", "rtype", "cRT", desc: rms_desc + nan_spreads + empty_raises
  else
    # An integer is exact but none of these are, so they answer in double.
    accum "mean", "double", "cumo_cDFloat", desc: mean_desc + empty_raises
    accum "stddev", "double", "cumo_cDFloat", desc: stddev_desc + empty_raises
    accum "var", "double", "cumo_cDFloat", desc: var_desc + empty_raises
    accum "rms", "double", "cumo_cDFloat", desc: rms_desc + empty_raises
  end
end

if %w[sfloat dfloat scomplex dcomplex].include?(get(:type_name))
  [%w[abs_sum sum], %w[abs_max largest], %w[abs_min smallest]].each do |name, what|
    desc = "Returns the #{what} of the absolute values of the elements, without making an array of them. A NaN makes the result a NaN. Cumo::Linalg.norm uses it."
    if is_complex
      accum name, "rtype", "cRT", private: true, nan_forms: false, desc: desc
    else
      accum name, "dtype", "cT", private: true, nan_forms: false, desc: desc
    end
  end
end

if is_comparable
  accum "min", "dtype", "cT", desc: "Returns the smallest element." + nan_left_out + compared_by_element + empty_raises
  accum "max", "dtype", "cT", desc: "Returns the largest element." + nan_left_out + compared_by_element + empty_raises
  ptp_desc = "Returns the largest element minus the smallest, in the element type of self."
  ptp_desc += " An integer class wraps around when the difference does not fit." if is_int && !is_object
  accum "ptp", "dtype", "cT", desc: ptp_desc + nan_left_out + compared_by_element + empty_raises
  index_nan = is_float ? " A NaN is left out, and a lane of nothing but NaNs gives the position of its first element. With nan: true, the result is the position of the first NaN." + nan_by_element : ""
  [%w[max_index largest], %w[min_index smallest]].each do |name, which|
    accum_index name,
                desc: "Returns the position of the #{which} element in the flattened self. This holds along an axis too, so the result indexes self.flatten. The first of equal elements wins." + index_nan + compared_by_element + empty_raises
  end
  accum_arg   "argmax"
  accum_arg   "argmin"
  minmax_nan = is_float ? " A NaN is left out unless every element is a NaN. With nan: true, both are a NaN." + nan_by_element : ""
  def_method "minmax", desc: "Returns the smallest and the largest element as a pair." + minmax_nan + compared_by_element + empty_raises
  def_module_function "maximum", "ewcomp", n_arg:2
  def_module_function "minimum", "ewcomp", n_arg:2
end

if is_int && !is_object
  def_method "bincount"
end

[%w[cumsum add sums sum +], %w[cumprod mul products product *]].each do |name, cmacro, nouns, noun, op|
  cum_desc = "Returns the running #{nouns} of the elements along the axis, in the element type of self. With no axis given and none marked on self, the #{nouns} run over all the elements in order and keep the shape of self."
  if is_object
    cum_desc += " The #{nouns} are taken with the #{op} of the elements."
  elsif wide_int
    cum_desc += " They wrap around at the range of this class, unlike #{name.delete_prefix('cum')}, which widens to #{wide_name}."
  elsif is_int
    cum_desc += " They wrap around past the range of this class."
  end
  cum_desc += " A NaN makes every later #{noun} a NaN. With nan: true, a NaN is left out." + nan_by_element if is_float
  cum name, cmacro, desc: cum_desc
end

# dot
mulsum_desc = "Returns the sum of the products of the matching elements of self and other."
mulsum_desc += " It does not conjugate either of them." if is_complex
if wide_int
  mulsum_desc += " It wraps around at the range of the class the two promote to, unlike sum, which widens to #{wide_name}."
elsif is_int && !is_object
  mulsum_desc += " It wraps around past the range of the class the two promote to."
end
accum_binary "mulsum", desc: mulsum_desc + nan_spreads + empty_raises
if (is_float || is_complex) && !is_object
  def_method "gemm"
end

# cudnn
if is_float && !is_complex && !is_object && !cudnn_dtype.empty?
  def_method "conv"
  def_method "conv_transpose"
  def_alias "conv_backward_data", "conv_transpose"
  def_method "conv_grad_w"
  def_alias "conv_backward_filter", "conv_grad_w"
  def_method "batch_norm"
  def_method "batch_norm_backward"
  def_method "fixed_batch_norm"
  def_method "pooling_forward" # max_pool, avg_pool
  def_method "pooling_backward"
end

# fused
if is_float && !is_complex && !is_object
  def_method "layer_norm"
  def_method "rms_norm"
  def_method "softmax"
  def_method "quantize_symmetric"
end

# rmsdev
# prod

# shuffle
# histogram

def_method "seq"
def_method "linspace_points", "linspace", private: true
if is_float
  def_method "logseq"
  def_method "logspace_points", "logspace", private: true
end
def_method "eye"
def_alias  "indgen", "seq"

def_method "rand"
if is_float && !is_object
  def_method "rand_norm"
end

# y = a[0] + a[1]*x + a[2]*x^2 + a[3]*x^3 + ... + a[n]*x^n
def_method "poly"

if is_comparable && !is_object
  sort_desc = "Returns the elements of self in ascending order. With no axis given and none marked on self, all the elements are sorted as one sequence and laid out in the shape of self."
  sort_desc += " A NaN sorts after every number." if is_float
  def_method "sort", desc: sort_desc
  def_method "sort_index"
  median_desc = "Returns the median of the elements, the middle one in sorted order. For an even count, it is the mean of the two middle ones"
  median_desc += is_int ? ", kept in the class of self." : "."
  def_method "median", desc: median_desc + nan_left_out + empty_raises
  # Cumo::NArray#searchsorted casts its operands before it calls this
  def_method "insertion_points", "searchsorted", private: true
end

unless is_object
  def_method "add_at"
end

# Math
# histogram

if has_math
fn = get(:full_class_name)
nm = get(:name)
is_c = is_complex

def_module do
  extend NMathMethod
  set ns_var: "cT"
  set class_name: cn
  set name: "#{nm}_math"
  set full_module_name: fn + "::Math"
  set module_name: "Math"
  set description: "Element-wise mathematical functions of #{cn}, such as sqrt, exp and sin."
  set module_var: "mTM"

  log_note = " Zero gives -Infinity, and a negative element gives a NaN."
  principal_or_real = lambda do |what, real_note|
    is_c ? "Returns the principal #{what} of each element of x." : "Returns the #{what} of each element of x.#{real_note}"
  end
  cbrt_desc =
    if is_c
      "Returns the principal cube root of each element of x, so the cube root of -8 is about 1+1.73i rather than -2."
    else
      "Returns the cube root of each element of x. A negative element gives a negative root."
    end
  asin_desc = "Returns the arcsine of each element of x, in radians from -pi/2 to pi/2. An element outside -1 to 1 gives a NaN."
  acos_desc = "Returns the arccosine of each element of x, in radians from 0 to pi. An element outside -1 to 1 gives a NaN."
  atan_desc = "Returns the arctangent of each element of x, in radians from -pi/2 to pi/2."

  math "sqrt", desc: principal_or_real.call("square root", " A negative element gives a NaN.")
  math "cbrt", desc: cbrt_desc
  math "log", desc: principal_or_real.call("natural logarithm", log_note)
  math "log2", desc: principal_or_real.call("base 2 logarithm", log_note)
  math "log10", desc: principal_or_real.call("base 10 logarithm", log_note)
  math "exp", desc: "Returns e raised to each element of x."
  math "exp2", desc: "Returns 2 raised to each element of x."
  math "exp10", desc: "Returns 10 raised to each element of x."
  math "sin", desc: "Returns the sine of each element of x, taken in radians."
  math "cos", desc: "Returns the cosine of each element of x, taken in radians."
  math "tan", desc: "Returns the tangent of each element of x, taken in radians."
  math "asin", desc: is_c ? "Returns the principal arcsine of each element of x." : asin_desc
  math "acos", desc: is_c ? "Returns the principal arccosine of each element of x." : acos_desc
  math "atan", desc: is_c ? "Returns the principal arctangent of each element of x." : atan_desc
  math "sinh", desc: "Returns the hyperbolic sine of each element of x."
  math "cosh", desc: "Returns the hyperbolic cosine of each element of x."
  math "tanh", desc: "Returns the hyperbolic tangent of each element of x."
  math "asinh", desc: principal_or_real.call("inverse hyperbolic sine", "")
  math "acosh", desc: principal_or_real.call("inverse hyperbolic cosine", " An element below 1 gives a NaN.")
  math "atanh", desc: principal_or_real.call("inverse hyperbolic tangent", " 1 and -1 give infinities, and an element beyond them gives a NaN.")
  math "sinc", desc: "Returns sin(x) / x for each element of x, the unnormalized sinc, which is 1 at zero."
  if !is_c
    math "atan2", 2, desc: "Returns the angle in radians from the positive x axis to the point (a2, a1) for each pair of elements, as Ruby's Math.atan2(y, x) does. It lies from -pi to pi. Where a2 is negative, a negative zero included, the sign of a zero a1 chooses between pi and -pi."
    math "hypot", 2, desc: "Returns sqrt(a1**2 + a2**2) for each pair of elements. The squares do not overflow on the way, though the result can still exceed the range of the class."
    math "erf", desc: "Returns the error function of each element of x."
    math "erfc", desc: "Returns the complementary error function 1 - erf(x) of each element of x. It is computed directly rather than by subtracting, which keeps precision where erf(x) is close to 1."
    math "gelu", desc: "Returns x * Phi(x) for each element of x, where Phi is the standard normal cumulative distribution, computed with erf. gelu_tanh is the tanh approximation."
    math "gelu_tanh", desc: "Returns the tanh approximation of gelu, 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x**3))), for each element of x."
    math "silu", desc: "Returns x / (1 + exp(-x)) for each element of x, which is x * sigmoid(x)."
    math "sigmoid", desc: "Returns 1 / (1 + exp(-x)) for each element of x. It approaches 0 for a large negative x and 1 for a large positive x, without overflowing."
    math "softplus", desc: "Returns log(1 + exp(x)) for each element of x. It returns x itself where exp(x) would overflow."
    math "log1p", desc: "Returns log(1 + x) for each element of x. It stays accurate for x near zero."
    math "expm1", desc: "Returns exp(x) - 1 for each element of x. It stays accurate for x near zero."
    math "ldexp", 2, desc: "Returns a1 * 2**a2 for each pair of elements, with a2 truncated toward zero to an integer."
    math "frexp", 1, "frexp"
  end
end
end

end # other than Bit
