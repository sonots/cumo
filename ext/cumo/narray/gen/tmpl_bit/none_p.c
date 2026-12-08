/*
  Returns true if no bit is one, the opposite of any?.
  With no argument and no mark, it reduces the whole and returns true or false, and an empty bit set gives true.
  An axis named by an argument or the axis keyword, or a [:sum, true] mark on the receiver, returns the Cumo::Bit it reduced to, which holds 1 where no bit along the axis is one, or true or false where the mark leaves no axis.
  An empty list names no axis, and keepdims: true returns a Cumo::Bit.
  @overload <%=name%>(axis:nil, keepdims:false)
    @param [Integer,Array,Range] axis  axes to be reduced. Integers and Ranges can also be given as positional arguments, where an Array is not accepted.
    @param [Boolean] keepdims (keyword) If true, the reduced axes are left in the result array as dimensions with size one.
    @return [TrueClass,FalseClass,Cumo::Bit]
*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE *argv, VALUE self)
{
    VALUE v;

    v = <%=find_tmpl("any?").c_func%>(argc,argv,self);

    if (v==Qtrue) {
        return Qfalse;
    } else if (v==Qfalse) {
        return Qtrue;
    }
    return <%=find_tmpl("not").c_func%>(v);
}
