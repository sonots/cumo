#include <ruby.h>
#include "cumo/narray.h"

VALUE cumo_mNMath;
extern VALUE cumo_mDFloatMath, cumo_mDComplexMath;
extern VALUE cumo_mSFloatMath, cumo_mSComplexMath;
extern VALUE cumo_mHFloatMath;
extern VALUE cumo_mBFloatMath;
static ID cumo_id_send;
static ID cumo_id_UPCAST;
static ID cumo_id_DISPATCH;
static ID cumo_id_extract;

static VALUE
cumo_na_type_s_upcast(VALUE type1, VALUE type2)
{
    VALUE upcast_hash;
    VALUE result_type;

    if (type1==type2) return type1;
    upcast_hash = rb_const_get(type1, cumo_id_UPCAST);
    result_type = rb_hash_aref(upcast_hash, type2);
    if (NIL_P(result_type)) {
        if (TYPE(type2)==T_CLASS) {
            if ( RTEST(rb_class_inherited_p(type2,cNArray)) ) {
                upcast_hash = rb_const_get(type2, cumo_id_UPCAST);
                result_type = rb_hash_aref(upcast_hash, type1);
            }
        }
    }
    return result_type;
}


static VALUE cumo_na_math_cast2(VALUE type1, VALUE type2)
{
    if ( RTEST(rb_class_inherited_p( type1, cNArray )) ){
	return cumo_na_type_s_upcast( type1, type2 );
    }
    if ( RTEST(rb_class_inherited_p( type2, cNArray )) ){
	return cumo_na_type_s_upcast( type2, type1 );
    }
    // Unreachable from cumo_na_mathcast for the same reason the Float and
    // Complex rows of DISPATCH went away: type1 is always an NArray class.
    if ( RTEST(rb_class_inherited_p( type1, rb_cNumeric )) &&
	 RTEST(rb_class_inherited_p( type2, rb_cNumeric )) ){
	if ( RTEST(rb_class_inherited_p( type1, rb_cComplex)) ||
	     RTEST(rb_class_inherited_p( type2, rb_cComplex )) ){
	    return rb_cComplex;
	}
	return rb_cFloat;
    }
    return type2;
}


VALUE cumo_na_ary_composition_dtype(VALUE);

static VALUE cumo_na_math_dtype(VALUE arg)
{
    VALUE type = cumo_na_ary_composition_dtype(arg);

    if (NIL_P(type)) {
        rb_raise(rb_eTypeError,"no type of NArray fits an Array of nils");
    }
    // a Rational, a BigDecimal and the like count as a Float
    if (type == cumo_cRObject && rb_obj_is_kind_of(arg, rb_cNumeric)) {
        return cumo_cDFloat;
    }
    return type;
}

static VALUE cumo_na_mathcast(int argc, VALUE *argv)
{
    VALUE type, type2;
    int i;

    type = cumo_na_math_dtype(argv[0]);
    for (i=1; i<argc; i++) {
        type2 = cumo_na_math_dtype(argv[i]);
        type = cumo_na_math_cast2(type, type2);
        if (NIL_P(type)) {
            rb_raise(rb_eTypeError,"includes unknown DataType for upcast");
        }
    }
    return type;
}


/*
  Dispatches method to Math module of upcasted type,
  eg, Cumo::DFloat::Math.
  @overload method_missing(name, arg, *rest)
    @param [Symbol] name  method name.
    @param [NArray,Numeric,Array] arg  input array.
    @param [NArray,Numeric,Array] rest  further input arrays.
    @return [NArray] result.
*/
static VALUE cumo_na_math_method_missing(int argc, VALUE *argv, VALUE mod)
{
    VALUE type, ans, typemod, hash;
    if (argc>1) {
	type = cumo_na_mathcast(argc-1,argv+1);

	hash = rb_const_get(mod, cumo_id_DISPATCH);
	typemod = rb_hash_aref( hash, type );
	if (NIL_P(typemod)) {
	    rb_raise(rb_eTypeError,"%s is unknown for Cumo::NMath",
		     rb_class2name(type));
	}

	ans = rb_funcall2(typemod,cumo_id_send,argc,argv);

	if (!RTEST(rb_class_inherited_p(type,cNArray)) &&
	    CumoIsNArray(ans) ) {
	    ans = rb_funcall(ans,cumo_id_extract,0);
	}
	return ans;
    }
    rb_raise(rb_eArgError,"argument or method missing");
    return Qnil;
}


/*
  Tells whether method_missing would find the method, so that respond_to?
  returns true for sqrt and gelu, as it does for a defined method.
  The dtype decides which Math module a call lands in and respond_to? is not
  given one, so this asks the module that a call can reach with the widest set
  of methods. Every other module a call can reach defines a subset of those.
  @overload respond_to_missing?(name,include_private)
    @param [Symbol] name  method name.
    @param [Boolean] include_private  whether to look at private methods too.
    @return [Boolean]
*/
static VALUE
cumo_na_math_respond_to_missing_p(VALUE mod, VALUE name, VALUE include_private)
{
    VALUE typemod;
    ID id = rb_check_id(&name);

    if (!id) {  // a name nothing has interned cannot be a method anywhere
        return Qfalse;
    }
    typemod = rb_hash_aref(rb_const_get(mod, cumo_id_DISPATCH), cumo_cDFloat);
    if (NIL_P(typemod)) {
        return Qfalse;
    }
    return rb_obj_respond_to(typemod, id, RTEST(include_private)) ? Qtrue : Qfalse;
}


void
Init_cumo_na_math()
{
    VALUE hCast;

    /*
      Document-module: Cumo::NMath

      Element-wise mathematical functions for numeric arrays and numbers, such
      as Cumo::NMath.sqrt(x). A call goes to the Math module of the type its
      arguments upcast to, which DISPATCH gives, and integer types go to
      Cumo::DFloat::Math, so Cumo::NMath.sqrt(4) returns a 0-dimensional
      Cumo::DFloat. Bit and RObject arrays raise TypeError.
    */
    cumo_mNMath = rb_define_module_under(mCumo, "NMath");
    rb_define_singleton_method(cumo_mNMath, "method_missing", cumo_na_math_method_missing, -1);
    rb_define_singleton_method(cumo_mNMath, "respond_to_missing?", cumo_na_math_respond_to_missing_p, 2);

    /* yard and rdoc split a constant's comment into its value and its
       description at the first colon that is not escaped, and rdoc looks
       for the value on the first line only. */
    hCast = rb_hash_new();
    /* {Cumo\:\:Int64=>Cumo\:\:DFloat\:\:Math, Cumo\:\:Int32=>Cumo\:\:DFloat\:\:Math, Cumo\:\:Int16=>Cumo\:\:DFloat\:\:Math, Cumo\:\:Int8=>Cumo\:\:DFloat\:\:Math, Cumo\:\:UInt64=>Cumo\:\:DFloat\:\:Math, Cumo\:\:UInt32=>Cumo\:\:DFloat\:\:Math, Cumo\:\:UInt16=>Cumo\:\:DFloat\:\:Math, Cumo\:\:UInt8=>Cumo\:\:DFloat\:\:Math, Cumo\:\:DFloat=>Cumo\:\:DFloat\:\:Math, Cumo\:\:DComplex=>Cumo\:\:DComplex\:\:Math, Cumo\:\:SFloat=>Cumo\:\:SFloat\:\:Math, Cumo\:\:HFloat=>Cumo\:\:HFloat\:\:Math, Cumo\:\:BFloat=>Cumo\:\:BFloat\:\:Math, Cumo\:\:SComplex=>Cumo\:\:SComplex\:\:Math}:
       The Math module that NMath uses for each numeric NArray class, a
       Hash from the class to the module. */
    rb_define_const(cumo_mNMath, "DISPATCH", hCast);
    rb_hash_aset(hCast, cumo_cInt64,    cumo_mDFloatMath);
    rb_hash_aset(hCast, cumo_cInt32,    cumo_mDFloatMath);
    rb_hash_aset(hCast, cumo_cInt16,    cumo_mDFloatMath);
    rb_hash_aset(hCast, cumo_cInt8,     cumo_mDFloatMath);
    rb_hash_aset(hCast, cumo_cUInt64,   cumo_mDFloatMath);
    rb_hash_aset(hCast, cumo_cUInt32,   cumo_mDFloatMath);
    rb_hash_aset(hCast, cumo_cUInt16,   cumo_mDFloatMath);
    rb_hash_aset(hCast, cumo_cUInt8,    cumo_mDFloatMath);
    rb_hash_aset(hCast, cumo_cDFloat,   cumo_mDFloatMath);
    rb_hash_aset(hCast, cumo_cDFloat,   cumo_mDFloatMath);
    rb_hash_aset(hCast, cumo_cDComplex, cumo_mDComplexMath);
    rb_hash_aset(hCast, cumo_cSFloat,   cumo_mSFloatMath);
    rb_hash_aset(hCast, cumo_cHFloat,   cumo_mHFloatMath);
    rb_hash_aset(hCast, cumo_cBFloat,   cumo_mBFloatMath);
    rb_hash_aset(hCast, cumo_cSComplex, cumo_mSComplexMath);
    // A bare Ruby numeric used to be sent to ::Math from here, under keys of
    // Integer, Float and Complex. cumo_na_mathcast asks
    // cumo_na_ary_composition_dtype for the type first, and that answers an
    // NArray class for one of those, so the keys were never looked up: a
    // Float takes the Cumo::DFloat row and a Complex the Cumo::DComplex one.
    // Sending them to ::Math instead would lose gelu and the rest, which
    // ::Math does not define.

    cumo_id_send     = rb_intern("send");
    cumo_id_UPCAST   = rb_intern("UPCAST");
    cumo_id_DISPATCH = rb_intern("DISPATCH");
    cumo_id_extract  = rb_intern("extract");
}
