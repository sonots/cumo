<% if !is_object && !is_bit %>
void cumo_<%=type_name%>_new_dim0_kernel_launch(dtype *ptr, dtype x);
<% end %>

/*
  Allocates the memory of an array made by new, which has none until then.
<% if is_object %>
  Each element is nil.
<% else %>
  The elements are not initialized, except that a 0-dimensional array cast
  from a number gets that number.
<% end %>
  An empty array gets no memory. On a view it allocates the array the view
  looks into. An array that has its memory already keeps it.

  @return [Cumo::<%=class_name%>] self
*/
static VALUE
<%=c_func(0)%>(VALUE self)
{
    cumo_narray_t *na;
    void *ptr;
    <% if !is_object && !is_bit %>
    VALUE num;
    dtype x;
    <% end %>

    CumoGetNArray(self,na);

    switch(CUMO_NA_TYPE(na)) {
    case CUMO_NARRAY_DATA_T:
        <% if !is_object && !is_bit %>
        // A scalar cast lazily kept its value on the Ruby side. Converting it
        // can run Ruby, which is free to switch the stream or to give this
        // array its memory, so that comes before any is taken.
        num = rb_attr_get(self, cumo_id_pending_scalar);
        if (!NIL_P(num)) {
            x = m_num_to_data(num);
            num = rb_attr_get(self, cumo_id_pending_scalar);
        }
        <% end %>
        ptr = CUMO_NA_DATA_PTR(na);
        if (na->size > 0 && ptr == NULL) {
            if (na->size > SIZE_MAX / sizeof(dtype)) {
                rb_raise(rb_eRangeError, "total byte size of data is too large");
            }
            <% if is_object %>
            ptr = xmalloc(sizeof(dtype) * na->size);
            {   size_t i;
                VALUE *a = (VALUE*)ptr;
                for (i=na->size; i--;) {
                    *a++ = Qnil;
                }
            }
            <% else %>
            ptr = cumo_cuda_runtime_malloc(sizeof(dtype) * na->size);
            <% end %>
            CUMO_NA_DATA_PTR(na) = ptr;
            <% unless is_object %>
            // Device memory never passes through ruby_xmalloc, so the GC sees a
            // few-byte object holding an arbitrarily large buffer and does not
            // run until the host itself runs out.
            rb_gc_adjust_memory_usage(sizeof(dtype) * na->size);
            cumo_na_keep_young_if_large(self, sizeof(dtype) * na->size);
            <% end %>
        }
        <% if !is_object && !is_bit %>
        // No buffer is taken for an empty array, and the fill would hand the
        // kernel a pointer to nothing.
        if (!NIL_P(num) && CUMO_NA_DATA_PTR(na) != NULL) {
            if (!OBJ_FROZEN(self)) {
                rb_ivar_set(self, cumo_id_pending_scalar, Qnil);
            }
            cumo_<%=type_name%>_new_dim0_kernel_launch((dtype*)CUMO_NA_DATA_PTR(na), x);
            if (cumo_cuda_stream() == 0) {
                CUMO_NA_FL1_SET(self, CUMO_NA_FL1_FILL_QUEUED);
            } else {
                CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("allocate", "<%=type_name%>");
                cumo_cuda_runtime_device_synchronize();
            }
        }
        <% end %>
        break;
    case CUMO_NARRAY_VIEW_T:
        rb_funcall(CUMO_NA_VIEW_DATA(na), rb_intern("allocate"), 0);
        break;
    case CUMO_NARRAY_FILEMAP_T:
        //ptr = ((cumo_narray_filemap_t*)na)->ptr;
        // to be implemented
    default:
        rb_bug("invalid narray type : %d",CUMO_NA_TYPE(na));
    }
    return self;
}
