<% children.each do |c|%>
<%= c.result %>

<% end %>
/*
  <%=description%>
  @overload store(other)
    @param [Object] other
    @return [Cumo::<%=class_name%>] self
*/
static VALUE
<%=c_func(1)%>(VALUE self, VALUE obj)
{
    VALUE r, klass;

    if (RB_TYPE_P(obj, T_ARRAY)) {
        obj = cumo_na_copy_overlapping_rows(self, obj);
    } else if (cumo_na_store_overlaps(self, obj)) {
        obj = cumo_na_copy(obj);
        if (cumo_na_store_overlaps(self, obj)) {
            rb_raise(rb_eRuntimeError, "copy did not answer an array apart from the destination");
        }
    }
    klass = rb_obj_class(obj);

    <% definitions.each do |x| %>
    if (<%=x.condition("klass")%>) {
        <%=x.c_func%>(self,obj);
        return self;
    }
    <% end %>

    // No dtype named itself, so one of them may still be an ancestor.
    <% definitions.select { |x| x.class == Store }.each do |x| %>
    if (<%=x.subclass_condition("klass")%>) {
        <%=x.c_func%>(self,obj);
        return self;
    }
    <% end %>

    if (CumoIsNArray(obj)) {
        r = rb_funcall(obj, rb_intern("coerce_cast"), 1, cT);
        if (rb_obj_class(r)==cT) {
            <%=c_func%>(self,r);
            return self;
        }
    }

    <% if is_object %>
    robject_store_numeric(self,obj);
    <% else %>
    rb_raise(cumo_na_eCastError, "unknown conversion from %s to %s",
             rb_class2name(rb_obj_class(obj)),
             rb_class2name(rb_obj_class(self)));
    <% end %>
    return self;
}
