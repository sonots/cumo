# frozen_string_literal: true

# YARD looks for the original of a C alias only among the instance methods of
# the same class, and lists an alias only beside that original. An alias of an
# alias, or of a method inherited from Cumo::NArray, then shows nowhere.
module CumoYardAliases
  def handle_alias(var_name, new_name, old_name)
    super
    namespace = namespace_for_variable(var_name)
    meth = namespace&.child(name: new_name.to_sym, scope: :instance)
    return unless meth && namespace.aliases.key?(meth)

    final, defined_here = follow(namespace, old_name.to_sym)
    if defined_here
      immediate = namespace.child(name: old_name.to_sym, scope: :instance)
      original = namespace.child(name: final, scope: :instance)
      namespace.aliases[meth] = final if final != meth.name && immediate.source == original.source
    elsif (comment = statement.comments) && comment.source.match?(/\S/)
      promote(namespace, meth, comment, final)
    end
  end

  private

  # Follows an alias chain within the class. Returns the last name reached and
  # whether a method of the class, not another alias, defines it.
  def follow(namespace, name)
    seen = []
    loop do
      obj = namespace.child(name: name, scope: :instance)
      return [name, false] unless obj
      return [name, true] unless namespace.aliases.key?(obj)
      return [name, false] if seen.include?(name)

      seen << name
      name = namespace.aliases[obj]
    end
  end

  def promote(namespace, meth, comment, original_name)
    namespace.aliases.delete(meth)
    register_docstring(meth, comment.source, comment)
    inherited = inherited_method(namespace, original_name)
    return unless inherited

    meth.parameters = inherited.parameters
    register_visibility(meth, inherited.visibility)
  end

  def inherited_method(namespace, name)
    klass = namespace.respond_to?(:superclass) ? namespace.superclass : nil
    while klass.is_a?(YARD::CodeObjects::ClassObject)
      found = klass.child(name: name, scope: :instance)
      return found if found

      klass = klass.superclass
    end
    nil
  end
end

# Leave YARD as it is if the hook it relies on has changed shape.
if YARD::Handlers::C::HandlerMethods.instance_method(:handle_alias).arity == 3
  YARD::Handlers::C::AliasHandler.prepend(CumoYardAliases)
end
