# frozen_string_literal: true

# YARD looks for the original of a C alias only among the instance methods of
# the same class, and lists every alias only beside that original. An alias of
# an alias, or of a method inherited from Cumo::NArray, then shows nowhere.
module CumoYardAliases
  def handle_alias(var_name, new_name, old_name)
    namespace = namespace_for_variable(var_name)
    return super if namespace.nil?

    target = old_name.to_sym
    seen = []
    while (obj = namespace.child(name: target, scope: :instance))&.is_alias? && !seen.include?(target)
      seen << target
      target = namespace.aliases[obj]
    end
    return super(var_name, new_name, target.to_s) if namespace.child(name: target, scope: :instance)

    _, comment = override_comments.find { |name, c| c.file == statement.file && name == new_name }
    return super unless comment

    meth = register YARD::CodeObjects::MethodObject.new(namespace, new_name.to_sym, :instance) do |o|
      register_visibility(o, visibility)
      register_file_info(o, statement.file, statement.line)
    end
    meth.signature = "def #{new_name}"
    register_docstring(meth, comment.source, comment)
  end
end

YARD::Handlers::C::AliasHandler.prepend(CumoYardAliases)
