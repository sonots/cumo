# frozen_string_literal: true

ENV['CUDA_MODULE_LOADING'] ||= 'LAZY'

so = File.join(__dir__, 'cumo.so')
unless File.exist?(so)
  # RubyGems can keep cumo.so outside lib, in a directory it adds to $LOAD_PATH.
  # While another cumo gem is active, the one found there is not for these files.
  spec = Gem.loaded_specs['cumo'] if defined?(Gem.loaded_specs)
  if spec.nil? || File.identical?(File.join(spec.full_gem_path, 'lib'), __dir__)
    so = $LOAD_PATH.resolve_feature_path('cumo.so')&.last || so
  end
end
require_relative so
require_relative 'cumo/cuda'
require_relative 'cumo/narray/extra'
require_relative 'cumo/version'
