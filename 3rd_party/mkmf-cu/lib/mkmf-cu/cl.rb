# frozen_string_literal: true

module MakeMakefileCuda
  # The command line of cl, the compiler of MSVC.
  module Cl
    # Generate (convert) NVCC arguments from cl arguments. What only cl takes,
    # such as warnings and debug information, is left out.
    def self.to_nvcc(argv)
      options = argv.flat_map do |arg|
        case arg
        when "-c", /\A-[IDU]/ then [arg]
        when /\A-Fo/ then ["-o", arg.delete_prefix("-Fo")]
        when /\A-T[cp]/ then [arg[3..]]
        when /\A-std:/ then ["-std=#{arg.delete_prefix('-std:')}"]
        when /\A-O2/ then ["-Xcompiler", "/O2"]
        when /\A-M[DT]d?\z/, "-EHsc", "-Zc:preprocessor" then ["-Xcompiler", arg.sub("-", "/")]
        else []
        end
      end
      ["-Xcompiler", "/utf-8", *options]
    end
  end
end
