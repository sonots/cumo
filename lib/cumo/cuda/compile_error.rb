# frozen_string_literal: true

module Cumo::CUDA
  # Raised when NVRTC fails to compile a kernel. Its message is the log of
  # NVRTC, and dump writes the source with it.
  class CompileError < StandardError
    # Creates the error for a kernel that NVRTC failed to compile, or whose
    # PTX it failed to give.
    # @param msg [String] the log of NVRTC, which message returns
    # @param source [String] the CUDA C source of the kernel
    # @param name [String] the name the source was compiled under
    # @param options [Array<String>] the options given to NVRTC
    def initialize(msg, source, name, options)
      @msg = msg
      @source = source
      @name = name
      @options = options
    end

    # The log of NVRTC.
    def message
      @msg
    end

    # The log of NVRTC.
    def to_s
      @msg
    end

    # Writes the log, the name, the options and the source with line numbers
    # to io.
    def dump(io)
      lines = @source.split("\n")
      digits = Math.log10(lines.size).floor + 1
      linum_fmt = "%0#{digits}d "
      io.puts("NVRTC compilation error: #{@msg}")
      io.puts("-----")
      io.puts("Name: #{@name}")
      io.puts("Options: #{@options.join(' ')}")
      io.puts("CUDA source:")
      lines.each.with_index do |line, i|
        io.puts(linum_fmt.sprintf(i + 1) << line.rstrip)
      end
      io.puts("-----")
      io.flush
    end
  end
end
