# frozen_string_literal: true

require "English"
require "open3"
require "rbconfig"
require_relative "cl"
require_relative "nvcc"

module MakeMakefileCuda
  class CLI
    attr_reader :argv

    def initialize(argv, mswin: RUBY_PLATFORM.include?("mswin"))
      @argv = argv.map { |e| e.dup }
      @mswin = mswin
    end

    def run
      if cu_file?
        puts "[given options]: #{argv.join(' ')}"
        run_command!(*nvcc_command)
      elsif c_file?
        run_command!(*c_command)
      elsif cxx_file?
        run_command!(*cxx_command)
      else
        raise 'something wrong'
      end
    end

    # private

    def run_command!(*args)
      command = args.join(' ')
      puts colorize(:green, command)
      # cl and nvcc take the spaces of a path as they are, without a shell.
      @mswin ? system(*args) : system(command)
      exit($CHILD_STATUS.exitstatus)
    end

    # TODO(sonots): Make it possible to configure "nvcc" and additional arguments
    def nvcc_command
      options = @mswin ? MakeMakefileCuda::Cl.to_nvcc(argv) : [MakeMakefileCuda::Nvcc.generate(argv).strip]
      ["nvcc", *options, "-Xfatbin=-compress-all", *generate_code.map { |code| "--generate-code=#{code}" }]
    end

    def generate_code
      if ENV['CUMO_NVCC_GENERATE_CODE']
        ENV['CUMO_NVCC_GENERATE_CODE'].split
      else
        capability = gpu_capability
        unless capability
          # Ref. https://en.wikipedia.org/wiki/CUDA
          if cuda_version >= Gem::Version.new("13.0")
            # CUDA 13.0
            capability = [75, 80, 86, 87, 89, 90, 100, 103, 110, 120, 121]
          elsif cuda_version >= Gem::Version.new("12.9")
            # CUDA 12.9
            capability = [50, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90, 100, 103, 120, 121]
          elsif cuda_version >= Gem::Version.new("12.8")
            # CUDA 12.8
            capability = [50, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90, 100, 120]
          elsif cuda_version >= Gem::Version.new("12.0")
            # CUDA 12.0 – 12.6
            capability = [50, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90]
          elsif cuda_version >= Gem::Version.new("11.8")
            # CUDA 11.8
            capability = [35, 50, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90]
          else
            # CUDA 11.0
            capability = [35, 50, 60, 61, 62, 70, 72, 75, 80]
          end
        end

        capability.map { |arch| "arch=compute_#{arch},code=sm_#{arch}" }
      end
    end

    # Not find_executable, which writes to mkmf.log. Compilers running at once
    # would share it.
    def gpu_capability
      arch_version, status = Open3.capture2("nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader")
      [(arch_version.to_f * 10).to_i] if status.success? && !arch_version.strip.empty?
    rescue Errno::ENOENT
      nil
    end

    def c_command
      [*compiler("CC"), *argv[1..-1]]
    end

    def cxx_command
      [*compiler("CXX"), *argv[1..-1]]
    end

    def compiler(name)
      @mswin ? RbConfig::CONFIG[name].split : RbConfig::CONFIG[name]
    end

    def src_file
      argv.last # *.{c,cc,cpp,cu}
    end

    def mkmf_cu_ext
      argv.first # --mkmf-cu-ext={c|cxx}
    end

    def cu_file?
      src_file.end_with?('.cu')
    end

    def c_file?
      !cu_file? and mkmf_cu_ext.end_with?('=c')
    end

    def cxx_file?
      !cu_file? and mkmf_cu_ext.end_with?('=cxx')
    end

    COLOR_CODES = {
      red: 31,
      green: 32,
      yellow: 33,
      blue: 34,
      magenta: 35,
      cyan: 36
    }

    def colorize(code, str)
      raise "#{color_code} is not supported" unless COLOR_CODES[code]
      "\e[#{COLOR_CODES[code]}m#{str}\e[0m"
    end

    def cuda_version
      @cuda_version ||= begin
        output = `nvcc --version`
        if output =~ /Cuda compilation tools, release ([^,]*),/
          Gem::Version.new($1)
        end
      end
    end
  end
end
