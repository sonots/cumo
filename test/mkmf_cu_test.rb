# frozen_string_literal: true

require_relative "test_helper"
require "fileutils"
require "open3"
require "tmpdir"
require_relative "../3rd_party/mkmf-cu/lib/mkmf-cu/cli"

class MkmfCuTest < Test::Unit::TestCase
  CUDA_INCLUDE = "-IC:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.5\\include"

  # What the Makefile of a Ruby for mswin gives.
  MSWIN_ARGV = (
    %w[--mkmf-cu-ext=cxx -I. -I./include -MD -Z7 -W2 -wd4100 -we4013 -O2sy- -Zc:inline -Zm600 -std:c++17 -EHsc] +
    %w[-Zc:preprocessor -DNOMINMAX -DCUFFT_FOUND -DHAVE_STDINT_H] + [CUDA_INCLUDE] +
    %w[-D_WIN32_WINNT=_WIN32_WINNT_WIN8 -Fobit_kernel.obj -c -Tpnarray/types/bit_kernel.cu]
  ).freeze

  NVCC_ARGV = (
    %w[-Xcompiler /utf-8 -I. -I./include -Xcompiler /MD -Xcompiler /O2 -std=c++17 -Xcompiler /EHsc] +
    %w[-Xcompiler /Zc:preprocessor -DNOMINMAX -DCUFFT_FOUND -DHAVE_STDINT_H] + [CUDA_INCLUDE] +
    %w[-D_WIN32_WINNT=_WIN32_WINNT_WIN8 -o bit_kernel.obj -c narray/types/bit_kernel.cu]
  ).freeze

  def test_nvcc_arguments_from_the_ones_of_cl
    assert_equal(NVCC_ARGV, MakeMakefileCuda::Cl.to_nvcc(MSWIN_ARGV))
  end

  def test_nvcc_command_on_mswin
    command = with_generate_code("arch=compute_75,code=sm_75 arch=compute_80,code=sm_80") do
      MakeMakefileCuda::CLI.new(MSWIN_ARGV, mswin: true).nvcc_command
    end
    codes = %w[--generate-code=arch=compute_75,code=sm_75 --generate-code=arch=compute_80,code=sm_80]
    assert_equal(["nvcc", *NVCC_ARGV, "-Xfatbin=-compress-all", *codes], command)
  end

  def test_c_and_cxx_commands_on_mswin
    with_compiler("cl -nologo -source-charset:utf-8") do
      command = MakeMakefileCuda::CLI.new(["--mkmf-cu-ext=c", "-c", "-Tc./cumo.c"], mswin: true).c_command
      assert_equal(["cl", "-nologo", "-source-charset:utf-8", "-c", "-Tc./cumo.c"], command)
      command = MakeMakefileCuda::CLI.new(["--mkmf-cu-ext=cxx", "-c", "-Tp./cuda/driver.cpp"], mswin: true).cxx_command
      assert_equal(["cl", "-nologo", "-source-charset:utf-8", "-c", "-Tp./cuda/driver.cpp"], command)
    end
  end

  def test_parallel_nmake_makes_every_target
    targets = Array.new(50) { |i| "t#{i}.obj" }
    status, made = parallel_nmake(targets)
    assert(status.success?)
    assert_equal(targets.sort, made.sort)
  end

  def test_parallel_nmake_stops_at_a_failure
    status, made = parallel_nmake(["bad", *Array.new(5000) { |i| "t#{i}.obj" }])
    assert_false(status.success?)
    assert_operator(made.size, :<, 5000)
  end

  def test_build_in_a_path_with_spaces
    omit("This test runs make, not nmake.") if Gem.win_platform?
    Dir.mktmpdir do |tmpdir|
      dir = "#{tmpdir}/path with spaces"
      copy_sources(dir)
      [[RbConfig.ruby, "extconf.rb"], %w[make cumo.o narray/types/bit.c narray/types/bit_kernel.cu]].each do |command|
        log, status = Open3.capture2e({ "DTYPE" => nil }, *command, chdir: "#{dir}/ext/cumo")
        assert(status.success?, log)
      end
    end
  end

  def test_extconf_stops_at_an_old_cuda
    log, status = extconf_with_cuda("11.8")
    assert_false(status.success?, log)
    assert_match(/CUDA 11\.8 is too old.*gem install cumo -v 0\.20\.0/m, log)
  end

  def test_extconf_takes_the_oldest_cuda
    log, status = extconf_with_cuda(Cumo::CUDA_MIN_VERSION, "--disable-gems")
    assert(status.success?, log)
  end

  private

  def extconf_with_cuda(version, *options)
    omit("The nvcc of this test is a shell script.") if Gem.win_platform?
    Dir.mktmpdir do |dir|
      copy_sources(dir)
      Dir.mkdir("#{dir}/bin")
      File.write("#{dir}/bin/nvcc", <<~SH, perm: 0o755)
        #!/bin/sh
        echo "Cuda compilation tools, release #{version}, V#{version}.0"
      SH
      # RUBYOPT of bundle exec loads RubyGems in spite of --disable-gems.
      Open3.capture2e({ "PATH" => "#{dir}/bin:#{ENV.fetch('PATH')}", "RUBYOPT" => nil },
                      RbConfig.ruby, *options, "extconf.rb", chdir: "#{dir}/ext/cumo")
    end
  end

  def copy_sources(dir)
    root = File.expand_path("..", __dir__)
    files, = Open3.capture2("git", "ls-files", "-z", "ext", "lib", "3rd_party", chdir: root)
    files.split("\0").each do |file|
      FileUtils.mkdir_p(File.dirname("#{dir}/#{file}"))
      FileUtils.cp("#{root}/#{file}", "#{dir}/#{file}")
    end
  end

  def parallel_nmake(targets)
    omit("The nmake of this test is a shell script.") if Gem.win_platform?
    Dir.mktmpdir do |dir|
      FileUtils.touch("#{dir}/made")
      File.write("#{dir}/Makefile", "SRCS = a.c\nOBJS = #{targets.join(' ')}\n")
      File.write("#{dir}/nmake", <<~SH, perm: 0o755)
        #!/bin/sh
        test "$2" != bad && echo "$2" >> made
      SH
      script = File.expand_path("../ext/cumo/parallel_nmake.rb", __dir__)
      system({ "PATH" => "#{dir}:#{ENV.fetch('PATH')}" }, RbConfig.ruby, script, "OBJS", chdir: dir)
      [Process.last_status, File.readlines("#{dir}/made", chomp: true)]
    end
  end

  def with_generate_code(codes)
    saved = ENV.fetch("CUMO_NVCC_GENERATE_CODE", nil)
    ENV["CUMO_NVCC_GENERATE_CODE"] = codes
    yield
  ensure
    ENV["CUMO_NVCC_GENERATE_CODE"] = saved
  end

  def with_compiler(name)
    saved = RbConfig::CONFIG.slice("CC", "CXX")
    saved.each_key { |key| RbConfig::CONFIG[key] = name }
    yield
  ensure
    RbConfig::CONFIG.update(saved)
  end
end
