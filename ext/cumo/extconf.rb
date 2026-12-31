# frozen_string_literal: true

require 'rbconfig.rb'
require 'fileutils'
require "erb"
require 'etc'
require_relative '../../3rd_party/mkmf-cu/lib/mkmf-cu'
require_relative '../../3rd_party/mkmf-cu/lib/mkmf-cu/cli'
require_relative '../../lib/cumo/version'
require_relative 'narray/gen/kernel_parts'

def d(file)
  File.join(__dir__, file)
end

def create_depend
  message "creating depend\n"
  File.open(d("depend"), "w") do |depend|
    depend_erb_path = d("depend.erb")
    File.open(depend_erb_path, "r") do |depend_erb|
      erb = ERB.new(depend_erb.read)
      erb.filename = depend_erb_path
      depend.print(erb.result)
    end
  end
end

# RubyGems chooses a gem by the version of Ruby only, so an old CUDA stops here.
def check_cuda_version
  return unless find_executable('nvcc')
  version = MakeMakefileCuda::CLI.new([]).cuda_version
  return if version.nil? || version >= Gem::Version.new(Cumo::CUDA_MIN_VERSION)
  abort <<~MESSAGE
    CUDA #{version} is too old. Cumo needs CUDA #{Cumo::CUDA_MIN_VERSION} or later.
    The last version of Cumo for CUDA 11 is 0.20.0:
      gem install cumo -v 0.20.0
  MESSAGE
end

check_cuda_version

rm_f d('include/cumo/extconf.h')

MakeMakefileCuda.install!(cxx: true)

if $mswin
  # -Z7 leaves the debug information in each object. With -Zi, compilers
  # running at once would write it to the same file.
  [$CFLAGS, $CXXFLAGS].each { |flags| flags.gsub!(/(?<!\S)-Zi(?!\S)/, "-Z7") }
  $CXXFLAGS << " -EHsc -Zc:preprocessor -DNOMINMAX"
  # mkmf drops the directories from the names of the objects, so make has to be
  # told where the sources are.
  $VPATH.push("$(srcdir)/narray", "$(srcdir)/cuda", "narray/types")
elsif ENV['DEBUG']
  $CFLAGS << " -g -O0 -Wall"
  $CXXFLAGS << " -g -O0 -Wall"
else
  $CXXFLAGS << " #{RbConfig::CONFIG['optflags']}"
end
$CXXFLAGS << ($mswin ? " -std:c++17" : " -std=c++17")
#$CFLAGS=" $(cflags) -O3 -m64 -msse2 -funroll-loops"
#$CFLAGS=" $(cflags) -O3"
$INCFLAGS = "-I$(srcdir)/include -I$(srcdir)/narray -I$(srcdir)/cuda #{$INCFLAGS}"

$INSTALLFILES = Dir.glob(%w[include/cumo/*.h include/cumo/types/*.h include/cumo/cuda/*.h]).map { |x| [x, '$(archdir)'] }
$INSTALLFILES << ['include/cumo/extconf.h', '$(archdir)']
if /cygwin|mingw/ =~ RUBY_PLATFORM
  $INSTALLFILES << ['libcumo.a', '$(archdir)']
end

srcs = %w(
cumo
narray/narray
narray/array
narray/step
narray/index
narray/index_kernel
narray/ndloop
narray/ndloop_kernel
narray/data
narray/data_kernel
narray/math
narray/SFMT
narray/struct
narray/rand
cuda/cublas
cuda/driver
cuda/memory_pool
cuda/memory_pool_impl
cuda/runtime
cuda/nvrtc
cuda/cudnn
cuda/cudnn_impl
cuda/cusolver
cuda/cusolver_kernel
cuda/cufft
cuda/cub
)
generated = []
%w[bit int8 int16 int32 int64 uint8 uint16 uint32 uint64 hfloat bfloat sfloat dfloat scomplex dcomplex robject].each do |type_name|
  kernels = kernel_parts_of(type_name).map { |part| "narray/types/" + kernel_part_basename(type_name, part) }
  srcs << "narray/types/#{type_name}"
  srcs.concat(kernels)
  generated << "narray/types/#{type_name}.c"
  generated.concat(kernels.map { |kernel| "#{kernel}.cu" })
end

$objs = srcs.map { |src| "#{src}.o" }

dir_config("narray")

if have_header("dlfcn.h")
  exit(1) unless have_library("dl")
  exit(1) unless have_func("dlopen")
elsif have_header("windows.h")
  exit(1) unless have_func("LoadLibrary")
end

if have_header("stdbool.h")
  stdbool = "stdbool.h"
else
  stdbool = nil
end

if have_header("stdint.h")
  stdint = "stdint.h"
elsif have_header("sys/types.h")
  stdint = "sys/types.h"
else
  stdint = nil
end

have_type("bool", stdbool)
unless have_type("u_int8_t", stdint)
  have_type("uint8_t", stdint)
end
unless have_type("u_int16_t", stdint)
  have_type("uint16_t", stdint)
end
have_type("int32_t", stdint)
unless have_type("u_int32_t", stdint)
  have_type("uint32_t", stdint)
end
have_type("int64_t", stdint)
unless have_type("u_int64_t", stdint)
  have_type("uint64_t", stdint)
end
have_func("exp10")
have_func("RTYPEDDATA_GET_DATA")

create_header d('include/cumo/extconf.h')
$extconf_h = nil # nvcc does not support #include RUBY_EXTCONF_H

# Create *.o directories
FileUtils.mkdir_p('narray')
FileUtils.mkdir_p('narray/types')
FileUtils.mkdir_p('cuda')

create_depend

HEADER_DIRS = (ENV['CPATH'] || '').split(File::PATH_SEPARATOR)
LIB_DIRS = (ENV['LIBRARY_PATH'] || '').split(File::PATH_SEPARATOR)
# The installer of CUDA for Windows puts nvcc in PATH and sets neither of those.
if $mswin
  nvcc = find_executable('nvcc') or abort 'nvcc is not in PATH. Install the CUDA Toolkit first.'
  cuda = File.expand_path('../..', nvcc)
  HEADER_DIRS << "#{cuda}/include"
  LIB_DIRS << "#{cuda}/lib/x64"
end
dir_config('cumo', HEADER_DIRS, LIB_DIRS)

have_library('cuda')
have_library('cudart')
have_header('nvrtc.h')
have_library('cublas')
# have_library('curand')

# cuDNN 8.8 is the first release that supports CUDA 12, which cumo requires.
CUDNN_MIN_MAJOR = 8
CUDNN_MIN_MINOR = 8

def have_cudnn?
  unless have_header('cudnn.h')
    message("cuDNN header not found; building without cuDNN features\n")
    return false
  end
  ok = checking_for("cuDNN #{CUDNN_MIN_MAJOR}.#{CUDNN_MIN_MINOR} or later") do
    try_compile(<<-SRC)
#include <cudnn.h>
#if CUDNN_MAJOR < #{CUDNN_MIN_MAJOR} || (CUDNN_MAJOR == #{CUDNN_MIN_MAJOR} && CUDNN_MINOR < #{CUDNN_MIN_MINOR})
#error "cuDNN is too old"
#endif
int main(void) { return 0; }
    SRC
  end
  unless ok
    message("cuDNN is older than #{CUDNN_MIN_MAJOR}.#{CUDNN_MIN_MINOR}; building without cuDNN features\n")
    return false
  end
  unless have_library('cudnn')
    message("cuDNN library not found; building without cuDNN features\n")
    return false
  end
  true
end

if have_cudnn?
  $CFLAGS << " -DCUDNN_FOUND"
  $CXXFLAGS << " -DCUDNN_FOUND"
end

def have_cusolver?
  unless have_header('cusolverDn.h')
    message("cuSOLVER header not found; building without Cumo::Linalg\n")
    return false
  end
  unless have_library('cusolver')
    message("cuSOLVER library not found; building without Cumo::Linalg\n")
    return false
  end
  true
end

if have_cusolver?
  $CFLAGS << " -DCUSOLVER_FOUND"
  $CXXFLAGS << " -DCUSOLVER_FOUND"
  have_func('cusolverDnXgeev', 'cusolverDn.h')
  have_func('cusolverDnXsytrf', 'cusolverDn.h')
  have_func('cusolverDnXhetrf', 'cusolverDn.h')
end

if have_header('cufft.h')
  $CFLAGS << " -DCUFFT_FOUND"
  $CXXFLAGS << " -DCUFFT_FOUND"
else
  message("cuFFT header not found; building without Cumo::FFT\n")
end

have_library('stdc++')

$cleanfiles.push('narray/types/*.c', 'narray/types/*_kernel*.cu') if $nmake

create_makefile('cumo') do |conf|
  next conf unless $nmake

  # nmake makes the first target it reads, and one at a time. Its commands have
  # a limit of 2048 characters, so the script reads the targets from here.
  conf << <<~MAKEFILE
    GENERATED = #{generated.join(' ')}
    parallel:
    \t$(RUBY) "#{d('parallel_nmake.rb')}" GENERATED
    \t$(RUBY) "#{d('parallel_nmake.rb')}" OBJS
    \tnmake -nologo all

  MAKEFILE
  conf.concat(generated.map { |source| "#{File.basename(source, '.*')}.#{$OBJEXT}: #{source}\n" })
end

begin
  require 'extconf_compile_commands_json'
  ExtconfCompileCommandsJson.generate!
rescue LoadError
end
