# frozen_string_literal: true

# ---------------------------------------------------------------------------
# A benchmark to compare versions of Cumo from 0.14.0 on, or the same version on
# Linux, WSL2 and Windows. It takes about a minute.
#
#   ruby platform_bench.rb                              # print the timings
#   JSON=old.json ruby platform_bench.rb                # and save them
#   BASE=old.json ruby platform_bench.rb                # and compare with saved ones
#   ruby -I/path/to/another/cumo/lib platform_bench.rb  # another build
#
# The first part covers what differs between the platforms: the cost of a kernel
# launch, a wait for the GPU, and a copy each way. The large operations are there
# to show that the GPU itself runs at the same speed. The second part runs the
# other benchmarks of this directory, which are closer to what a program does.
#
# Compare runs of the same version of Ruby, whose garbage collector takes a
# large part of the time where the arrays are small, and leave the machine alone
# meanwhile.
#
# Fix the clocks of the GPU with nvidia-smi -lgc and -lmc. Before trusting a
# small difference, run the two sides in turns a few times: the GPU slows down as
# it gets warm, and cast of an Array and to_a run at one of two speeds, which a
# process keeps to its end.
# ---------------------------------------------------------------------------

require 'json'
require 'open3'
require 'rbconfig'

def now
  Process.clock_gettime(Process::CLOCK_MONOTONIC)
end

def elapsed
  start = now
  yield
  now - start
end

saved = JSON.parse(File.read(ENV['BASE']), symbolize_names: true) if ENV['BASE']

# The version comes from the files that are about to be loaded, before they start
# to use the GPU.
find_lib = -> { $LOAD_PATH.find { |dir| File.exist?(File.join(dir, 'cumo/narray.rb')) } }
lib = find_lib.call || (gem('cumo') && find_lib.call)
version_file = File.expand_path('cumo/version.rb', lib)
abort "This needs Cumo 0.14.0 or later, and #{version_file} does not exist." unless File.exist?(version_file)
require version_file

# WSL2 reaches the GPU through /dev/dxg.
windows = RUBY_PLATFORM.match?(/mswin|mingw/) || File.exist?('/dev/dxg')
if windows && Gem::Version.new(Cumo::VERSION) < Gem::Version.new('0.20.0')
  abort 'Cumo older than 0.20.0 can freeze Windows, so this does not run it there.'
end

require_time = elapsed { require 'cumo/narray' }

SF = Cumo::SFloat

def wait
  Cumo::CUDA::Runtime.cudaDeviceSynchronize
end

first_time = elapsed { (SF.new(8).seq + 1).sum.to_f }

# Layers of small kernels and one large product, which is what a small language
# model runs for a token. The launches take most of the time.
class Model
  WIDTH = 768
  INNER = 2 * WIDTH
  LAYERS = 24

  def initialize
    @input = SF.new(1, WIDTH).rand
    @norm = SF.new(WIDTH).rand
    @expand = SF.new(WIDTH, 2 * INNER).rand * 1e-3
    @shrink = SF.new(INNER, WIDTH).rand * 1e-3
    @conv = SF.new(INNER, 4).rand
    @conv_weight = SF.new(INNER, 4).rand
    @bias = SF.new(INNER).rand
    @state = SF.new(INNER, 16).rand
    @decay = SF.new(INNER, 16).rand
    @mix = SF.new(16).rand
    @table = SF.new(50_000, WIDTH).rand
  end

  def step
    x = @input
    LAYERS.times { x = layer(x) }
    Integer(@table.dot(x.reshape!(WIDTH, 1)).max_index.extract_cpu)
  end

  private

  def layer(x)
    both = x.rms_norm(@norm).dot(@expand)
    value = both[0, 0...INNER]
    gate = both[0, INNER...(2 * INNER)]
    conv = SF.new(INNER, 4).allocate
    conv[true, 0...3] = @conv[true, 1...4]
    conv[true, 3] = value
    value = SF::Math.silu(conv.mulsum(@conv_weight, axis: 1) + @bias)
    rate = SF::Math.exp(value * -1.0).reshape!(INNER, 1)
    state = (@state * SF::Math.exp(rate * @decay)) + (value.reshape!(INNER, 1) * (rate * @mix))
    out = state.mulsum(@mix, axis: 1) * SF::Math.silu(gate)
    out.reshape!(1, INNER).dot(@shrink) + x
  end
end

model = Model.new
small = SF.new(1_000).rand
medium = SF.new(100_000).rand
mask = medium > 0.5
large = SF.new(10_000_000).rand
matrix = SF.new(3_000, 3_000).rand
indices = Array.new(100) { |i| i * 7 }
floats = Array.new(100_000) { |i| i * 0.5 }
bytes = Random.bytes(100_000_000)
loaded = SF.from_binary(bytes)

# Times runs of the block for a second, each of so many calls and a wait for the
# GPU, and answers the microseconds a call takes.
def measure(name, calls = 1, &block)
  yield
  wait
  GC.start
  times = []
  finish = now + 1.0
  until times.size >= 200 || (times.size >= 5 && now > finish)
    seconds = elapsed do
      calls.times(&block)
      wait
    end
    times << (seconds * 1e6 / calls)
  end
  { name: name, best: times.min, median: times.sort[times.size / 2] }
end

def keep_busy(matrix, seconds)
  finish = now + seconds
  matrix.dot(matrix).sum.to_f while now < finish
end

# The clocks of the GPU take a while to go up, and go down again when it rests.
keep_busy(matrix, 2.0)
gpu = Thread.new do
  IO.popen(%w[nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem --format=csv,noheader], &:read).strip
rescue SystemCallError
  'unknown GPU, no nvidia-smi'
end
keep_busy(matrix, 0.5)
gpu = gpu.value

results = [
  { name: 'require', best: require_time * 1e6, median: require_time * 1e6 },
  { name: 'first kernels', best: first_time * 1e6, median: first_time * 1e6 },
  measure('model step') { model.step },
  measure('a + b of 1,000, a wait for 200', 200) { (small + small).free },
  measure('a + b of 1,000, a wait for each', 50) do
    (small + small).free
    wait
  end,
  measure('sum.to_f of 1,000', 50) { small.sum.to_f },
  measure('a[mask] of 100,000', 50) { medium[mask] },
  measure('a[Array of 100 indices]', 50) { medium[indices] },
  measure('a * b of 10,000,000', 20) { (large * large).free },
  measure('sum of 10,000,000', 20) { large.sum.free },
  measure('sort of 10,000,000', 2) { large.sort.free },
  measure('dot of 3,000 x 3,000', 5) { matrix.dot(matrix).free },
  # With a use on the GPU, since some versions move the bytes only then.
  measure('from_binary of 100 MB, then + 1') { (SF.from_binary(bytes) + 1).free },
  measure('+ 1, then to_binary of 100 MB') { (loaded + 1).to_binary },
  measure('cast of an Array of 100,000', 2) { SF.cast(floats).free },
  measure('to_a of 100,000', 2) { medium.to_a }
]

# Names of the rows, settings that take a second or so, and how to read the
# seconds of each row from the output.
SCRIPTS = [
  [['transformer block'], 'transformer_bench.rb', { ITER: 60 }, ->(out) { [Float(out[/^gemm +: ([\d.]+)/, 1]) / Float(out[/^throughput: ([\d.]+)/, 1])] }],
  [['k-means'], 'kmeans_bench.rb', { ITERS: 300 }, ->(out) { [Float(out[/^total +: ([\d.]+) s/, 1]) / 300] }],
  [['Ising model'], 'ising_bench.rb', { SWEEPS: 2000, TEMPS: 2.269, L: 1024 }, ->(out) { [1024 * 1024 / Float(out[/^ +2\.269 .* ([\d.]+)\s*$/, 1]) / 1e9] }],
  [['particles'], 'particle_bench.rb', { STEPS: 1000 }, ->(out) { [Float(out[/time +: ([\d.]+) s/, 1]) / 1000] }],
  [['conjugate gradient'], 'cg_bench.rb', { REPEAT: 10 }, ->(out) { [Float(out[%r{([\d.]+) us/iter}, 1]) / 1e6] }],
  [['conjugate gradient, few waits'], 'cg_bench.rb', { REPEAT: 10, SCALAR: 'device', CHECK: 20 }, ->(out) { [Float(out[%r{([\d.]+) us/iter}, 1]) / 1e6] }],
  [['mandelbrot', 'diffusion', 'n-body', 'Monte Carlo'], 'bench.rb', { ITER: 20, PGM: 0 }, ->(out) { out.scan(/([\d.]+) s total/).map { |(total)| Float(total) / 20 } }]
].freeze

# Runs a script with the settings given, and its defaults for all others.
def run_script(file, settings)
  path = File.join(__dir__, file)
  env = File.read(path).scan(/ENV\['(\w+)'\]/).to_h { |(name)| [name, nil] }
  settings = { GPU: 1, DETAIL: 0, RUBYOPT: nil, RUBYLIB: $LOAD_PATH.join(File::PATH_SEPARATOR), **settings }
  env.merge!(settings.to_h { |name, value| [name.to_s, value.to_s] })
  out, status = Open3.capture2e(env, RbConfig.ruby, path)
  raise "#{file} failed:\n#{out}" unless status.success?

  out
end

SCRIPTS.each do |names, file, settings, seconds|
  rounds = Array.new(3) { seconds.call(run_script(file, settings)) }
  names.zip(rounds.transpose) do |name, times|
    results << { name: name, best: times.min * 1e6, median: times.sort[1] * 1e6 }
  end
rescue RuntimeError => e
  warn e.message
end

puts "Cumo #{Cumo::VERSION}, #{$LOADED_FEATURES.grep(/cumo\.so\z/).join(' ')}", RUBY_DESCRIPTION, gpu, ''

if saved
  base = saved[:results].to_h { |row| [row[:name], row[:best]] }
  puts "base: Cumo #{saved[:cumo]}, #{saved[:ruby]}", ''
end
puts format('%-32s %12s %12s %12s %10s', 'microseconds a call', 'best', 'median', *(base ? ['base best', 'best/base'] : ['', ''])).rstrip
results.each do |row|
  line = format('%-32s %12.1f %12.1f', *row.values_at(:name, :best, :median))
  before = base && base[row[:name]]
  line += format(' %12.1f %10.2f', before, row[:best] / before) if before
  puts line
end

if ENV['JSON']
  File.write(ENV['JSON'], JSON.pretty_generate(cumo: Cumo::VERSION, ruby: RUBY_DESCRIPTION, gpu: gpu, results: results))
end
