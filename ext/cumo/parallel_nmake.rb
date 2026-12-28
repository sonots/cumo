# frozen_string_literal: true

# nmake makes one target at a time. This runs an nmake for each target, as many
# at once as there are processors.
#
#   ruby parallel_nmake.rb TARGET...

require "etc"

queue = Queue.new
ARGV.each { |target| queue << target }
queue.close

threads = Array.new(Etc.nprocessors) do
  Thread.new do
    made = true
    while made && (target = queue.pop)
      made = system("nmake", "-nologo", target)
    end
    queue.clear unless made
    made
  end
end

exit(threads.map(&:value).all?)
