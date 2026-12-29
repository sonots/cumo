# frozen_string_literal: true

# Rings that spread over a tiled pool, seen from above.
require_relative '../backend'
require_relative 'ffmpeg'

SFloat = XM::SFloat
WIDTH = 1280
HEIGHT = 720
FPS = 60
SECONDS = 10
WATER = SFloat[0.25, 0.65, 0.75]
SUN = SFloat[1.0, 0.95, 0.8]

def floor_at(x, y)
  tiles = [x, y].map do |position|
    cell = position * 5
    (cell - cell.floor - 0.5).abs < 0.47
  end
  SFloat.cast(tiles.reduce(:&)) * 0.5 + 0.4
end

path = ARGV.fetch(0, 'ripples.mp4')

# The water has one more cell on each side than the picture, and it stays still.
x = SFloat.linspace(-WIDTH.fdiv(HEIGHT), WIDTH.fdiv(HEIGHT), WIDTH + 2).reshape(1, WIDTH + 2)
y = SFloat.linspace(-1, 1, HEIGHT + 2).reshape(HEIGHT + 2, 1)
water = SFloat.zeros(HEIGHT + 2, WIDTH + 2)
speed = SFloat.zeros(HEIGHT + 2, WIDTH + 2)
here = 1..-2
before = 0..-3
after = 2..-1

start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
encode_movie(path, width: WIDTH, height: HEIGHT, fps: FPS) do |movie|
  (FPS * SECONDS).times do |frame|
    if (frame % 25).zero?
      drop_x = Math.sin(frame * 0.11) * 1.3
      drop_y = Math.cos(frame * 0.17) * 0.7
      water -= XM::NMath.exp(((x - drop_x)**2 + (y - drop_y)**2) * -300) * 2
    end

    curve = nil
    5.times do
      curve = water[here, before] + water[here, after] + water[before, here] + water[after, here] - water[here, here] * 4
      speed[here, here] = (speed[here, here] + curve * 0.4) * 0.998
      water += speed
    end

    # The slope of the water bends the view of the floor, and its curve gathers the light.
    slope_x = water[here, after] - water[here, before]
    slope_y = water[after, here] - water[before, here]
    floor = floor_at(x[true, here] + slope_x * 2, y[here, true] + slope_y * 2)
    light = (1 + (slope_x + slope_y) * 5 - curve * 60).clip(0.3, 3)
    glint = ((slope_x + slope_y) * 14).clip(0, 1)**4

    rgb = (floor * light)[true, true, :new] * WATER + glint[true, true, :new] * SUN
    movie.write(XM::UInt8.cast(rgb.clip(0, 1)**(1 / 2.2) * 255).to_binary)
  end
end
puts format('%s: %.1f sec on %s', path, Process.clock_gettime(Process::CLOCK_MONOTONIC) - start, XM)
