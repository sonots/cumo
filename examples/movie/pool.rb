# frozen_string_literal: true

# A pool in the sun, seen by a camera that moves around it. The waves are
# NArray expressions, and a kernel follows the light from each pixel.
require 'cumo/narray'
require_relative 'ffmpeg'

WIDTH = 1280
HEIGHT = 720
FPS = 60
SECONDS = 10
CELLS = 384
Drop = Struct.new(:time, :x, :z, :depth)

DRAW_POOL = Cumo::CUDA::ElementwiseKernel.new(
  'raw float32 water, int32 cells, float32 time, int32 width, int32 height', 'raw uint8 rgb',
  <<~OPERATION, 'draw_pool', preamble: <<~PREAMBLE)
    vec color = {0, 0, 0};
    for (int s = 0; s < 4; s++) {
      float x = (2 * (i % width + 0.25f + 0.5f * (s & 1)) - width) / height;
      float y = (height - 2 * (i / width + 0.25f + 0.5f * (s >> 1))) / height;
      color = color + trace(water, cells, time, x, y) * 0.25f;
    }
    rgb[3 * i] = to_byte(color.x);
    rgb[3 * i + 1] = to_byte(color.y);
    rgb[3 * i + 2] = to_byte(color.z);
  OPERATION
    struct vec { float x, y, z; };
    __device__ inline vec V(float x, float y, float z) { vec v = {x, y, z}; return v; }
    __device__ inline vec operator+(vec a, vec b) { return V(a.x + b.x, a.y + b.y, a.z + b.z); }
    __device__ inline vec operator*(vec a, float s) { return V(a.x * s, a.y * s, a.z * s); }
    __device__ inline float dot(vec a, vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    __device__ inline vec unit(vec a) { return a * (1 / sqrtf(dot(a, a))); }
    __device__ inline vec mix(vec a, vec b, float s) { return a * (1 - s) + b * s; }

    // The pool is 2 wide, and its center is at 0. The water moves around y = 0.
    __device__ inline bool outside(vec p) { return fabsf(p.x) > 1 || fabsf(p.z) > 1; }

    __device__ inline float level(const float* water, int cells, float x, float z) {
      float u = fminf(fmaxf((x + 1) / 2 * (cells - 1), 0), cells - 1.001f);
      float v = fminf(fmaxf((z + 1) / 2 * (cells - 1), 0), cells - 1.001f);
      const float* p = water + (int)v * cells + (int)u;
      u -= (int)u;
      v -= (int)v;
      return (p[0] * (1 - u) + p[1] * u) * (1 - v) + (p[cells] * (1 - u) + p[cells + 1] * u) * v;
    }

    __device__ inline float tile(float a, float b, float size) {
      float u = a / size - floorf(a / size);
      float v = b / size - floorf(b / size);
      return fminf(fminf(u, 1 - u), fminf(v, 1 - v)) < 0.05f ? 0.45f : 1.0f;
    }

    __device__ inline vec sky(vec dir) {
      float sun = fmaxf(dot(dir, unit(V(-0.45f, 0.42f, -0.8f))), 0);
      vec blue = mix(V(0.75f, 0.85f, 0.95f), V(0.12f, 0.3f, 0.7f), sqrtf(fmaxf(dir.y, 0)));
      return blue + V(1, 0.85f, 0.6f) * (powf(sun, 900) * 30 + powf(sun, 24) * 0.35f);
    }

    __device__ inline vec deck(vec p, vec dir, float distance) {
      float edge = fmaxf(fabsf(p.x), fabsf(p.z));
      vec stone = V(0.62f, 0.55f, 0.47f) * (edge < 1.06f ? 1.35f : 0.9f * tile(p.x, p.z, 0.33f));
      return mix(stone, sky(V(dir.x, 0.02f, dir.z)), 1 - expf(-0.02f * distance * distance));
    }

    __device__ inline vec wall(float light, float a, float b) {
      return V(0.25f, 0.65f, 0.75f) * (light * tile(a, b, 0.125f));
    }

    __device__ inline vec under_water(const float* water, int cells, vec from, vec dir) {
      float to_floor = (-0.75f - from.y) / dir.y;
      float to_x = (copysignf(1, dir.x) - from.x) / dir.x;
      float to_z = (copysignf(1, dir.z) - from.z) / dir.z;
      float distance = fminf(to_floor, fminf(to_x, to_z));
      vec p = from + dir * distance;
      float fade = expf(-0.35f * distance);
      if (distance == to_x) return wall(0.55f * fade, p.y, p.z);
      if (distance == to_z) return wall(0.55f * fade, p.y, p.x);

      // The curve of the water above gathers the light of the sun on the floor.
      float e = 0.02f, x = p.x + 0.25f, z = p.z + 0.15f;
      float curve = level(water, cells, x + e, z) + level(water, cells, x - e, z) + level(water, cells, x, z + e) +
                    level(water, cells, x, z - e) - 4 * level(water, cells, x, z);
      return wall(fminf(fmaxf(0.85f - curve * 45, 0.3f), 3.5f) * fade, p.x, p.z);
    }

    __device__ inline vec trace(const float* water, int cells, float time, float x, float y) {
      float angle = 0.55f + 0.09f * time, radius = fmaxf(2.5f - 0.05f * time, 1.5f);
      vec eye = V(radius * sinf(angle), 1.35f, radius * cosf(angle));
      vec front = unit(V(0, -0.25f, 0) + eye * -1);
      vec right = unit(V(-front.z, 0, front.x));
      vec up = V(-right.z * front.y, right.z * front.x - right.x * front.z, right.x * front.y);
      vec dir = unit(right * x + up * y + front * 1.7f);
      if (dir.y > -1e-3f) return sky(dir);

      const float brim = 0.07f;
      float distance = (brim - eye.y) / dir.y;
      vec p = eye + dir * distance;
      if (outside(p)) return deck(p, dir, distance);

      float step = 2 * brim / -dir.y / 64;
      for (int k = 0; k < 64 && p.y > level(water, cells, p.x, p.z); k++) p = p + dir * step;
      if (outside(p)) return wall(0.6f, p.y, fabsf(p.x) > 1 ? p.z : p.x);
      for (int k = 0; k < 6; k++) {
        step /= 2;
        p = p + dir * (p.y > level(water, cells, p.x, p.z) ? step : -step);
      }

      float e = 2.0f / cells;
      vec normal = unit(V(level(water, cells, p.x - e, p.z) - level(water, cells, p.x + e, p.z), 2 * e,
                          level(water, cells, p.x, p.z - e) - level(water, cells, p.x, p.z + e)));
      float facing = -dot(normal, dir), eta = 1 / 1.33f;
      vec mirrored = dir + normal * (2 * facing);
      mirrored.y = fabsf(mirrored.y);
      vec bent = dir * eta + normal * (eta * facing - sqrtf(1 - eta * eta * (1 - facing * facing)));
      float fresnel = 0.02f + 0.98f * powf(1 - fmaxf(facing, 0), 5);
      return mix(under_water(water, cells, p, bent), sky(mirrored), fresnel);
    }

    __device__ inline unsigned char to_byte(float x) {
      x = x * (2.51f * x + 0.03f) / (x * (2.43f * x + 0.59f) + 0.14f);
      return (unsigned char)(255 * powf(fminf(fmaxf(x, 0), 1), 1 / 2.2f) + 0.5f);
    }
  PREAMBLE

path = ARGV.fetch(0, 'pool.mp4')
drops = Array.new(14) do |k|
  Drop.new(k * 0.55, Math.sin(k * 2.4) * 0.72, Math.cos(k * 1.7) * 0.72, k.even? ? 0.09 : -0.08)
end
drops_at = drops.group_by { |drop| (drop.time * FPS).round }
axis = Cumo::SFloat.linspace(-1, 1, CELLS)
x = axis.reshape(1, CELLS)
z = axis.reshape(CELLS, 1)
water = Cumo::SFloat.zeros(CELLS, CELLS)
speed = Cumo::SFloat.zeros(CELLS, CELLS)
rgb = Cumo::UInt8.new(HEIGHT, WIDTH, 3)
here = 1..-2
before = 0..-3
after = 2..-1

start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
encode_movie(path, width: WIDTH, height: HEIGHT, fps: FPS) do |movie|
  (FPS * SECONDS).times do |frame|
    drops_at.fetch(frame, []).each do |drop|
      water -= Cumo::NMath.exp(((x - drop.x)**2 + (z - drop.z)**2) * -900) * drop.depth
    end

    4.times do
      curve = water[here, before] + water[here, after] + water[before, here] + water[after, here] - water[here, here] * 4
      speed[here, here] = (speed[here, here] + curve * 0.2) * 0.998
      water += speed
    end

    DRAW_POOL.call(water, CELLS, frame.fdiv(FPS), WIDTH, HEIGHT, rgb, size: WIDTH * HEIGHT)
    movie.write(rgb.to_binary)
  end
end
puts format('%s: %.1f sec', path, Process.clock_gettime(Process::CLOCK_MONOTONIC) - start)
