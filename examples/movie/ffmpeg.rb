# frozen_string_literal: true

# Yields a pipe that takes each frame as the R, G and B bytes of its pixels.
def encode_movie(path, width:, height:, fps:, &block)
  input = %W[-f rawvideo -pix_fmt rgb24 -s #{width}x#{height} -r #{fps} -i -]
  output = %W[-vf scale=out_color_matrix=bt709 -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart #{path}]
  IO.popen(['ffmpeg', '-y', '-loglevel', 'error', *input, *output], 'wb', &block)
  raise 'ffmpeg failed' unless Process.last_status.success?
end
