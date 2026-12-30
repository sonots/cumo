# frozen_string_literal: true

module Cumo::CUDA
  # The object that owns each handle of the driver, held weakly. The keys of an
  # ObjectSpace::WeakMap are compared by identity, and on Windows an address is
  # another Integer object each time, so the first one is kept as the key.
  # @private
  class LiveHandles
    # Made here, since a proc made in a method would hold the owner it was given.
    NOTHING = proc {}
    private_constant :NOTHING

    def initialize
      @entries = {}
      @owners = ObjectSpace::WeakMap.new
      @swept_at = 0
    end

    # The owner of the handle, or nil once it has been collected.
    def [](handle)
      key, = @entries[handle]
      @owners[key] if key
    end

    def []=(handle, owner)
      key, = (@entries[handle] ||= [handle, NOTHING])
      @owners[key] = owner
    end

    # Calls destroyer, which must not hold the owner, in the main Ractor after
    # the owner has been collected. One that returns false could not destroy the
    # handle yet, and is called again at a later sweep.
    def own(handle, owner, destroyer)
      entry = [handle, destroyer]
      @owners[handle] = owner
      @entries[handle] = entry
      ObjectSpace.define_finalizer(owner, finalizer(entry))
    end

    # Goes before the driver makes another handle, which can need what the
    # collected ones still hold.
    def sweep
      count = GC.count
      return if count == @swept_at
      @swept_at = count
      entries = @entries.values
      entries.each { |entry| release(entry) }
    end

    def delete(handle)
      @entries.delete(handle)
    end

    private

    # Up to Ruby 4.0 a finalizer runs in the Ractor whose GC found the object.
    # This table belongs to the main one, which alone can tell the streams that
    # its threads have current, so any other leaves the handle to a sweep.
    def finalizer(entry)
      proc { release(entry) if Ractor.current == Ractor.main }
    end

    # A finalizer can come after a sweep has destroyed the handle, and the
    # driver may have given it out again by then. So the entry has to be the one
    # in the table, and what takes the destroyer out of it is what calls it.
    def release(entry)
      handle, = entry
      return if @owners[handle] || !@entries[handle].equal?(entry)
      destroyer = entry.delete_at(1)
      return if destroyer.nil?
      begin
        refused = destroyer.call == false
      ensure
        # Not after an Interrupt, which can come once the handle is destroyed.
        if refused
          entry << destroyer
        elsif @entries[handle].equal?(entry)
          @entries.delete(handle)
        end
      end
    end
  end
  private_constant :LiveHandles
end
