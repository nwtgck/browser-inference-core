// The selected GPU-profile Emdawn link alone observes native handle ownership.
// A WGSL binding, JavaScript alias or pending command does not establish
// another Emdawn reference. The host deduplicates distinct native handles
// which are bound to the same GPUBuffer.
addToLibrary({
  $LcbGpuBufferOwners__deps: ['$WebGPU', 'emwgpuDelete'],
  $LcbGpuBufferOwners__postset: 'LcbGpuBufferOwners.install();',
  $LcbGpuBufferOwners: {
    observer: undefined,

    notify: (method, object) => {
      const observer = LcbGpuBufferOwners.observer;
      if (!observer || typeof GPUBuffer !== 'function' || !(object instanceof GPUBuffer)) {
        return;
      }
      try {
        observer[method]({ buffer: object });
      } catch { /* Evidence cannot change reference ownership. */ }
    },

    index: (pointer) => typeof pointer === 'number' ? pointer >>> 0 : pointer,

    install: () => {
      const observer = Module['hostGpuBufferOwnershipObserver'];
      if (!observer || typeof observer['attach'] !== 'function' ||
          typeof observer['retain'] !== 'function' || typeof observer['release'] !== 'function') {
        return;
      }
      const internals = WebGPU.Internals;
      const insert = internals.jsObjectInsert;
      const erase = _emwgpuDelete;
      try {
        observer['attach']();
        LcbGpuBufferOwners.observer = observer;
        internals.jsObjectInsert = (pointer, object) => {
          const index = LcbGpuBufferOwners.index(pointer);
          const previous = internals.jsObjects[index];
          insert(pointer, object);
          if (previous !== object) {
            LcbGpuBufferOwners.notify('release', previous);
            LcbGpuBufferOwners.notify('retain', object);
          }
        };
        // The stock import runs after the final native reference dies. Wrap
        // the import before the Wasm instance captures its function table.
        _emwgpuDelete = (pointer) => {
          const object = internals.jsObjects[LcbGpuBufferOwners.index(pointer)];
          erase(pointer);
          LcbGpuBufferOwners.notify('release', object);
        };
      } catch { /* Old or unavailable hosts keep the original bridge. */ }
    },
  },
});
