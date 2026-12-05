// Private companion to the pinned Emdawn port. All handles originate in one native plan.
addToLibrary({
  $LcbQwen4T1Bulk__deps: ['$WebGPU'],
  $LcbQwen4T1Bulk: {
    plans: new Map(),
    next: 1,

    inHeap: (address, bytes) => Number.isSafeInteger(address) && address > 0 &&
      address % 8 === 0 && address <= HEAPU8.length - bytes,

    intern: (indices, objects, address) => {
      const known = indices.get(address);
      if (known !== undefined) {
        return known;
      }
      if (!LcbQwen4T1Bulk.inHeap(address, 8)) {
        return -1;
      }
      const object = WebGPU.getJsObject(address);
      if (!object) {
        return -1;
      }
      const index = objects.length;
      objects.push(object);
      indices.set(address, index);
      return index;
    },
  },

  lcb_qwen4_t1_bulk_register__deps: ['$LcbQwen4T1Bulk'],
  lcb_qwen4_t1_bulk_register__sig: 'ippi',
  lcb_qwen4_t1_bulk_register: (deviceHandle, commands, count) => {
    const state = LcbQwen4T1Bulk;
    const address = Number(commands);
    if (count <= 0 || count > 4096 || state.next > 0xffffffff || !state.inHeap(address, count * 24)) {
      return 0;
    }
    try {
      const device = WebGPU.getJsObject(deviceHandle);
      const limit = device?.limits.maxComputeWorkgroupsPerDimension;
      if (!Number.isSafeInteger(limit) || limit <= 0) {
        return 0;
      }
      const records = new Uint32Array(count * 4);
      const pipelines = [], groups = [];
      const pipelineIndices = new Map(), groupIndices = new Map();
      const wide = HEAPU64, words = HEAPU32;
      for (let i = 0; i < count; ++i) {
        const handleOffset = address / 8 + i * 3;
        const gridOffset = address / 4 + i * 6 + 4;
        const pipeline = state.intern(pipelineIndices, pipelines, Number(wide[handleOffset]));
        const group = state.intern(groupIndices, groups, Number(wide[handleOffset + 1]));
        const x = words[gridOffset], y = words[gridOffset + 1];
        if (pipeline < 0 || group < 0 || x === 0 || y === 0 || x > limit || y > limit) {
          return 0;
        }
        const offset = i * 4;
        records[offset] = pipeline;
        records[offset + 1] = group;
        records[offset + 2] = x;
        records[offset + 3] = y;
      }
      const id = state.next;
      state.plans.set(id, { records, pipelines, groups });
      ++state.next;
      return id;
    } catch {
      // The native plan retains its original dispatches and can still replay them.
      return 0;
    }
  },

  lcb_qwen4_t1_bulk_encode__deps: ['$LcbQwen4T1Bulk'],
  lcb_qwen4_t1_bulk_encode__sig: 'iipii',
  lcb_qwen4_t1_bulk_encode: (id, passHandle, first, count) => {
    const plan = LcbQwen4T1Bulk.plans.get(id >>> 0);
    if (!plan || first < 0 || count <= 0 || first > plan.records.length / 4 - count) {
      return 0;
    }
    try {
      const pass = WebGPU.getJsObject(passHandle);
      if (!pass) {
        return 0;
      }
      const { records, pipelines, groups } = plan;
      const end = (first + count) * 4;
      for (let offset = first * 4; offset < end; offset += 4) {
        pass.setPipeline(pipelines[records[offset]]);
        pass.setBindGroup(0, groups[records[offset + 1]]);
        pass.dispatchWorkgroups(records[offset + 2], records[offset + 3], 1);
      }
      return 1;
    } catch {
      // The caller abandons the encoder and must never replay this graph.
      return 0;
    }
  },

  lcb_qwen4_t1_bulk_release__deps: ['$LcbQwen4T1Bulk'],
  lcb_qwen4_t1_bulk_release__sig: 'vi',
  lcb_qwen4_t1_bulk_release: id => {
    LcbQwen4T1Bulk.plans.delete(id >>> 0);
  },
});
