// Shared by the real-Wasm Worker and Node. The test variant additionally reads
// the same mounted files through the native model and DGL tensor readers.
import { makeFixture } from './gguf-fixture.mjs';
import { makeModelIoFixtures } from './model-io-fixtures.mjs';

function withNativeString({ core, text, read }) {
  const pointer = core.utf8(text);
  try {
    return read(core.pointerBytes === 8 ? pointer : Number(pointer));
  } finally {
    core.free(pointer);
  }
}

function countTensors({ core, path }) {
  return withNativeString({ core, text: path, read: pointer => core.module._sdc_test_model_tensor_count(pointer) });
}

function checkMalformedSafetensors({ core, mountReadOnlyFile }) {
  // A zero header length must fail from the prefix alone. Looking for a ZIP
  // trailer or trying the legacy Torch reader would touch the file's tail.
  let readEnd = 0;
  const source = {
    size: 8 * 1024 * 1024,
    read(destination, offset) {
      readEnd = Math.max(readEnd, offset + destination.length);
      destination.fill(0);
      return destination.length;
    },
  };
  const mounted = mountReadOnlyFile(core, '/models/corrupt.safetensors', source, { maxChunkBytes: 65536 });
  try {
    const count = countTensors({ core, path: mounted.path });
    if (count !== 0 || !readEnd || readEnd > 65536) {
      throw Error(`Malformed safetensors returned ${count} tensors and read through byte ${readEnd}`);
    }
  } finally {
    mounted.remove();
  }
}

function checkGguf({ core, mountReadOnlyFile, native, gib }) {
  const { module } = core;
  const fixture = makeFixture(gib, gib === 2 ? 2 : 3);
  const mounted = mountReadOnlyFile(core, '/models/probe.gguf', fixture.source, { maxChunkBytes: fixture.maxChunkBytes });
  try {
    const file = module.FS.open(mounted.path, 'r');
    try {
      module.FS.llseek(file, fixture.offset, 0);
      const value = new Uint8Array(4);
      if (module.FS.read(file, value, 0, 4) !== 4 || value.join(',') !== '0,0,128,63') {
        throw Error('FS large-offset read failed');
      }
    } finally {
      module.FS.close(file);
    }
    if (native) {
      withNativeString({
        core,
        text: mounted.path,
        read(pointer) {
          fixture.setPhase('native-offset');
          if (module._sdc_test_gguf_offset(pointer) !== BigInt(fixture.offset)) {
            throw Error('Native GGUF offset was truncated');
          }
          fixture.setPhase('native-value');
          if (module._sdc_test_gguf_value(pointer) !== 0x3f800000) {
            throw Error('Native C++ large-offset read failed');
          }
        },
      });
    }
    return fixture.summary();
  } catch (error) {
    throw Error(`${String(error)}. GGUF read trace ${JSON.stringify(fixture.summary())}`, { cause: error });
  } finally {
    mounted.remove();
  }
}

function checkOriginalShape({ core, mountReadOnlyFile, file, name }) {
  const { module } = core;
  const mounted = mountReadOnlyFile(core, file.path, file.source, { maxChunkBytes: 65536 });
  try {
    withNativeString({
      core,
      text: file.path,
      read(path) {
        for (let dimension = 0; dimension < 4; dimension++) {
          const expected = file.expected ? BigInt(file.expected[dimension]) : (1n << 64n) - 1n;
          if (BigInt.asUintN(64, module._sdc_test_gguf_shape(path, name, dimension)) !== expected) {
            throw Error(`Native GGUF original shape mismatch for ${file.path} dimension ${dimension}`);
          }
        }
        if (file.numeric && module._sdc_test_gguf_original_shape_values(path) !== 1) {
          throw Error(`Native GGUF original shape CPU arithmetic mismatch for ${file.path}`);
        }
      },
    });
  } finally {
    mounted.remove();
  }
}

function checkModelFiles({ core, mountReadOnlyFile, native, gib }) {
  const { module } = core;
  const { safetensors, shards, originalShapes } = makeModelIoFixtures(gib);
  const mounted = [];
  try {
    for (const file of [safetensors, ...shards]) {
      mounted.push(mountReadOnlyFile(core, file.path, file.source, { maxChunkBytes: 65536 }));
    }
    if (native) {
      if (countTensors({ core, path: safetensors.path }) !== 1) {
        throw Error(`Native safetensors model detection failed at ${gib} GiB`);
      }
      if (gib === 0) {
        const unnamed = mountReadOnlyFile(core, '/models/weights', safetensors.source, { maxChunkBytes: 65536 });
        try {
          if (countTensors({ core, path: unnamed.path }) !== 1) {
            throw Error('Safetensors content detection failed without a file extension');
          }
        } finally {
          unnamed.remove();
        }
      }
      withNativeString({
        core,
        text: safetensors.path,
        read(pointer) {
          if (module._sdc_test_safetensors_offset(pointer) !== BigInt(safetensors.offset)) {
            throw Error(`Native safetensors offset mismatch at ${gib} GiB`);
          }
          if (module._sdc_test_safetensors_value(pointer) !== 0x3f800000) {
            throw Error(`Native safetensors payload mismatch at ${gib} GiB`);
          }
        },
      });
      for (const shard of shards) {
        if (countTensors({ core, path: shard.path }) !== 2) {
          throw Error(`Native GGUF shard assembly failed from ${shard.path}`);
        }
      }
      mounted.pop().remove();
      if (countTensors({ core, path: shards[0].path }) !== 0) {
        throw Error('Incomplete GGUF group was accepted');
      }
      withNativeString({
        core,
        text: 'weight',
        read(name) {
          for (const file of originalShapes) {
            checkOriginalShape({ core, mountReadOnlyFile, file, name });
          }
        },
      });
    }
    return safetensors.summary();
  } finally {
    for (const file of mounted.reverse()) {
      file.remove();
    }
  }
}

export function runModelIoProbes({ core, mountReadOnlyFile, native }) {
  core.module.FS.mkdir('/models');
  const reads = [0, 2, 4, 8].map(gib => checkGguf({ core, mountReadOnlyFile, native, gib }));
  const modelIoReads = [0, 4, 20].map(gib => checkModelFiles({ core, mountReadOnlyFile, native, gib }));
  if (native) {
    checkMalformedSafetensors({ core, mountReadOnlyFile });
  }
  return { reads, modelIoReads };
}
