import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { basename, join } from 'node:path';
import test from 'node:test';
import type { PreparationOptions } from '#dto/llama-cpp';
import { collectSourceFacts, type PreparedSources } from '#runtimes/llama-cpp/tools/prepare';
import { temporaryDirectory } from '#tests/tools/shared/fixtures.test-support';

const cpu = { webgpu: false, memory64: false, jspi: false, asyncify: false, pthreads: false, maximumMemory: 4294967296 };
const gpu = { ...cpu, webgpu: true, jspi: true };
const profiles = {
  cpu,
  gpu,
  wide: { ...gpu, memory64: true },
  asyncify: { ...gpu, jspi: false, asyncify: true },
  diagnostic: { ...gpu, memory64: true, gpuProfile: true },
};

async function emptyTree({ output, options }: { output: string; options: PreparationOptions }): Promise<PreparedSources> {
  await mkdir(output);
  return {
    root: output,
    receipt: { formatVersion: 1, options, upstream: { files: 0, sha256: '0'.repeat(64) }, inputs: {}, runtimeInputs: {}, patches: [], selections: [], shaders: {}, outputs: {} },
  };
}

test('publication prepares two distinct trees at a time and reuses receipts in profile order', async () => {
  await using directory = await temporaryDirectory();
  let active = 0;
  let peak = 0;
  const outputs: string[] = [];
  const receipts = await collectSourceFacts({
    profiles,
    output: directory.root,
    prepare: async ({ output, options }) => {
      outputs.push(basename(output));
      active++;
      peak = Math.max(peak, active);
      const prepared = await emptyTree({ output, options });
      active--;
      return prepared;
    },
  });
  assert.equal(peak, 2);
  assert.deepEqual(outputs, ['cpu', 'gpu', 'wide', 'diagnostic']);
  assert.deepEqual(Object.keys(receipts), Object.keys(profiles));
  assert.equal(receipts.gpu, receipts.asyncify);
  assert.equal(receipts.cpu?.options.webgpu, false);
  assert.equal(receipts.gpu?.options.fileRows, false);
  assert.equal(receipts.wide?.options.fileRows, true);
  assert.equal(receipts.wide?.options.gpuProfile, false);
  assert.equal(receipts.diagnostic?.options.gpuProfile, true);
});

test('failed preparation stops queued work and waits for the other output before rejecting', async () => {
  await using directory = await temporaryDirectory();
  const failure = new Error('preparation failed');
  const started: string[] = [];
  let finished = false;
  await assert.rejects(collectSourceFacts({
    profiles,
    output: directory.root,
    prepare: async ({ output, options }) => {
      started.push(basename(output));
      if (!options.webgpu) {
        throw failure;
      }
      const prepared = await emptyTree({ output, options });
      finished = true;
      return prepared;
    },
  }), error => error === failure);
  assert.equal(finished, true);
  assert.deepEqual(started, ['cpu', 'gpu']);
});

test('a prepared tree must match its receipt before sharing it across profiles', async () => {
  await using directory = await temporaryDirectory();
  await assert.rejects(collectSourceFacts({
    profiles,
    output: directory.root,
    prepare: async ({ output, options }) => {
      const prepared = await emptyTree({ output, options });
      if (basename(output) === 'gpu') {
        await writeFile(join(output, 'extra.cpp'), 'changed');
      }
      return prepared;
    },
  }), /Prepared source bytes changed/u);
});
