import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { test } from 'node:test';
import { buildVariants, buildWorkspace, firstBuildVariant } from '#tools/shared/build-variants';
import { temporaryDirectory } from '#tests/tools/shared/fixtures.test-support';
import { stubEnvironment } from '#tests/tools/shared/node-env.test-support';

test('only fresh Wasm builds can opt into fixed paths in an isolated CI workspace', () => {
  const outputRoot = join('build', 'runtimes', 'llama-cpp');
  const selection = { profile: 'webgpu-wasm64-jspi', variant: 'both', kind: 'wasm', fresh: true } as const;
  const ci = { ...selection, ciWorkspace: true };
  const fixed = buildWorkspace({ outputRoot, selection: ci });
  assert.deepEqual(fixed, {
    buildRoot: join(outputRoot, 'ci-workspace', 'build'),
    snapshotRoot: join(outputRoot, 'ci-workspace', 'source-inputs'),
  });
  assert.deepEqual(buildWorkspace({ outputRoot, selection: { ...ci, profile: 'webgpu-wasm64-jspi-gpu-profile' } }), fixed);
  assert.throws(() => buildWorkspace({ outputRoot, selection: { ...ci, fresh: false } }), /--fresh/);
  assert.throws(() => buildWorkspace({ outputRoot, selection: { ...ci, kind: 'native', variant: 'test' } }), /--kind wasm/);
  for (const local of [selection, { ...selection, ciWorkspace: false, variant: 'browser' }, { ...selection, kind: 'native', fresh: false, variant: 'test' }] as const) {
    assert.deepEqual(buildWorkspace({ outputRoot, selection: local }), {
      buildRoot: join(outputRoot, 'build', local.kind, local.profile, local.variant),
      snapshotRoot: join(outputRoot, 'source-inputs', local.kind, local.profile, local.variant),
    });
  }
});

test('paired builds require a fresh, complete Wasm build before cleaning any output', () => {
  const selection = { variant: 'both', kind: 'wasm', fresh: true } as const;
  assert.equal(firstBuildVariant({ selection }), 'browser');
  assert.throws(() => firstBuildVariant({ selection: { ...selection, fresh: false } }), /fresh/);
  assert.throws(() => firstBuildVariant({ selection: { ...selection, configureOnly: true } }), /complete/);
  assert.throws(() => firstBuildVariant({ selection: { ...selection, kind: 'native' } }), /Wasm/);
  assert.equal(firstBuildVariant({ selection: { variant: 'test', kind: 'native', fresh: false } }), 'test');
});

test('a paired build retains common objects and isolates generated files and Ninja timing', async () => {
  await using temporary = await temporaryDirectory();
  using environment = stubEnvironment({ values: { BIC_METRICS_MODE: 'basic' } });
  const buildRoot = temporary.root;
  const log = join(buildRoot, '.ninja_log');
  const files = ['runtime/core.wasm', 'generated/schema.json', 'target-sources/source.cpp', 'compile_commands.json', 'provenance.json'];
  const common = join(buildRoot, 'common.o');
  const result = await buildVariants({
    variant: 'both',
    buildRoot,
    build: async ({ variant }) => {
      if (variant === 'browser') {
        await writeFile(common, 'common');
        await writeFile(log, 'browser');
      } else {
        assert.equal(await readFile(common, 'utf8'), 'common');
        assert.equal(await readFile(log, 'utf8'), 'browser');
        await writeFile(log, 'test', { flag: 'a' });
      }
      for (const directory of ['runtime', 'generated', 'target-sources']) {
        await mkdir(join(buildRoot, directory));
      }
      for (const file of files) {
        await writeFile(join(buildRoot, file), variant, { flag: 'wx' });
      }
    },
  });
  assert.ok(result);
  assert.equal(await readFile(join(result.browser, '.ninja_log'), 'utf8'), 'browser');
  assert.equal(await readFile(log, 'utf8'), 'browsertest');
  for (const variant of ['browser', 'test'] as const) {
    for (const file of files) {
      assert.equal(await readFile(join(result[variant], file), 'utf8'), variant);
    }
  }
});

test('a single build keeps its original result and does not require paired outputs', async () => {
  await using temporary = await temporaryDirectory();
  const result = await buildVariants({ buildRoot: temporary.root, variant: 'test', build: async ({ variant }) => variant });
  assert.equal(result, 'test');
});
