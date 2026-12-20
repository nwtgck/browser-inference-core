import { createMetrics } from '#tools/ci/metrics';
import { ninjaSummary } from '#tools/ci/summary';
import { READ_ENV_BICORE_SOURCE_ROOT, READ_ENV_LCB_TEST_DAWN_PACKAGE } from '#tools/shared/node-env';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, relative, resolve } from 'node:path';
import { test } from 'node:test';

import { prepareSources } from '#runtimes/llama-cpp/tools/prepare';
import { prepareBuildInputs } from '#runtimes/llama-cpp/tools/build';
import { directory, regularFile } from '#tools/shared/files';
import { runProcess } from '#tools/shared/process';
import { observeSource } from '#tools/source/capture';

const sourceRoot = resolve(READ_ENV_BICORE_SOURCE_ROOT() ?? process.cwd());
const dawn = resolve(READ_ENV_LCB_TEST_DAWN_PACKAGE() ?? join(sourceRoot, '.tools/emdawnwebgpu_pkg'));

async function readProviderFixtures({ root }: { root: string }): Promise<Map<string, Buffer>> {
  const fixtures = new Map<string, Buffer>();
  for (const entry of await readdir(root, { recursive: true, withFileTypes: true })) {
    if (entry.isDirectory()) {
      continue;
    }
    const path = join(entry.parentPath, entry.name);
    const name = relative(root, path);
    assert.ok(entry.isFile(), `Unexpected provider fixture entry: ${name}`);
    const bytes = await readFile(path);
    assert.ok(bytes.length > 0 && !bytes.includes('#include'), `Unexpanded or empty provider fixture: ${name}`);
    fixtures.set(name, bytes);
  }
  return fixtures;
}

function assertSharedProviderFixtures({ ordinary, diagnostic }: {
  ordinary: ReadonlyMap<string, Buffer>;
  diagnostic: ReadonlyMap<string, Buffer>;
}): void {
  assert.deepEqual([...diagnostic.keys()].sort(), [...ordinary.keys()].sort());
  // Node's assertion diff expands both maps byte by byte on a mismatch.
  // Compare exactly and bound failure output to the affected file name.
  for (const [name, bytes] of ordinary) {
    assert.ok(diagnostic.get(name)?.equals(bytes), `Ordinary and diagnostic providers emitted different fixtures at ${name}`);
  }
}

test('a shared shader mismatch identifies the fixture without displaying shader bytes', () => {
  const name = 'projection.wgsl';
  const ordinary = new Map([[name, Buffer.from('const tile_size = 4u;')]]);
  const diagnostic = new Map([[name, Buffer.from('const tile_size = 8u;')]]);
  assert.throws(() => assertSharedProviderFixtures({ ordinary, diagnostic }), {
    message: `Ordinary and diagnostic providers emitted different fixtures at ${name}`,
  });
});

// Native declarations and deterministic external API doubles are not GPU or
// browser execution. Required inputs must be explicit; never substitute history.
test('current native contracts use the production TypeScript preparation', { timeout: 1_200_000 }, async context => {
  await directory({ path: join(sourceRoot, 'runtimes/llama-cpp/vendor/llama.cpp') });
  await regularFile({ path: join(dawn, 'webgpu/include/webgpu/webgpu.h') });
  await using workspace = {
    path: await mkdtemp(join(tmpdir(), 'llama-native-contracts-')),
    async [Symbol.asyncDispose]() {
      await rm(this.path, { recursive: true, force: true });
    },
  };
  const work = workspace.path;
  const metrics = createMetrics({ checkoutRoot: sourceRoot });
  const source = await observeSource({ checkoutRoot: sourceRoot, mode: { kind: 'local' } });
  const captured = await metrics.measure({
    phase: 'native.capture',
    packageKind: undefined,
    operation: () => prepareBuildInputs({
      context: { checkoutRoot: sourceRoot, toolingRoot: join(sourceRoot, 'build/tooling'), outputRoot: work, toolchainRoot: join(sourceRoot, '.tools') },
      source,
      selection: { profile: 'webgpu-wasm32-jspi', variant: 'test', kind: 'native' },
      additionalInputs: ['tests/runtimes/llama-cpp/native', 'tests/runtimes/llama_cpp/inkling-output', 'tests/runtimes/llama_cpp/mtmd-overlay'],
    }),
  });
  const { inputs } = captured;
  const upstream = inputs.upstreamRoots['llama'];
  assert.ok(upstream);
  const fixture = join(inputs.compileRoot, 'tests/runtimes/llama-cpp/native');
  let ordinaryFixtures: Map<string, Buffer> | undefined;
  for (const gpuProfile of [false, true]) {
    await context.test(gpuProfile ? 'diagnostic current provider' : 'ordinary current provider', async () => {
      const mode = gpuProfile ? 'profile' : 'normal';
      const prepared = await metrics.measure({
        phase: `native.${mode}.prepare`,
        packageKind: undefined,
        operation: () => prepareSources({
          inputs,
          output: join(work, mode, 'source'),
          options: { target: 'native', webgpu: true, gpuProfile, fileRows: false, qsa: false, mtmdMode: 'cpu' },
          python: 'python3',
        }),
      });
      assert.equal(prepared.receipt.options.target, 'native');
      // Check the native rollback of the browser-only context change at its
      // selection point. Shared patches can still change the final context.
      const contextFile = 'src/llama-context.cpp';
      const selection = prepared.receipt.selections.find(entry => entry.file === contextFile);
      assert.ok(selection);
      assert.equal(selection.mode, 'upstream_native_context');
      const checkpointContext = prepared.receipt.patches.find(patch => patch.file === 'ggml-webgpu-checkpoint-batch-readback.patch')
        ?.files.find(file => file.path === contextFile);
      assert.ok(checkpointContext, 'missing browser checkpoint context receipt');
      assert.equal(selection.before.sha256, checkpointContext.afterSha256);
      assert.equal(selection.after.sha256, checkpointContext.beforeSha256);
      const build = join(work, mode, 'native');
      await metrics.measure({
        phase: `native.${mode}.configure`,
        packageKind: undefined,
        operation: () => runProcess({
          command: 'cmake',
          args: [
            '-S', fixture, '-B', build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
            `-DLCB_COMPILE_ROOT=${inputs.compileRoot}`, `-DLCB_PREPARED_SOURCE=${prepared.root}`,
            `-DLCB_DAWN_PACKAGE=${dawn}`, `-DLCB_NATIVE_GPU_PROFILE=${gpuProfile ? 'ON' : 'OFF'}`,
            `-DLCB_NATIVE_CPU_CONTRACTS=${gpuProfile ? 'OFF' : 'ON'}`,
          ],
          cwd: sourceRoot,
          timeoutMs: 60_000,
        }),
      });
      // The ordinary CPU contracts also build the full llama library for the Inkling model fixture.
      await metrics.measure({
        phase: `native.${mode}.build`,
        packageKind: undefined,
        operation: () => runProcess({
          command: 'cmake',
          args: ['--build', build, '--parallel', '2'],
          cwd: sourceRoot,
          capture: 'tee',
          timeoutMs: gpuProfile ? 360_000 : 600_000,
        }),
      });
      await metrics.observeNinja({ phase: `native.${mode}.build`, observation: await ninjaSummary({ path: join(build, '.ninja_log') }) });
      const result = await metrics.measure({ phase: `native.${mode}.ctest`, packageKind: undefined, operation: () => runProcess({ command: 'ctest', args: ['--test-dir', build, '--output-on-failure'], cwd: sourceRoot, timeoutMs: 120_000 }) });
      assert.match(result.stdout.toString(), /100% tests passed/u);
      const fixtureRoot = join(build, 'webgpu-provider-shaders');
      const fixtures = await readProviderFixtures({ root: fixtureRoot });
      assert.ok(fixtures.size > 4);
      const variantFixtures = await readProviderFixtures({ root: `${fixtureRoot}-variants` });
      assert.ok(variantFixtures.has('flash-attn-ranked-prefill-pair-select.wgsl'), 'Missing mode-specific ranked prefill selector');
      if (gpuProfile) {
        assert.ok(ordinaryFixtures);
        assertSharedProviderFixtures({ ordinary: ordinaryFixtures, diagnostic: fixtures });
        assert.ok(variantFixtures.size > 1, 'Missing diagnostic-only provider shader fixtures');
      } else {
        ordinaryFixtures = fixtures;
      }
      for (const size of [32, 64, 128, 256]) {
        const shader = await readFile(join(fixtureRoot, `q8-${size}.wgsl`), 'utf8');
        assert.ok(shader.includes(`@workgroup_size(${size})`));
        assert.ok(!shader.includes('#include'));
      }

      if (!gpuProfile) {
        for (const mtmdMode of ['cpu', 'webgpu'] as const) {
          const mtmdPrepared = mtmdMode === 'cpu' ? prepared : await metrics.measure({
            phase: 'native.mtmd.webgpu.prepare',
            packageKind: undefined,
            operation: () => prepareSources({
              inputs,
              output: join(work, 'mtmd-webgpu', 'source'),
              options: { target: 'wasm', webgpu: true, gpuProfile: false, fileRows: false, qsa: false, mtmdMode },
              python: 'python3',
            }),
          });
          const mtmdBuild = join(work, `mtmd-${mtmdMode}`, 'target');
          // The real upstream CMake target, with production include wiring.
          await metrics.measure({
            phase: `native.mtmd.${mtmdMode}.configure`,
            packageKind: undefined,
            operation: () => runProcess({
              command: 'cmake',
              args: [
                '-S', join(inputs.compileRoot, 'tests/runtimes/llama_cpp/mtmd-overlay'), '-B', mtmdBuild, '-G', 'Ninja',
                `-DLCB_COMPILE_ROOT=${inputs.compileRoot}`, `-DLCB_PREPARED_SOURCE=${mtmdPrepared.root}`,
                `-DLCB_WEBGPU=${mtmdMode === 'webgpu' ? 'ON' : 'OFF'}`,
              ],
              cwd: sourceRoot,
              timeoutMs: 60_000,
            }),
          });
          const files = (await readFile(join(mtmdBuild, 'mtmd-sources.txt'), 'utf8')).trim().split(';');
          assert.equal(new Set(files).size, files.length);
          const mtmdRoot = join(mtmdPrepared.root, 'tools/mtmd');
          for (const file of files) {
            assert.ok(file.startsWith(`${mtmdRoot}/`), `mtmd source outside coherent tree: ${file}`);
            await regularFile({ path: file });
          }
          for (const name of ['mtmd.cpp', 'mtmd-model.cpp', 'mtmd-subcontext.cpp']) {
            assert.ok(files.includes(join(mtmdRoot, name)));
          }
          assert.deepEqual(await readFile(join(mtmdBuild, 'upstream-mtmd-headers.txt')),
            await readFile(join(mtmdBuild, 'mtmd-headers.txt')));
          const compdb = await readFile(join(mtmdBuild, 'compile_commands.json'), 'utf8');
          assert.ok(!compdb.includes(join(upstream, 'tools/mtmd')));
          assert.ok(!compdb.includes('mtmd-source-overlay'));
          assert.ok(!compdb.includes('mtmd-tts-overlay'));
          if (mtmdMode === 'webgpu') {
            const contracts = join(work, 'mtmd-webgpu', 'contracts');
            await metrics.measure({
              phase: 'native.mtmd.contracts.configure',
              packageKind: undefined,
              operation: () => runProcess({
                command: 'cmake',
                args: [
                  '-S', join(fixture, 'cpu'), '-B', contracts, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
                  `-DLCB_COMPILE_ROOT=${inputs.compileRoot}`, `-DLCB_PREPARED_SOURCE=${mtmdPrepared.root}`,
                  '-DLCB_NATIVE_MTMD_CAPABILITY=1', '-DLCB_NATIVE_CHECKPOINT_WRITER=ON',
                ],
                cwd: sourceRoot,
                timeoutMs: 60_000,
              }),
            });
            await metrics.measure({ phase: 'native.mtmd.contracts.build', packageKind: undefined, operation: () => runProcess({ command: 'cmake', args: ['--build', contracts, '--target', 'mtmd-entry', 'mtmd-loader', 'mtmd-borrowed', 'checkpoint-writer', '--parallel', '2'], cwd: sourceRoot, timeoutMs: 300_000 }) });
            await metrics.observeNinja({ phase: 'native.mtmd.contracts.build', observation: await ninjaSummary({ path: join(contracts, '.ninja_log') }) });
            await metrics.measure({ phase: 'native.mtmd.contracts.ctest', packageKind: undefined, operation: () => runProcess({ command: 'ctest', args: ['--test-dir', contracts, '-R', '^(mtmd-(entry|loader|borrowed)|checkpoint-writer)$', '--output-on-failure'], cwd: sourceRoot, timeoutMs: 60_000 }) });
          }
        }
        const provider = join(prepared.root, 'ggml/src/ggml-webgpu/ggml-webgpu.cpp');
        const original = await readFile(provider);
        try {
          // Comments containing misleading braces are ordinary source input.
          await writeFile(provider, Buffer.concat([original, Buffer.from('\n// } unrelated provider documentation\n')]));
          await metrics.measure({ phase: 'native.provider.comment-rebuild', packageKind: undefined, operation: () => runProcess({ command: 'cmake', args: ['--build', build, '--target', 'webgpu-provider'], cwd: sourceRoot, timeoutMs: 90_000 }) });
          await metrics.measure({ phase: 'native.provider.comment-ctest', packageKind: undefined, operation: () => runProcess({ command: 'ctest', args: ['--test-dir', build, '-R', '^webgpu-provider$', '--output-on-failure'], cwd: sourceRoot, timeoutMs: 60_000 }) });
          // Full-TU compilation must diagnose code outside the exercised helpers.
          await writeFile(provider, Buffer.concat([original, Buffer.from('\nstruct unreferenced_native_contract { missing_native_contract_type value; };\n')]));
          await metrics.measure({
            phase: 'native.provider.reject-invalid-type',
            packageKind: undefined,
            operation: () => assert.rejects(
              runProcess({ command: 'cmake', args: ['--build', build, '--target', 'webgpu-provider'], cwd: sourceRoot, timeoutMs: 90_000 }),
              /missing_native_contract_type/u,
            ),
          });
        } finally {
          await writeFile(provider, original);
        }
        // Compile the actual loader with a new upstream enumerator. This must
        // fail through the production review inventory, even with its default.
        const metadataHeader = join(prepared.root, 'tools/mtmd/mtmd-impl.h');
        const metadataOriginal = await readFile(metadataHeader, 'utf8');
        const addedProjector = metadataOriginal.replace('enum projector_type {', 'enum projector_type {\n    PROJECTOR_TYPE_UNCLASSIFIED_TEST_ONLY,');
        assert.notEqual(addedProjector, metadataOriginal);
        try {
          await writeFile(metadataHeader, addedProjector);
          await metrics.measure({
            phase: 'native.mtmd.reject-unknown-projector',
            packageKind: undefined,
            operation: () => assert.rejects(
              runProcess({ command: 'cmake', args: ['--build', build, '--target', 'native-mtmd-model'], cwd: sourceRoot, timeoutMs: 90_000 }),
              /PROJECTOR_TYPE_UNCLASSIFIED_TEST_ONLY/u,
            ),
          });
        } finally {
          await writeFile(metadataHeader, metadataOriginal);
        }
      }
    });
  }
});
