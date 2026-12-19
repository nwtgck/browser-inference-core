import test from 'node:test';
import assert from 'node:assert/strict';
import { READ_ENV_PATH } from '#tools/shared/node-env';
import { stubEnvironment } from '#tests/tools/shared/node-env.test-support';
import { constants } from 'node:fs';
import { access, chmod, readFile, rename, rm } from 'node:fs/promises';
import { delimiter, join } from 'node:path';
import { temporaryDirectory } from '#tests/tools/shared/fixtures.test-support';
import { buildPackage } from '#runtimes/llama-cpp/tools/package';
import { stageBuiltProfile } from '#runtimes/llama-cpp/tools/build';
import { decodeLlamaProvenance } from '#dto/llama-cpp';
import { verifyRuntimePackage as verifyLlama } from '#runtimes/llama-cpp/tools/verify';
import { verifyRuntimePackage as verifySpeech } from '#runtimes/speech-cpp/tools/verify';
import { verifyRuntimePackage as verifyImage } from '#runtimes/stable-diffusion-cpp/tools/verify';
import { assembleAndFreezePackage, freezePackage, type VerifySource } from '#tools/publication/artifacts';
import { verifyGitTree } from '#tools/publication/git';
import { assemblePackage, validatePackage } from '#tools/package/aggregate';
import { packageFiles } from '#tools/package/files';
import { runProcess } from '#tools/shared/process';
import { artifactDirectories } from '#tools/shared/contracts';
import { decodePackageMetadata } from '#dto/shared';
import { makeRuntime, packageFixture, rehashRuntime, sourceRoot, fixtureSource, fixtureTreeFingerprint, write } from './fixtures.test-support.js';

test('the llama build stages compiler notices where the package consumer reads them', async () => {
  await using temporary = await temporaryDirectory();
  const root = temporary.root;
  await makeRuntime({ root, runtime: 'llama-cpp', selection: 'minimal' });
  const context = { checkoutRoot: sourceRoot, toolingRoot: join(sourceRoot, 'build/tooling'), outputRoot: join(root, 'output'), toolchainRoot: join(root, 'toolchain') };
  await write({ path: join(context.toolchainRoot, 'emsdk/LICENSE'), data: 'SDK manager notice fixture\n' });
  await write({ path: join(context.toolchainRoot, 'emsdk/upstream/emscripten/LICENSE'), data: 'Compiler notice fixture\n' });
  await write({ path: join(context.toolchainRoot, 'emsdk/upstream/emscripten/system/lib/libc/musl/COPYRIGHT'), data: 'Musl attribution fixture\n' });
  await write({ path: join(context.toolchainRoot, 'emdawnwebgpu_pkg/webgpu/LICENSE'), data: 'Dawn attribution fixture\n' });
  for (const variant of ['browser', 'test']) {
    const buildDirectory = join(root, 'build-inputs/llama-cpp/cpu-wasm32', variant);
    const provenance = decodeLlamaProvenance({ input: JSON.parse(await readFile(join(buildDirectory, 'provenance.json'), 'utf8')) });
    await stageBuiltProfile({
      context,
      selection: { profile: 'cpu-wasm32', variant, includeToolchainNotices: variant === 'browser' },
      built: { kind: 'built', buildDirectory, runtimeDirectory: join(buildDirectory, 'runtime'), generatedDirectory: join(buildDirectory, 'generated'), provenance },
    });
  }
  const notices = join(context.outputRoot, 'toolchain-licenses');
  const compilerNotices = join(notices, 'emscripten');
  const dawnNotices = join(notices, 'emdawnwebgpu_pkg');
  const upstream = join(root, 'llama.cpp');
  await write({ path: join(upstream, 'LICENSE'), data: 'Upstream notice fixture\n' });
  const destination = join(root, 'package');
  const packaged = await buildPackage({ sourceRoot, buildRoot: join(context.outputRoot, 'stage'), destination, profiles: ['cpu-wasm32'], licenseRoots: [compilerNotices, dawnNotices, upstream], checkNpmPack: false });
  assert.equal(await readFile(join(destination, 'licenses/0/LICENSE'), 'utf8'), 'Compiler notice fixture\n');
  assert.equal(await readFile(join(destination, 'licenses/0/system/lib/libc/musl/COPYRIGHT'), 'utf8'), 'Musl attribution fixture\n');
  assert(packaged.input.licenseIndex.components.some(component => component.id === 'emscripten/musl'));
  assert(packaged.input.licenseIndex.components.some(component => component.id === 'emdawnwebgpu_pkg/webgpu'));
});

test('runtime assembly preserves its previous valid output on payload, schema, notice and npm failures', async () => {
  await using temporary = await temporaryDirectory();
  const root = temporary.root;
  await makeRuntime({ root, runtime: 'llama-cpp', selection: 'minimal' });
  const licenseRoot = join(root, 'llama.cpp');
  await write({ path: join(licenseRoot, 'LICENSE'), data: 'Explicit synthetic standalone fixture notice' });
  const destination = join(root, 'assembled');
  const buildRoot = join(root, 'build-inputs/llama-cpp');
  const options = { sourceRoot, buildRoot, destination, profiles: ['cpu-wasm32'], licenseRoots: [licenseRoot], checkNpmPack: false };
  await buildPackage(options);
  const original = await readFile(join(destination, 'manifest.json'));
  for (const relative of ['cpu-wasm32/test/runtime/core.wasm', 'cpu-wasm32/browser/generated/schema.json']) {
    const path = join(buildRoot, relative);
    const saved = path + '.saved';
    await rename(path, saved);
    await assert.rejects(buildPackage(options));
    assert.deepEqual(await readFile(join(destination, 'manifest.json')), original);
    await rename(saved, path);
  }
  await rm(join(licenseRoot, 'LICENSE'));
  await assert.rejects(buildPackage(options), /No license notices/u);
  assert.deepEqual(await readFile(join(destination, 'manifest.json')), original);
  await write({ path: join(licenseRoot, 'LICENSE'), data: 'Explicit synthetic standalone fixture notice' });
  const command = join(root, 'bin/npm');
  await write({
    path: command,
    data: `\
#!/bin/sh
exit 42
`,
  });
  await chmod(command, 0o755);
  using environment = stubEnvironment({ values: { PATH: join(root, 'bin') + ':' + (READ_ENV_PATH() ?? '') } });
  await assert.rejects(buildPackage({ ...options, checkNpmPack: true }), /exited with 42/u);
  assert.deepEqual(await readFile(join(destination, 'manifest.json')), original);
});

test('aggregate activation requires every independently valid runtime input', async () => {
  await using fixture = await packageFixture();
  const original = await readFile(join(fixture.directory, 'manifest.json'));
  for (const runtime of ['llama-cpp', 'stable-diffusion-cpp', 'speech-cpp']) {
    const input = join(fixture.root, 'package-inputs', runtime);
    await rename(input, input + '.saved');
    await assert.rejects(assemblePackage({ sourceRoot, inputs: join(fixture.root, 'package-inputs'), destination: fixture.directory, checkNpmPack: false }));
    assert.deepEqual(await readFile(join(fixture.directory, 'manifest.json')), original);
    await rename(input + '.saved', input);
  }
});

test('rehashing package metadata cannot introduce build hooks, peers or bundled dependencies', async () => {
  await using fixture = await packageFixture();
  const path = join(fixture.directory, artifactDirectories['llama-cpp'], 'package.json');
  const original = JSON.parse(await readFile(path, 'utf8')) as object;
  for (const [field, value] of [['scripts', { preinstall: 'unexpected' }], ['dependencies', { extra: '1' }], ['devDependencies', { extra: '1' }], ['optionalDependencies', { extra: '1' }], ['peerDependencies', { extra: '1' }], ['peerDependenciesMeta', { extra: {} }], ['bundleDependencies', ['extra']], ['bundledDependencies', ['extra']], ['workspaces', ['extra']]] as const) {
    await write({ path, data: JSON.stringify({ ...original, [field]: value }) });
    await rehashRuntime({ directory: fixture.directory, runtime: 'llama-cpp', change: () => {} });
    await assert.rejects(validatePackage({ sourceRoot, directory: fixture.directory, requireClean: true, checkNpmPack: false }), /install-time/u);
  }
});

test('aggregate checks all four npm package boundaries while deferred assembly performs no pack', async () => {
  await using fixture = await packageFixture();
  let npm: string | undefined;
  for (const directory of (READ_ENV_PATH() ?? '').split(delimiter)) {
    const candidate = join(directory, 'npm');
    try {
      await access(candidate, constants.X_OK);
      npm = candidate;
      break;
    } catch { /* Try the next executable search directory. */ }
  }
  assert(npm, 'A real npm executable is required');
  const command = join(fixture.root, 'bin/npm');
  const log = join(fixture.root, 'packs.log');
  await write({ path: join(fixture.root, 'bin/package.json'), data: '{"type":"commonjs"}' });
  await write({
    path: command,
    data: `\
#!${process.execPath}
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');
fs.appendFileSync(process.env.BICORE_TEST_NPM_LOG, JSON.stringify({ cwd: process.cwd(), name: JSON.parse(fs.readFileSync(path.join(process.cwd(), 'package.json'), 'utf8')).name }) + '\\n');
const child = spawn(process.env.BICORE_TEST_NPM_REAL, process.argv.slice(2), { stdio: 'inherit' });
child.on('error', error => { console.error(error); process.exitCode = 1; });
child.on('close', code => { process.exitCode = code === null ? 1 : code; });
`,
  });
  await chmod(command, 0o755);
  using environment = stubEnvironment({ values: { PATH: join(fixture.root, 'bin') + delimiter + (READ_ENV_PATH() ?? ''), BICORE_TEST_NPM_LOG: log, BICORE_TEST_NPM_REAL: npm } });
  await assemblePackage({ sourceRoot, inputs: join(fixture.root, 'package-inputs'), destination: join(fixture.root, 'deferred'), checkNpmPack: false });
  await assert.rejects(readFile(log), { code: 'ENOENT' });
  await validatePackage({ sourceRoot, directory: fixture.directory, requireClean: true, checkNpmPack: true });
  const packed = (await readFile(log, 'utf8')).trim().split('\n').map(line => JSON.parse(line) as { name: string });
  assert.deepEqual(packed.map(item => item.name), ['llama-cpp-browser-core', 'stable-diffusion-cpp-browser-core', 'speech-cpp-browser-core', 'browser-inference-core']);
  await write({ path: log, data: '' });
  await verifyLlama({ sourceRoot, directory: join(fixture.root, 'package-inputs/llama-cpp'), requireClean: true, checkNpmPack: true });
  await verifyImage({ sourceRoot, directory: join(fixture.root, 'package-inputs/stable-diffusion-cpp'), requireClean: true, checkNpmPack: true });
  await verifySpeech({ sourceRoot, directory: join(fixture.root, 'package-inputs/speech-cpp'), requireClean: true, checkNpmPack: true });
  let sourceChecks = 0;
  const verifySource: VerifySource = async ({ sourceCommit, manifests }) => {
    sourceChecks++;
    const image = Object.values(Object.values(manifests['stable-diffusion-cpp'].profiles)[0]!.variants)[0]!;
    // Explicit synthetic report facts; this test counts package boundaries, not source correctness.
    return { sourceCommit, treeFingerprint: fixtureTreeFingerprint, runtimes: { 'llama-cpp': { upstream: manifests['llama-cpp'].llamaCommit, preparations: {}, verifiedVariants: [] }, 'stable-diffusion-cpp': { upstreams: manifests['stable-diffusion-cpp'].upstreams, preparation: image.preparedSources, patches: [], verifiedVariants: [] }, 'speech-cpp': { upstreams: manifests['speech-cpp'].upstreams, preparation: { files: 0, sha256: '0'.repeat(64) }, patches: [], verifiedVariants: [] } } };
  };
  const common = { sourceRoot, branch: 'artifacts', expectedSource: fixtureSource, repository: 'fixture/browser-inference-core', verifySource };
  const saved = await freezePackage({
    ...common,
    packageDirectory: fixture.directory,
    work: join(fixture.root, 'publication'),
    receipt: join(fixture.root, 'frozen.json'),
  });
  const handoff = (await readFile(log, 'utf8')).trim().split('\n').map(line => JSON.parse(line) as { name: string });
  assert.deepEqual(handoff.map(item => item.name), ['llama-cpp-browser-core', 'stable-diffusion-cpp-browser-core', 'speech-cpp-browser-core', 'browser-inference-core']);
  assert.equal(sourceChecks, 1);
  await write({ path: log, data: '' });
  const phases: string[] = [];
  const releaseDirectory = join(fixture.root, 'release');
  const work = join(fixture.root, 'direct-publication');
  const direct = await assembleAndFreezePackage({
    ...common,
    inputs: join(fixture.root, 'package-inputs'),
    work,
    releaseDirectory,
    receipt: join(fixture.root, 'direct-frozen.json'),
    measure: async ({ phase, operation }) => {
      phases.push(phase);
      return operation();
    },
  });
  assert.deepEqual(direct, saved);
  assert.equal(sourceChecks, 2);
  assert.deepEqual((await readFile(log, 'utf8')).trim().split('\n').map(line => (JSON.parse(line) as { name: string }).name), ['browser-inference-core']);
  assert.deepEqual(phases, ['publication.freeze.validate-inputs', 'publication.freeze.copy', 'publication.freeze.public-exports', 'publication.freeze.npm-pack', 'publication.freeze.git-stage', 'publication.freeze.git-verify']);
  // Exercise npm's tarball consumer, including the envelope and all runtime payloads.
  await using consumer = await temporaryDirectory();
  await write({ path: join(consumer.root, 'package.json'), data: '{"private":true}' });
  await runProcess({
    command: npm,
    args: ['install', '--offline', '--ignore-scripts', '--no-audit', '--no-fund', '--cache', join(consumer.root, 'cache'), join(releaseDirectory, 'browser-inference-core.tgz')],
    cwd: consumer.root,
  });
  const installed = join(consumer.root, 'node_modules/browser-inference-core');
  await verifyGitTree({ work, tree: direct.tree, files: await packageFiles({ root: installed, exclude: [] }) });
  const root = join(fixture.directory, artifactDirectories['llama-cpp']);
  const metadata = decodePackageMetadata({ input: JSON.parse(await readFile(join(root, 'package.json'), 'utf8')) });
  await write({ path: join(root, 'package.json'), data: JSON.stringify({ ...metadata, private: true, files: ['api/'] }) });
  await rehashRuntime({ directory: fixture.directory, runtime: 'llama-cpp', change: () => {} });
  await assert.rejects(validatePackage({ sourceRoot, directory: fixture.directory, requireClean: true, checkNpmPack: true }), /npm pack tree mismatch/u);
});
