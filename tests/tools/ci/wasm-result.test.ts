import assert from 'node:assert/strict';
import { cp, readFile, rename, symlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import test from 'node:test';
import { decodeSpeechManifest, decodeSpeechProvenance } from '#dto/speech-cpp';
import { main } from '#tools/ci/cli';
import { restoreWasmResult, saveWasmResult } from '#tools/ci/wasm-result';
import { assemblePackage, validatePackage } from '#tools/package/aggregate';
import { bytesIdentity, readMetadata } from '#tools/package/files';
import { encodeArtifactIntegrity } from '#tools/package/integrity';
import { fixtureSource, fixtureTreeFingerprint, packageFixture, sourceRoot, write } from '#tests/tools/package/fixtures.test-support';
import { commitFiles, initializeRepository } from '#tests/tools/shared/fixtures.test-support';

const repository = 'example/project';
const selection = {
  runtime: 'speech-cpp',
  profile: 'webgpu-wasm32-jspi',
  variant: 'both',
  key: 'f'.repeat(64),
  sourceCommit: fixtureSource,
  identity: '4'.repeat(32),
} as const;

async function prepare({ root }: { root: string }) {
  const output = join(root, 'job');
  const cache = join(root, 'candidate');
  const inputs = join(root, 'package-inputs');
  const manifestPath = join(inputs, selection.runtime, 'manifest.json');
  const manifest = await readMetadata({ path: manifestPath, decode: decodeSpeechManifest });
  const variants = manifest.profiles[selection.profile]?.variants;
  assert.ok(variants?.browser && variants.test);
  const stage = join(output, 'stage', selection.profile);
  await cp(join(root, 'build-inputs', selection.runtime, selection.profile), stage, { recursive: true });
  await write({ path: join(output, 'toolchain-licenses/LICENSE'), data: 'notice' });
  for (const [variant, provenance] of Object.entries(variants)) {
    provenance.buildCache.identity = selection.identity;
    await writeFile(join(stage, variant, 'provenance.json'), JSON.stringify(provenance));
  }
  return { output, cache, inputs, manifest, manifestPath, variants, stage };
}

test('signed inventory binds both variants to their original build even across multiple publications', async () => {
  await using fixture = await packageFixture();
  const { root } = fixture;
  assert.equal(fixture.validated.manifest.wasmResults, undefined);
  const { output, cache, inputs, manifest, manifestPath, variants, stage } = await prepare({ root });
  const result = await saveWasmResult({ selection, cache, output });
  for (const [variant, provenance] of Object.entries(variants)) {
    const staged = await readMetadata({ path: join(stage, variant, 'provenance.json'), decode: decodeSpeechProvenance });
    assert.deepEqual(staged.buildCache.wasmResult, result);
    provenance.buildCache = staged.buildCache;
  }
  await writeFile(manifestPath, JSON.stringify(manifest));
  const directory = join(root, 'new-package');
  const build = { sourceRoot, inputs, destination: directory, checkNpmPack: false };
  const published = await assemblePackage(build);
  assert.deepEqual(published.manifest.wasmResults, [result]);
  const options = { directory, sourceRoot, requireClean: true, checkNpmPack: false };
  await validatePackage(options);
  await writeFile(join(directory, 'manifest.json'), JSON.stringify({ ...published.manifest, wasmResults: [] }));
  await assert.rejects(validatePackage(options), /Wasm results differ/u);

  const next = { ...selection, sourceCommit: '7'.repeat(40) };
  const destination = join(root, 'restored');
  const document = encodeArtifactIntegrity({ repository, sourceCommit: fixtureSource, fingerprint: fixtureTreeFingerprint, manifest: Buffer.from(JSON.stringify(published.manifest)) });
  const verifiedDigest = bytesIdentity({ data: document }).sha256;
  const restore = { selection: next, output: destination, cache, repository, document, verifiedDigest };
  await assert.rejects(restoreWasmResult({ ...restore, verifiedDigest: '0'.repeat(64) }), /changed/u);
  await assert.rejects(restoreWasmResult({ ...restore, repository: 'other/project' }), /inventory/u);
  await assert.rejects(restoreWasmResult({ ...restore, selection: { ...next, key: '0'.repeat(64) } }), /matching/u);
  await assert.rejects(restoreWasmResult({ ...restore, selection: { ...next, variant: 'browser' } }), /matching/u);
  await assert.rejects(restoreWasmResult({ ...restore, selection: { ...next, identity: '9'.repeat(32) } }), /compiler/u);
  await restoreWasmResult(restore);
  assert.equal(await readFile(join(destination, 'toolchain-licenses/LICENSE'), 'utf8'), 'notice');
  for (const variant of ['browser', 'test']) {
    const path = join('stage', selection.profile, variant, 'provenance.json');
    const original = await readMetadata({ path: join(cache, path), decode: decodeSpeechProvenance });
    const restored = await readMetadata({ path: join(destination, path), decode: decodeSpeechProvenance });
    assert.equal(original.sourceCommit, fixtureSource);
    assert.equal(original.buildCache.wasmResult, undefined);
    assert.deepEqual(restored, {
      ...original,
      sourceCommit: next.sourceCommit,
      sourceInputs: { ...original.sourceInputs, sourceCommit: next.sourceCommit },
      buildCache: { ...original.buildCache, wasmResult: result, verifiedAgainst: verifiedDigest },
    });
  }
  const again = encodeArtifactIntegrity({ repository, sourceCommit: next.sourceCommit, fingerprint: fixtureTreeFingerprint, manifest: Buffer.from(JSON.stringify({ ...published.manifest, sourceCommit: next.sourceCommit })) });
  const third = join(root, 'third');
  await restoreWasmResult({ ...restore, output: third, selection: { ...next, sourceCommit: '8'.repeat(40) }, document: again, verifiedDigest: bytesIdentity({ data: again }).sha256 });
  const provenance = await readMetadata({ path: join(third, 'stage', selection.profile, 'test/provenance.json'), decode: decodeSpeechProvenance });
  assert.equal(provenance.buildCache.wasmResult?.builtFrom, fixtureSource);

  const rejected = { ...restore, output: join(root, 'bad') };
  const license = join(cache, 'toolchain-licenses/LICENSE');
  await writeFile(license, 'altered');
  await assert.rejects(restoreWasmResult(rejected), /file identities/u);
  await writeFile(license, 'notice');
  await writeFile(join(cache, 'stage', selection.profile, 'test/runtime/core.wasm'), 'altered');
  await assert.rejects(restoreWasmResult(rejected), /file identities/u);
  await symlink(license, join(cache, 'linked'));
  await assert.rejects(restoreWasmResult(rejected), /link/iu);
  await assert.rejects(readFile(rejected.output), { code: 'ENOENT' });

  const browser = variants.browser;
  assert.ok(browser);
  delete browser.buildCache.wasmResult;
  await writeFile(manifestPath, JSON.stringify(manifest));
  await assert.rejects(assemblePackage(build), /Inconsistent paired/u);
});

test('local and mismatched provenance cannot authorize new cache entries', async () => {
  await using fixture = await packageFixture();
  const { output, cache, variants, stage } = await prepare({ root: fixture.root });
  const browser = variants.browser;
  assert.ok(browser);
  for (const overrides of [{ sourceDirty: true }, { sourceCommit: '6'.repeat(40) }, { sourceInputs: { ...browser.sourceInputs, mode: 'local' } }]) {
    await writeFile(join(stage, 'browser/provenance.json'), JSON.stringify({ ...browser, ...overrides }));
    await assert.rejects(saveWasmResult({ output, cache, selection }), /Wrong source/u);
  }
  const original = JSON.stringify(browser);
  await writeFile(join(stage, 'browser/provenance.json'), original);
  await writeFile(join(stage, 'test/provenance.json'), original);
  await assert.rejects(saveWasmResult({ output, cache, selection }), /Wrong source/u);
  assert.equal(await readFile(join(stage, 'browser/provenance.json'), 'utf8'), original);
  await assert.rejects(readFile(cache), { code: 'ENOENT' });
});

test('a grouped cache preserves a verified sibling when a profile is built or replaced', async () => {
  await using fixture = await packageFixture();
  const { root } = fixture;
  const { output, cache, variants } = await prepare({ root });
  const other = { ...selection, profile: 'cpu-wasm32', key: 'b'.repeat(64), identity: '1'.repeat(32) };
  const neighbor = join(root, 'another-cache');
  const stage = join(output, 'stage', other.profile);
  await cp(join(output, 'stage', selection.profile), stage, { recursive: true });
  for (const [name, provenance] of Object.entries(variants)) {
    await writeFile(join(stage, name, 'provenance.json'), JSON.stringify({
      ...provenance,
      profile: other.profile,
      buildCache: { ...provenance.buildCache, identity: other.identity },
    }));
  }
  const first = await saveWasmResult({ output, cache, selection });
  const second = await saveWasmResult({ output, cache: neighbor, selection: other });
  await assert.rejects(readFile(join(cache, 'stage', other.profile, 'test/provenance.json')), { code: 'ENOENT' });
  await assert.rejects(readFile(join(neighbor, 'toolchain-licenses/LICENSE')), { code: 'ENOENT' });
  const document = encodeArtifactIntegrity({
    repository,
    sourceCommit: fixtureSource,
    fingerprint: fixtureTreeFingerprint,
    manifest: Buffer.from(JSON.stringify({ ...fixture.validated.manifest, wasmResults: [first, second] })),
  });
  const restored = join(root, 'group');
  const options = { output: restored, document, repository, verifiedDigest: bytesIdentity({ data: document }).sha256 };
  await restoreWasmResult({ ...options, cache, selection });
  await assert.rejects(restoreWasmResult({ ...options, cache: neighbor, selection: { ...other, identity: '0'.repeat(32) } }), /compiler/u);
  await restoreWasmResult({ ...options, cache: neighbor, selection: other });
  assert.deepEqual(await saveWasmResult({ output: restored, cache, selection }), first);
  assert.equal(await readFile(join(restored, 'toolchain-licenses/LICENSE'), 'utf8'), 'notice');
  for (const member of [selection, other]) {
    const path = join(restored, 'stage', member.profile, 'browser/provenance.json');
    const { buildCache } = await readMetadata({ path, decode: decodeSpeechProvenance });
    assert.equal(buildCache.verifiedAgainst, options.verifiedDigest);
    assert.equal(buildCache.wasmResult?.key, member.key);
  }
  await writeFile(join(cache, 'toolchain-licenses/LICENSE'), 'changed');
  await assert.rejects(saveWasmResult({ output: restored, cache, selection }), /changed before saving/u);
});

test('the offline CLI verifies the selected checkout and restores a split variant with metrics disabled', async () => {
  await using fixture = await packageFixture();
  const { variants } = await prepare({ root: fixture.root });
  const browser = variants.browser;
  assert.ok(browser);
  const checkoutRoot = join(fixture.root, 'checkout');
  await initializeRepository({ root: checkoutRoot });
  await writeFile(join(checkoutRoot, '.gitignore'), '/build/\n/.cache/\n');
  const first = await commitFiles({ root: checkoutRoot });
  const output = join(checkoutRoot, 'build/runtimes', selection.runtime);
  const path = join(output, 'stage', selection.profile, 'browser/provenance.json');
  await write({ path, data: JSON.stringify({ ...browser, sourceCommit: first, sourceInputs: { ...browser.sourceInputs, sourceCommit: first } }) });
  const inputs = ['--runtime', selection.runtime, '--variant', 'browser', '--profile', selection.profile, '--key', selection.key, '--identity', selection.identity];
  await main({ checkoutRoot, args: ['wasm-result', 'save', ...inputs, '--source-commit', first] });
  const cached = await readMetadata({ path, decode: decodeSpeechProvenance });
  const result = cached.buildCache.wasmResult;
  assert.ok(result);
  await rename(output, join(fixture.root, 'first-job'));
  const document = encodeArtifactIntegrity({
    repository,
    sourceCommit: first,
    fingerprint: fixtureTreeFingerprint,
    manifest: Buffer.from(JSON.stringify({ ...fixture.validated.manifest, sourceCommit: first, wasmResults: [result] })),
  });
  const file = join(fixture.root, 'integrity.yaml');
  await writeFile(file, document);
  const args = ['wasm-result', 'restore', ...inputs, '--repository', repository, '--document', file, '--verified-digest', bytesIdentity({ data: document }).sha256, '--source-commit'];
  await writeFile(join(checkoutRoot, 'README.md'), 'docs');
  await assert.rejects(main({ checkoutRoot, args: [...args, first] }), /dirty/u);
  const next = await commitFiles({ root: checkoutRoot });
  await assert.rejects(main({ checkoutRoot, args: [...args, first] }), /expected release commit/u);
  await main({ checkoutRoot, args: [...args, next] });
  const restored = await readMetadata({ path, decode: decodeSpeechProvenance });
  assert.equal(restored.sourceCommit, next);
  assert.equal(restored.buildCache.wasmResult?.builtFrom, first);
  assert.equal(restored.buildCache.wasmResult?.variant, 'browser');
});
