import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { test } from 'node:test';
import llamaProfiles from '#runtimes/llama-cpp/config/profiles.json' with { type: 'json' };
import { cachePlan, cacheRestoreDecision, configureCache } from '#tools/toolchain/cache';
import type { ToolchainConfiguration } from '#tools/toolchain/config';
import { temporaryDirectory } from '#tests/tools/shared/fixtures.test-support';

const toolchain: ToolchainConfiguration = {
  emsdkVersion: '6.0.9',
  emscriptenRelease: 'a'.repeat(40),
  nodeVersion: '22.16.0',
  emscriptenAsyncifyBigIntPatch: { file: 'toolchain/patches/emscripten-asyncify-bigint.patch', bytes: 1, sha256: 'c'.repeat(64) },
  emscriptenTypeScriptPatch: { file: 'toolchain/patches/emscripten-typescript-signatures.patch', bytes: 1, sha256: 'f'.repeat(64) },
  dawnTag: 'test',
  dawnSha256: 'd'.repeat(64),
  dawnCompletedFuturesPatch: { file: 'toolchain/patches/emdawnwebgpu-completed-futures.patch', bytes: 1, sha256: '4'.repeat(64) },
  typescriptVersion: '6.0.3',
};
const options = {
  runtime: 'llama-cpp' as const,
  profile: 'cpu-wasm32',
  variant: 'browser',
  profileConfiguration: { memory64: false, jspi: false },
  variantConfiguration: { assertions: 0 },
  sourceCommit: 'e'.repeat(40),
  toolchain,
  ccacheVersion: 'ccache 4',
  platform: { os: 'Linux', arch: 'X64', environment: 'fixture' },
  workspace: '/work',
};
const wasm64 = {
  ...options,
  profile: 'webgpu-wasm64-jspi',
  profileConfiguration: llamaProfiles['webgpu-wasm64-jspi'],
};
const profiled = {
  ...wasm64,
  profile: 'webgpu-wasm64-jspi-gpu-profile',
  profileConfiguration: llamaProfiles['webgpu-wasm64-jspi-gpu-profile'],
};

test('immutable cache snapshots reuse their SDK and object partitions across source commits', () => {
  const base = cachePlan(options);
  const next = cachePlan({ ...options, sourceCommit: 'f'.repeat(40) });
  assert.notEqual(base.emKey, next.emKey);
  assert.notEqual(base.ccKey, next.ccKey);
  assert.equal(base.emRestorePrefix, next.emRestorePrefix);
  assert.equal(base.ccRestorePrefix, next.ccRestorePrefix);
  assert.equal(cacheRestoreDecision({ requestedKey: next.emKey, matchedKey: base.emKey, outcome: 'success', restorePrefix: next.emRestorePrefix }), 'accept');
  const other = cachePlan({ ...options, profileConfiguration: { memory64: true, jspi: true } });
  assert.notEqual(base.ccRestorePrefix, other.ccRestorePrefix);
  assert.notEqual(base.emRestorePrefix, other.emRestorePrefix);
  assert.notEqual(base.emKey, other.emKey);
  assert.equal(cacheRestoreDecision({ requestedKey: next.emKey, matchedKey: other.emKey, outcome: 'success', restorePrefix: next.emRestorePrefix }), 'fresh');
  assert.equal(base.dawnKey, other.dawnKey);
});

test('runtime, profile and variant isolate compiler caches while the Dawn archive is shared by content', () => {
  const plans = [
    cachePlan(options),
    cachePlan({ ...options, runtime: 'stable-diffusion-cpp' }),
    cachePlan({ ...options, profile: 'webgpu-wasm32-jspi' }),
    cachePlan({ ...options, variant: 'test' }),
    cachePlan({ ...options, variant: 'both', variantConfiguration: { browser: options.variantConfiguration, test: { assertions: 1 } } }),
  ];
  for (const key of ['identity', 'emKey', 'emRestorePrefix', 'ccRestorePrefix', 'ccCachePath', 'ccStagingPath', 'emStagingPath'] as const) {
    assert.equal(new Set(plans.map(plan => plan[key])).size, plans.length, key);
  }
  assert.equal(new Set(plans.map(plan => plan.dawnKey)).size, 1);
});

test('changing either variant invalidates the paired compiler caches', () => {
  const pair = { ...options, variant: 'both' };
  const browser = { assertions: 0 };
  const testVariant = { assertions: 1 };
  const base = cachePlan({ ...pair, variantConfiguration: { browser, test: testVariant } });
  for (const variantConfiguration of [{ browser: { assertions: 1 }, test: testVariant }, { browser, test: { assertions: 0 } }]) {
    const changed = cachePlan({ ...pair, variantConfiguration });
    assert.notEqual(changed.emRestorePrefix, base.emRestorePrefix);
    assert.notEqual(changed.ccRestorePrefix, base.ccRestorePrefix);
  }
});

test('compatible profiles can seed ccache while keeping distinct snapshots, provenance and sysroots', async () => {
  await using temporary = await temporaryDirectory();
  const normal = cachePlan(wasm64);
  const diagnostics = cachePlan(profiled);
  assert.ok(normal.ccSharedPrefix);
  assert.equal(normal.ccSharedPrefix, diagnostics.ccSharedPrefix);
  assert.equal(normal.ccNamespace, diagnostics.ccNamespace);
  assert.equal(normal.ccStagingPath, diagnostics.ccStagingPath);
  assert.notEqual(normal.ccCachePath, diagnostics.ccCachePath);
  assert.notEqual(normal.emStagingPath, diagnostics.emStagingPath);
  assert.notEqual(normal.emRestorePrefix, diagnostics.emRestorePrefix);
  assert.notEqual(normal.identity, diagnostics.identity);
  assert.notEqual(normal.ccRestorePrefix, diagnostics.ccRestorePrefix);
  for (const plan of [normal, diagnostics]) {
    assert.ok(plan.ccRestorePrefix.startsWith(plan.ccSharedPrefix));
    assert.equal(plan.ccKey, plan.ccRestorePrefix + options.sourceCommit);
    const environment = await configureCache({ workRoot: temporary.root, plan });
    assert.equal(environment['BIC_CACHE_ID'], plan.identity);
    const config = await readFile(join(temporary.root, '.cache/ccache.conf'), 'utf8');
    assert.ok(config.split('\n').includes(`namespace = ${normal.ccNamespace}`));
  }
});

test('production pairs can seed split variants and CPU can seed JSPI without sharing linked results', () => {
  const settings = { browser: options.variantConfiguration, test: { assertions: 1 } };
  const diagnostics = cachePlan({ ...profiled, variant: 'both', variantConfiguration: settings });
  const cpu = cachePlan({ ...options, variant: 'both', variantConfiguration: settings, profileConfiguration: llamaProfiles['cpu-wasm32'] });
  const gpu = cachePlan({ ...options, variant: 'both', variantConfiguration: settings, profile: 'webgpu-wasm32-jspi', profileConfiguration: llamaProfiles['webgpu-wasm32-jspi'] });
  for (const [left, right] of [
    [diagnostics, cachePlan(wasm64)],
    [diagnostics, cachePlan({ ...wasm64, variant: 'test', variantConfiguration: settings.test })],
    [cpu, gpu],
  ] as const) {
    assert.equal(left.ccSharedPrefix, right.ccSharedPrefix);
    assert.equal(left.ccStagingPath, right.ccStagingPath);
    assert.notEqual(left.ccRestorePrefix, right.ccRestorePrefix);
    assert.notEqual(left.identity, right.identity);
    assert.notEqual(left.emRestorePrefix, right.emRestorePrefix);
  }
});

test('only complete and compatible compiler settings can share objects', () => {
  const normal = cachePlan(wasm64);
  const settings = wasm64.profileConfiguration;
  for (const profileConfiguration of [options.profileConfiguration, { ...settings, asyncify: undefined }, { ...settings, pthreads: 0 }]) {
    const incomplete = cachePlan({ ...wasm64, profileConfiguration });
    assert.equal(incomplete.ccSharedPrefix, '');
    assert.equal(incomplete.ccNamespace, incomplete.identity);
  }
  for (const other of [
    cachePlan({ ...wasm64, runtime: 'stable-diffusion-cpp' }),
    cachePlan({ ...wasm64, profileConfiguration: { ...settings, memory64: false } }),
    cachePlan({ ...wasm64, profileConfiguration: { ...settings, asyncify: true } }),
    cachePlan({ ...wasm64, profileConfiguration: { ...settings, pthreads: true } }),
    cachePlan({ ...wasm64, toolchain: { ...toolchain, emscriptenRelease: '1'.repeat(40) } }),
    cachePlan({ ...wasm64, toolchain: { ...toolchain, dawnSha256: '0'.repeat(64) } }),
    cachePlan({ ...wasm64, ccacheVersion: 'ccache 5' }),
    cachePlan({ ...wasm64, platform: { ...options.platform, environment: 'different' } }),
    cachePlan({ ...wasm64, workspace: '/different' }),
  ]) {
    assert.notEqual(other.ccNamespace, normal.ccNamespace);
    assert.notEqual(other.ccSharedPrefix, normal.ccSharedPrefix);
  }
});

test('a shared restore needs a successful snapshot with a valid profile identity and commit', () => {
  const requested = cachePlan(wasm64);
  const matched = cachePlan({ ...profiled, sourceCommit: 'f'.repeat(40) });
  const restore = { requestedKey: requested.ccKey, restorePrefix: requested.ccRestorePrefix, matchedKey: matched.ccKey, outcome: 'success' as const };
  assert.equal(cacheRestoreDecision(restore), 'fresh');
  assert.equal(cacheRestoreDecision({ ...restore, sharedPrefix: '' }), 'fresh');
  const sharedPrefix = requested.ccSharedPrefix;
  const shared = { ...restore, sharedPrefix };
  assert.equal(cacheRestoreDecision(shared), 'accept');
  assert.equal(cacheRestoreDecision({ ...shared, outcome: 'failure' }), 'fresh');
  assert.equal(cacheRestoreDecision({ ...shared, requestedKey: requested.emKey }), 'fresh');
  assert.equal(cacheRestoreDecision({ ...shared, requestedKey: requested.ccKey + '0' }), 'fresh');
  for (const matchedKey of [
    cachePlan({ ...profiled, runtime: 'speech-cpp' }).ccKey,
    matched.emKey,
    sharedPrefix + options.sourceCommit,
    sharedPrefix + 'x'.repeat(32) + '-' + options.sourceCommit,
    matched.ccRestorePrefix + 'x'.repeat(40),
    matched.ccKey + '0',
  ]) {
    assert.equal(cacheRestoreDecision({ ...shared, matchedKey }), 'fresh');
  }
});

test('SDK, compile image, workspace and selected configuration changes partition Wasm caches', () => {
  const base = cachePlan(options);
  const changed = [
    cachePlan({ ...options, toolchain: { ...toolchain, emsdkVersion: '6.0.10' } }),
    cachePlan({ ...options, toolchain: { ...toolchain, emscriptenRelease: '0'.repeat(40) } }),
    cachePlan({ ...options, toolchain: { ...toolchain, emscriptenAsyncifyBigIntPatch: { ...toolchain.emscriptenAsyncifyBigIntPatch, sha256: '0'.repeat(64) } } }),
    cachePlan({ ...options, toolchain: { ...toolchain, emscriptenTypeScriptPatch: { ...toolchain.emscriptenTypeScriptPatch, sha256: '0'.repeat(64) } } }),
    cachePlan({ ...options, toolchain: { ...toolchain, dawnCompletedFuturesPatch: { ...toolchain.dawnCompletedFuturesPatch, sha256: '0'.repeat(64) } } }),
    cachePlan({ ...options, platform: { ...options.platform, environment: 'another-image' } }),
    cachePlan({ ...options, platform: { ...options.platform, arch: 'ARM64' } }),
    cachePlan({ ...options, platform: { ...options.platform, os: 'another-os' } }),
    cachePlan({ ...options, workspace: '/another-workspace' }),
    cachePlan({ ...options, profileConfiguration: { memory64: true, jspi: false } }),
    cachePlan({ ...options, variantConfiguration: { assertions: 1 } }),
  ];
  for (const plan of changed) {
    assert.notEqual(plan.identity, base.identity);
    assert.notEqual(plan.emKey, base.emKey);
    assert.notEqual(plan.emRestorePrefix, base.emRestorePrefix);
    assert.notEqual(plan.ccRestorePrefix, base.ccRestorePrefix);
    assert.equal(plan.dawnKey, base.dawnKey);
  }
  const dawn = cachePlan({ ...options, toolchain: { ...toolchain, dawnSha256: '0'.repeat(64) } });
  assert.notEqual(dawn.dawnKey, base.dawnKey);
  assert.notEqual(dawn.emKey, base.emKey);
  assert.notEqual(dawn.emRestorePrefix, base.emRestorePrefix);
  assert.notEqual(dawn.ccRestorePrefix, base.ccRestorePrefix);
});

test('a ccache version change partitions objects while leaving the sysroot reusable', () => {
  const base = cachePlan(options);
  const updated = cachePlan({ ...options, ccacheVersion: 'ccache 5' });
  assert.notEqual(updated.identity, base.identity);
  assert.notEqual(updated.ccRestorePrefix, base.ccRestorePrefix);
  assert.equal(updated.emKey, base.emKey);
  assert.equal(updated.emRestorePrefix, base.emRestorePrefix);
  assert.equal(updated.dawnKey, base.dawnKey);
});

test('cache keys reject path injection and incomplete partition identity', () => {
  for (const profile of ['../outside', 'cpu\nINJECTED=value']) {
    assert.throws(() => cachePlan({ ...options, profile }), /Invalid cache path/u);
  }
  assert.throws(() => cachePlan({ ...options, variant: '../../outside' }), /Invalid cache path/u);
  assert.throws(() => cachePlan({ ...options, sourceCommit: 'HEAD' }), /Invalid source commit/u);
  assert.throws(() => cachePlan({ ...options, ccacheVersion: '' }), /Incomplete cache partition/u);
  assert.throws(() => cachePlan({ ...options, platform: { ...options.platform, environment: '' } }), /Incomplete cache partition/u);
  assert.throws(() => cachePlan({ ...options, workspace: '' }), /Incomplete cache partition/u);
});

test('only a successful exact or permitted partition restore is admitted', () => {
  const plan = cachePlan(options);
  assert.equal(cacheRestoreDecision({ requestedKey: plan.emKey, matchedKey: plan.emKey, outcome: 'success' }), 'accept');
  assert.equal(cacheRestoreDecision({ requestedKey: plan.emKey, matchedKey: plan.emKey, outcome: 'failure' }), 'fresh');
  assert.equal(cacheRestoreDecision({ requestedKey: plan.emKey, matchedKey: `${plan.emRestorePrefix}${'f'.repeat(40)}`, outcome: 'success', restorePrefix: plan.emRestorePrefix }), 'accept');
  assert.equal(cacheRestoreDecision({ requestedKey: plan.emKey, matchedKey: `${plan.emRestorePrefix}${'f'.repeat(40)}`, outcome: 'failure', restorePrefix: plan.emRestorePrefix }), 'fresh');
  assert.equal(cacheRestoreDecision({ requestedKey: plan.emKey, matchedKey: `${plan.emRestorePrefix}not-a-source`, outcome: 'success', restorePrefix: plan.emRestorePrefix }), 'fresh');
  assert.equal(cacheRestoreDecision({ requestedKey: plan.ccKey, matchedKey: `${plan.ccRestorePrefix}${'f'.repeat(40)}`, outcome: 'success', restorePrefix: plan.ccRestorePrefix }), 'accept');
  assert.equal(cacheRestoreDecision({ requestedKey: plan.ccKey, matchedKey: `${plan.ccRestorePrefix}not-a-source`, outcome: 'success', restorePrefix: plan.ccRestorePrefix }), 'fresh');
  assert.equal(cacheRestoreDecision({ requestedKey: plan.ccKey, matchedKey: 'another-key', outcome: 'success', restorePrefix: plan.ccRestorePrefix }), 'fresh');
  assert.equal(cacheRestoreDecision({ requestedKey: plan.ccKey, matchedKey: undefined, outcome: 'miss' }), 'fresh');
});

test('standard ccache policy is recreated independently of restored objects', async () => {
  await using temporary = await temporaryDirectory();
  const workRoot = temporary.root;
  await mkdir(join(workRoot, '.cache'));
  await writeFile(join(workRoot, '.cache/ccache.conf'), `\
sloppiness = time_macros
hard_link = true
base_dir = /old-workspace
`);
  const plan = cachePlan(options);
  const environment = await configureCache({ workRoot, plan });
  assert.notEqual(plan.ccStagingPath, plan.ccCachePath);
  assert.notEqual(plan.emStagingPath, plan.emCachePath);
  assert.equal(environment['CCACHE_DIR'], join(workRoot, plan.ccCachePath));
  assert.equal(environment['EM_CACHE'], join(workRoot, plan.emCachePath));
  assert.equal(environment['EM_COMPILER_WRAPPER'], 'ccache');
  const config = new Map<string, string>();
  for (const line of (await readFile(join(workRoot, '.cache/ccache.conf'), 'utf8')).trim().split('\n')) {
    const [name, value] = line.split('=').map(value => value.trim());
    assert.ok(name !== undefined && value !== undefined);
    config.set(name, value);
  }
  for (const [name, value] of [['compiler_check', 'content'], ['direct_mode', 'false'], ['sloppiness', ''], ['hard_link', 'false'], ['file_clone', 'false'], ['namespace', plan.identity]] as const) {
    assert.equal(config.get(name), value, name);
  }
  assert.equal(config.has('base_dir'), false);
});
