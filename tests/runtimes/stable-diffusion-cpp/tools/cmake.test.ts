import assert from 'node:assert/strict';
import { appendFile, copyFile, mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { test } from 'node:test';
import { runProcess } from '#tools/shared/process';
import { sourceFixture, write } from './source.test-support.js';

const fixtureDirectory = path.resolve('tests/runtimes/stable-diffusion-cpp/tools/fixtures');
const runtimeDirectory = 'runtimes/stable-diffusion-cpp';
const dawnLibrary = '// Configure-only WebGPU port at @EMDAWNWEBGPU_DIR@\n';

async function configure({ variant, jspi, memory64, identities }: { variant: string; jspi: boolean; memory64: boolean; identities: unknown }) {
  const fixture = await sourceFixture();
  try {
    const sourceRoot = fixture.repository;
    const runtime = path.join(sourceRoot, runtimeDirectory);
    const toolingRoot = path.join(fixture.root, 'emit');
    const output = path.join(fixture.root, 'configured');
    const sd = path.join(fixture.root, 'sd');
    const ggml = path.join(fixture.root, 'ggml');
    const dawnRoot = path.join(fixture.root, 'emdawnwebgpu_pkg');
    await write({ root: dawnRoot, name: 'webgpu/src/library_webgpu.js', text: dawnLibrary });
    await mkdir(path.join(runtime, 'native/abi'), { recursive: true });
    for (const name of ['bridge.cpp', 'metadata.cpp']) {
      await copyFile(path.join(fixtureDirectory, 'configure-only.cpp'), path.join(runtime, 'native/abi', name));
    }
    for (const name of ['sd', 'ggml']) {
      await write({ root: fixture.root, name: `${name}/include/${name === 'sd' ? 'stable-diffusion' : 'ggml'}.h`, text: '// configure-only public header\n' });
    }
    await copyFile(path.join(fixtureDirectory, 'upstream-CMakeLists.txt'), path.join(sd, 'CMakeLists.txt'));
    await copyFile(path.join(fixtureDirectory, 'configure-only.cpp'), path.join(sd, 'configure-only.cpp'));
    await write({ root: sourceRoot, name: 'tools/abi/Bindings.cmake', text: await readFile(path.join(fixtureDirectory, 'BicoreAbi.cmake'), 'utf8') });
    await write({ root: sourceRoot, name: 'tools/shared/TargetSources.cmake', text: await readFile(path.resolve('tools/shared/TargetSources.cmake'), 'utf8') });
    await write({ root: toolingRoot, name: `${runtimeDirectory}/tools/bindings.js`, text: '// configure-only ABI entry\n' });
    await write({ root: runtime, name: 'CMakeLists.txt', text: `${await readFile(path.resolve(runtimeDirectory, 'CMakeLists.txt'), 'utf8')}\ninclude("${path.join(fixtureDirectory, 'inspect.cmake')}")\n` });
    await copyFile(path.resolve(runtimeDirectory, 'config/variants.json'), path.join(runtime, 'config/variants.json'));
    for (const name of ['wasm-probes.cpp', 'qwen-timestep-probe.cpp', 'bf16-weights-probe.cpp', 'graph-walk-probe.cpp', 'conv3d-bias-probe.cpp', 'webgpu-performance-probe.cpp']) {
      const destination = path.join(sourceRoot, 'tests/runtimes/stable_diffusion_cpp', name);
      await mkdir(path.dirname(destination), { recursive: true });
      await copyFile(path.join(fixtureDirectory, 'configure-only.cpp'), destination);
    }
    const receipt = path.join(fixture.root, 'receipt.json');
    await writeFile(receipt, JSON.stringify({ upstreams: identities }));
    await runProcess({
      command: 'cmake',
      args: ['-S', runtime, '-B', output, '-G', 'Ninja', '-DEMSCRIPTEN=ON',
        `-DSDCB_SOURCE=${sd}`, `-DSDCB_GGML_SOURCE=${ggml}`, `-DSDCB_PROVENANCE=${receipt}`,
        `-DEMDAWNWEBGPU_DIR=${dawnRoot}`,
        `-DSDCB_CHECKOUT_ROOT=${sourceRoot}`, `-DSDCB_COMPILE_ROOT=${sourceRoot}`, `-DSDCB_TOOLING_ROOT=${toolingRoot}`, `-DSDCB_NODE=${process.execPath}`,
        `-DSDCB_VARIANT=${variant}`, `-DSDCB_JSPI=${jspi ? 'ON' : 'OFF'}`, `-DSDCB_MEMORY64=${memory64 ? 'ON' : 'OFF'}`,
        `-DSDCB_MAXIMUM_MEMORY=${memory64 ? '17179869184' : '4294967296'}`,
      ],
      cwd: fixture.root,
    });
    const data: Record<string, string> = {};
    for (const name of ['upstream-identities', 'abi-inputs', 'link-options', 'defines', 'link-inputs', 'sources', 'backend-defines', 'backend-options']) {
      data[name] = await readFile(path.join(output, `${name}.txt`), 'utf8');
    }
    const dawnLinkInput = path.join(output, 'emdawnwebgpu-library-link-input.js');
    return { fixture, data, sourceRoot, dawnLinkInput, output, runtime };
  } catch (error) {
    await fixture[Symbol.asyncDispose]();
    throw error;
  }
}

const identities = { 'stable-diffusion': { commit: 'a'.repeat(40) }, ggml: { commit: 'b'.repeat(40) } };

test('evaluated CMake targets preserve browser/test and suspension boundaries', async () => {
  for (const variant of ['browser', 'test']) {
    for (const jspi of [false, true]) {
      const configured = await configure({ variant, jspi, memory64: false, identities });
      await using fixture = configured.fixture;
      const { data, sourceRoot, dawnLinkInput } = configured;
      assert.equal(data['upstream-identities'], `${'a'.repeat(40)}-bicore;${'b'.repeat(40)}-bicore;bicore`);
      assert.ok(data['abi-inputs']?.startsWith(`core;stable-diffusion-cpp;${sourceRoot};`));
      assert.equal(data['backend-defines']?.split(';').filter((value) => value === 'GGML_WEBGPU_BATCH_PARAM_UPLOADS=1').length, 1);
      assert.ok(data['link-options']?.includes(jspi ? '-sJSPI=1' : '-sASYNCIFY=1'));
      const inputs = data['link-inputs']?.split(';') ?? [];
      assert.ok(inputs.includes(path.join(configured.output, 'generated/exports.json')));
      assert.equal(inputs.includes(path.join(configured.output, 'generated/jspi-exports.json')), jspi);
      assert.equal(data['link-options']?.split(';').includes(`-sJSPI_EXPORTS=@${path.join(configured.output, 'generated/jspi-exports.json')}`), jspi);
      assert.ok(data['link-inputs']?.split(';').includes(dawnLinkInput));
      assert.equal(await readFile(dawnLinkInput, 'utf8'), dawnLibrary);
      assert.equal(data['sources']?.includes('/wasm-probes.cpp'), variant === 'test');
      assert.equal(data['defines']?.includes('SDCB_VARIANT_TEST=1'), variant === 'test');
      assert.ok(data['defines']?.includes('GGML_MAX_NAME=160'));
      if (!jspi) {
        assert.equal(data['backend-options']?.includes('-exceptions'), false);
      }
    }
  }
});

test('Release links bound single-caller inlining at -O3 and use -O1 only for fast JSPI tests', async () => {
  const { fixture: workspace, output, runtime } = await configure({ variant: 'browser', jspi: true, memory64: false, identities });
  await using fixture = workspace;
  // Reconfigure the same tree as in a paired build. Inspect the effective
  // optimization level after CMake combines language flags and target options.
  // The post-link size limit must stay off compilation and fast test links.
  function limitsInlining({ flags }: { flags: string[] }) {
    const prefix = '-sBINARYEN_EXTRA_PASSES=';
    return flags.some(flag => flag.startsWith(prefix) && flag.slice(prefix.length).split(',').some(
      option => /^(?:--)?one-caller-inline-max-function-size=[1-9]\d*$/u.test(option),
    ));
  }
  for (const [buildType, variant, jspi, fast, expectedLink] of [
    ['Release', 'browser', 'ON', undefined, '-O3'],
    ['Release', 'test', 'ON', undefined, '-O1'],
    ['Release', 'test', 'OFF', undefined, '-O3'],
    ['Debug', 'test', 'ON', undefined, '-O0'],
    ['Release', 'test', 'ON', 'OFF', '-O3'],
  ] as const) {
    await runProcess({
      command: 'cmake',
      args: ['-S', runtime, '-B', output, '-DCMAKE_CXX_FLAGS_RELEASE=-O3', '-DCMAKE_CXX_FLAGS_DEBUG=-O0',
        `-DCMAKE_BUILD_TYPE=${buildType}`, `-DSDCB_VARIANT=${variant}`, `-DSDCB_JSPI=${jspi}`,
        ...(fast ? [`-DBICORE_FAST_TEST_LINK=${fast}`] : [])],
      cwd: fixture.root,
    });
    const { stdout } = await runProcess({ command: 'ninja', args: ['-t', 'commands', 'core'], cwd: output });
    const commands = stdout.toString().trim().split('\n').map((line) => line.split(/\s+/u));
    const compileCommands = commands.filter((args) => args.includes('-c'));
    assert.ok(compileCommands.length > 0);
    for (const args of compileCommands) {
      assert.equal(args.filter((flag) => flag.startsWith('-O')).at(-1), buildType === 'Release' ? '-O3' : '-O0');
      assert.ok(!limitsInlining({ flags: args }));
    }
    const link = commands.find((args) => args.includes('runtime/core.mjs'));
    assert.ok(link);
    assert.equal(link.filter((flag) => flag.startsWith('-O')).at(-1), expectedLink);
    assert.equal(limitsInlining({ flags: link }), expectedLink === '-O3');
  }
});

test('Ninja relinks for consumed export lists and compiled fingerprints, independently of type declarations', async () => {
  for (const jspi of [false, true]) {
    const { fixture: workspace, sourceRoot, output, runtime } = await configure({ variant: 'browser', jspi, memory64: false, identities });
    await using fixture = workspace;
    // Keep the production core and ABI dependency edges. Strip only the Wasm
    // flags so a host compiler can build the small observation executable.
    await appendFile(path.join(runtime, 'CMakeLists.txt'), `
set_property(TARGET core stable-diffusion PROPERTY COMPILE_OPTIONS "")
set_property(TARGET core PROPERTY LINK_OPTIONS "")
`);
    await write({ root: runtime, name: 'native/abi/metadata.cpp', text: '#include "fingerprint.h"\n#include <cstdio>\nint main() { std::puts(BICORE_ABI_FINGERPRINT); }\n' });
    for (const file of ['Bindings.cmake', 'ConfigureFingerprint.cmake', 'fingerprint.h.in']) {
      await copyFile(path.resolve('tools/abi', file), path.join(sourceRoot, 'tools/abi', file));
    }
    await write({ root: fixture.root, name: 'src/lib/libasync.js', text: '' });
    await write({ root: sourceRoot, name: 'tests/runtimes/stable-diffusion-cpp/native/browser-probes.h', text: '' });
    await write({ root: runtime, name: 'bindings/module-options.d.ts', text: '' });
    const input = path.join(runtime, 'tools/bindings.ts');
    await write({ root: runtime, name: 'tools/bindings.ts', text: '' });
    // Seed the generator's products. Changing one at a time isolates Ninja's
    // downstream behavior even for lists that normally change together.
    const generated = path.join(output, 'generated');
    for (const name of ['schema.json', 'schema.mjs', 'functions.d.ts', 'functions.mjs', 'exports.json', 'jspi-exports.json', 'core.d.ts', 'module-options.d.ts']) {
      await write({ root: generated, name, text: '' });
    }
    for (const name of ['abi.json', 'core.d.ts', 'module-options.d.ts']) {
      await write({ root: path.join(output, 'runtime'), name, text: '' });
    }
    const fingerprint = path.join(generated, 'abi-fingerprint.json');
    await writeFile(fingerprint, JSON.stringify({ schemaSha256: 'a'.repeat(64) }));
    await runProcess({ command: 'cmake', args: ['-S', runtime, '-B', output, `-DEMSCRIPTEN_ROOT_PATH=${fixture.root}`], cwd: fixture.root });
    const executable = path.join(output, 'runtime/core.mjs');
    async function build() {
      await runProcess({ command: 'cmake', args: ['--build', output, '--target', 'core'], cwd: fixture.root });
      return (await stat(executable, { bigint: true })).mtimeNs;
    }
    const first = await build();
    await writeFile(path.join(generated, 'module-options.d.ts'), 'export type Options = {};\n');
    assert.equal(await build(), first);
    await writeFile(path.join(generated, 'exports.json'), '["_entry"]\n');
    const exportsChanged = await build();
    assert.ok(exportsChanged > first);
    await writeFile(path.join(generated, 'jspi-exports.json'), '["_suspend"]\n');
    assert.equal((await build()) > exportsChanged, jspi);
    await writeFile(fingerprint, JSON.stringify({ schemaSha256: 'b'.repeat(64) }));
    await writeFile(input, '// rerun fingerprint generation\n');
    await build();
    const result = await runProcess({ command: executable, args: [], cwd: fixture.root });
    assert.equal(result.stdout.toString().trim(), 'b'.repeat(64));
  }
});

test('evaluated CMake supports memory64 JSPI and rejects unsupported modes and malformed pins', async () => {
  const configured = await configure({ variant: 'browser', jspi: true, memory64: true, identities });
  await using fixture = configured.fixture;
  assert.ok(configured.data['link-options']?.includes('-sMEMORY64=1'));
  assert.ok(configured.data['link-options']?.includes('-sMAXIMUM_MEMORY=17179869184'));
  await assert.rejects(configure({ variant: 'browser', jspi: false, memory64: true, identities }), /memory64 profile requires JSPI/);
  await assert.rejects(configure({ variant: 'browser', jspi: true, memory64: false, identities: {} }), /Invalid upstream identity/);
});
