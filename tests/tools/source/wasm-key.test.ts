import assert from 'node:assert/strict';
import { chmod, mkdir, rename, writeFile } from 'node:fs/promises';
import { dirname, join, relative } from 'node:path';
import test from 'node:test';
import ts from 'typescript';
import { runtimeNames } from '#tools/shared/contracts';
import { wasmSourceKey } from '#tools/source/wasm-key';
import { commitFiles, git, initializeRepository, temporaryDirectory } from '#tests/tools/shared/fixtures.test-support';

const selection = {
  runtime: 'speech-cpp',
  profile: 'cpu',
  variant: 'both',
  environment: 'compiler-plan',
  profileConfiguration: { memory64: false },
  variantConfiguration: { test: { debug: true }, browser: { debug: false } },
} as const;

async function put({ root, path, text }: { root: string; path: string; text: string }): Promise<void> {
  await mkdir(join(root, dirname(path)), { recursive: true });
  await writeFile(join(root, path), text);
}

test('Wasm keys bind the selected commit tree, modes, paths and compilation settings', async () => {
  await using temporary = await temporaryDirectory();
  const root = temporary.root;
  await initializeRepository({ root });
  await writeFile(join(root, 'new input'), 'x');
  const sourceCommit = await commitFiles({ root });
  const options = { ...selection, checkoutRoot: root, sourceCommit };
  const first = await wasmSourceKey(options);
  assert.match(first, /^[a-f0-9]{64}$/u);
  assert.equal(await wasmSourceKey({ ...options, sourceCommit: await commitFiles({ root }) }), first);
  await chmod(join(root, 'new input'), 0o755);
  const executable = await wasmSourceKey({ ...options, sourceCommit: await commitFiles({ root }) });
  assert.notEqual(executable, first);
  await rename(join(root, 'new input'), join(root, 'renamed'));
  assert.notEqual(await wasmSourceKey({ ...options, sourceCommit: await commitFiles({ root }) }), executable);
  assert.equal(await wasmSourceKey(options), first);
  for (const change of [
    { environment: 'new-compiler' }, { profile: 'gpu' }, { variant: 'browser' },
    { profileConfiguration: { memory64: true } }, { variantConfiguration: { test: { debug: false }, browser: { debug: false } } },
  ]) {
    assert.notEqual(await wasmSourceKey({ ...options, ...change }), first);
  }
  const tree = await git({ root, args: ['rev-parse', 'HEAD^{tree}'] });
  await assert.rejects(wasmSourceKey({ ...options, sourceCommit: tree }), /commit/u);
  await assert.rejects(wasmSourceKey({ ...options, sourceCommit: 'HEAD' }), /commit/u);
});

test('only unselected profiles and compile matrix scheduling are independent of the Wasm build', async () => {
  await using temporary = await temporaryDirectory();
  const root = temporary.root;
  await initializeRepository({ root });
  const profiles = 'runtimes/speech-cpp/config/profiles.json';
  const workflow = '.github/workflows/build.yml';
  const initial = `env: {FLAGS: fast}
jobs:
  speech-cpp-compile:
    strategy:
      matrix:
        include:
          - {profile: cpu, variant: both}
    steps:
      - run: build
`;
  async function key(): Promise<string> {
    return wasmSourceKey({ ...selection, checkoutRoot: root, sourceCommit: await commitFiles({ root }) });
  }
  await put({ root, path: profiles, text: JSON.stringify({ cpu: selection.profileConfiguration }) });
  await put({ root, path: workflow, text: initial });
  const first = await key();
  const extra = initial.replace('    steps:', '          - {profile: gpu, variant: both}\n    steps:');
  await put({ root, path: workflow, text: extra });
  assert.equal(await key(), first);
  await put({ root, path: profiles, text: JSON.stringify({ gpu: { memory64: true }, cpu: selection.profileConfiguration }) });
  assert.equal(await key(), first);
  await put({ root, path: workflow, text: initial.replace('profile: cpu', 'profile: cpu+gpu') });
  assert.equal(await key(), first);
  for (const text of [extra.replace('run: build', 'run: rebuild'), extra.replace('FLAGS: fast', 'FLAGS: small'), extra.replace('profile: cpu', 'profile: cpu, flags: small')]) {
    await put({ root, path: workflow, text });
    assert.notEqual(await key(), first);
  }
  await put({ root, path: workflow, text: initial });
  await put({ root, path: profiles, text: JSON.stringify({ cpu: { memory64: true } }) });
  assert.notEqual(await key(), first);
});

test('shared inputs and captured native fixtures invalidate the consuming runtimes only', async () => {
  await using temporary = await temporaryDirectory();
  const root = temporary.root;
  await initializeRepository({ root });
  async function keys() {
    const sourceCommit = await commitFiles({ root });
    return Promise.all(runtimeNames.map(runtime => wasmSourceKey({ ...selection, checkoutRoot: root, sourceCommit, runtime })));
  }
  const initial = await keys();
  for (const path of ['README.md', 'docs/verification.md', 'tests/tools/test.ts', '.github/tests/build.test.ts', 'tools/publication/source.ts']) {
    await put({ root, path, text: 'independent' });
  }
  assert.deepEqual(await keys(), initial);
  let previous = initial;
  for (const [path, owners] of [
    ['runtimes/llama-cpp/tools/build.ts', ['llama-cpp']],
    ['runtimes/speech-cpp/CMakeLists.txt', ['speech-cpp']],
    ['runtimes/speech-cpp/config/variants.json', ['speech-cpp']],
    ['tests/runtimes/speech-cpp/native/probe.cpp', ['speech-cpp']],
    ['tests/runtimes/stable_diffusion_cpp/probe.cpp', ['stable-diffusion-cpp']],
    ['00-dto/llama-cpp/index.ts', runtimeNames],
    ['runtimes/shared/bridge.ts', runtimeNames],
    ['tools/shared/TargetSources.cmake', runtimeNames],
    ['tools/toolchain/config.ts', runtimeNames],
    ['runtimes/future/unknown', runtimeNames],
  ] as const) {
    await put({ root, path, text: 'input' });
    const next = await keys();
    assert.deepEqual(runtimeNames.filter((_, index) => next[index] !== previous[index]), owners, path);
    previous = next;
  }
});

test('llama keys bind the pinned upstream and its embedded Git history metadata', async () => {
  await using temporary = await temporaryDirectory();
  const root = temporary.root;
  await initializeRepository({ root });
  const path = 'runtimes/llama-cpp/vendor/llama.cpp';
  const upstream = join(root, path);
  await initializeRepository({ root: upstream });
  await commitFiles({ root: upstream });
  const pin = await commitFiles({ root: upstream });
  await git({ root, args: ['update-index', '--add', '--cacheinfo', `160000,${pin},${path}`] });
  const options = { ...selection, checkoutRoot: root, sourceCommit: await commitFiles({ root }), runtime: 'llama-cpp' } as const;
  const full = await wasmSourceKey(options);
  await writeFile(join(upstream, '.git/shallow'), `${pin}\n`);
  const shallow = await wasmSourceKey(options);
  assert.notEqual(shallow, full);
  await git({ root: upstream, args: ['config', 'core.abbrev', '16'] });
  const abbreviated = await wasmSourceKey(options);
  assert.notEqual(abbreviated, shallow);
  await commitFiles({ root: upstream });
  assert.equal(await wasmSourceKey(options), abbreviated);
  assert.notEqual(await wasmSourceKey({ ...options, sourceCommit: await commitFiles({ root }) }), abbreviated);
});

test('runtime tooling does not import private sources excluded from its Wasm key', () => {
  const root = process.cwd();
  for (const runtime of runtimeNames) {
    const project = ts.getParsedCommandLineOfConfigFile(join(root, `tsconfig.${runtime}.json`), { types: [], noLib: true, noEmit: true }, {
      ...ts.sys,
      onUnRecoverableConfigFileDiagnostic: diagnostic => assert.fail(ts.flattenDiagnosticMessageText(diagnostic.messageText, '\n')),
    });
    assert.ok(project);
    const program = ts.createProgram({ rootNames: project.fileNames, options: project.options });
    const excluded = ['tools/publication/', 'tests/', ...runtimeNames.filter(other => other !== runtime).map(other => `runtimes/${other}/`)];
    const paths = program.getSourceFiles().map(file => relative(root, file.fileName));
    assert.ok(paths.includes(`runtimes/${runtime}/tools/build.ts`));
    assert.deepEqual(paths.filter(path => excluded.some(prefix => path.startsWith(prefix))), [], runtime);
  }
});
