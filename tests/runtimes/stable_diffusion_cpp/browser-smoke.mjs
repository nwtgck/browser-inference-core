import { READ_ENV_BIC_BROWSER_RESULTS_FILE, READ_ENV_SDCB_TEST_WEBGPU } from '#tools/shared/node-env';
// Real Wasm/Worker/filesystem/callback tests plus small synthetic Qwen timestep
// and 3D convolution graphs. SDCB_TEST_WEBGPU=1 also checks WebGPU arithmetic.
import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { browserVariantsForPhase, withBrowserPackage, writeBrowserResults } from '../browser-smoke-harness.mjs';
import { imageSmokeScope } from './browser-smoke-contract.mjs';

const packageRoot = path.resolve(process.argv[2] ?? 'dist/package');
const phase = process.argv[3] ?? 'full';
const variants = browserVariantsForPhase({ phase });
const testWebGpu = variants.includes('test') && READ_ENV_SDCB_TEST_WEBGPU() === '1';
const resultFile = READ_ENV_BIC_BROWSER_RESULTS_FILE();

async function smoke({ browser, url }) {
  const page = await browser.newPage();
  await page.goto(url);
  const profiles = JSON.parse(await readFile('config/profiles.json', 'utf8'));
  const failures = [], results = [];
  for (const profile of Object.keys(profiles)) {
    for (const variant of variants) {
      try {
        const result = await page.evaluate(async ({ profile, variant, testWebGpu, scope }) => {
          const run = async ({ origin, base, variant, profile, testWebGpu, scope }) => {
            const { assertModuleSurface, assertPublicGguf, assertPublicImageApi } = await import(origin + '/smoke/core-contract.mjs');
            const { runModelIoProbes } = await import(origin + '/smoke/model-io-probes.mjs');
            const { attachCore, createAbiCaller, schema, mountReadOnlyFile } = await import(origin + '/host/index.mjs');
            const create = (await import(base + 'core.mjs')).default;
            const response = await fetch(base + 'core.wasm');
            if (!response.ok) {
              throw Error('Missing Wasm');
            }
            const module = await create({
              wasmBinary: new Uint8Array(await response.arrayBuffer()),
              locateFile(name) {
                if (name !== 'core.wasm') {
                  throw Error('Unexpected side file');
                }
                return base + name;
              },
            });
            assertModuleSurface({ module });
            const suspension = profile.endsWith('asyncify') ? 'asyncify' : 'jspi';
            const core = attachCore(module, schema, { suspension });
            const { callSync } = createAbiCaller({ module, schema, suspension, gate: undefined });
            if (core.pointerBytes !== (profile.includes('wasm64') ? 8 : 4)) {
              throw Error('Wrong address width');
            }
            await assertPublicImageApi({ core, callSync });
            // Explicit public queries; do not assume a particular adapter or memory size.
            await assertPublicGguf({ core });
            const deviceTextSize = await core.api.sd_list_devices(0n, 0n);
            const deviceText = core.alloc(deviceTextSize + 1n);
            try {
              if (await core.api.sd_list_devices(deviceText, deviceTextSize + 1n) !== deviceTextSize) {
                throw Error('Device enumeration changed unexpectedly');
              }
              core.readUtf8(deviceText);
            } finally {
              core.free(deviceText);
            }
            const deviceCount = await core.api.ggml_backend_dev_count();
            if (deviceCount > 0n) {
              const device = await core.api.ggml_backend_dev_get(0n);
              const properties = core.allocRecord('ggml_backend_dev_props');
              try {
                await core.api.ggml_backend_dev_get_props(device, properties);
                if (!core.readUtf8(core.getField('ggml_backend_dev_props', properties, 'name'))) {
                  throw Error('Device properties have no name');
                }
              } finally {
                core.free(properties);
              }
            }
            const { reads, modelIoReads } = runModelIoProbes({ core, mountReadOnlyFile, native: variant === 'test' });
            if (typeof core.api.sd_set_graph_diagnostics !== 'function') {
              throw Error('Graph diagnostics API missing');
            }
            const logs = [];
            const log = core.addCallback('sd_log_cb_t', (level, text, data) => {
              logs.push([level, core.readUtf8(text), data]);
            });
            try {
              await core.api.sd_set_log_callback(log, 17n, 0);
              if (variant === 'test') {
                module._sdc_test_callbacks();
                if (!logs.at(-1)[1].includes('native callback probe') || logs.at(-1)[2] !== 17n) {
                  throw Error('Native log callback ABI mismatch');
                }
                if (logs.some(entry => entry[1].includes('graph-stage-v1 '))) {
                  throw Error('Graph diagnostics enabled by default');
                }
                const stages = () => logs.filter(entry => entry[1].includes('graph-stage-v1 ')).map(entry => entry[1].match(/event=(\w+)/)?.[1]);
                try {
                  // Re-enabling starts a fresh window, even without an intervening disable.
                  for (let attempt = 0; attempt < 2; attempt++) {
                    await core.api.sd_set_graph_diagnostics(1);
                    module._sdc_test_callbacks();
                  }
                  if (JSON.stringify(stages()) !== JSON.stringify(['begin', 'end', 'begin', 'failed', 'begin', 'end', 'begin', 'failed'])) {
                    throw Error('Graph diagnostic gate/order mismatch');
                  }
                } finally {
                  await core.api.sd_set_graph_diagnostics(0);
                }
                const beforeDisabled = stages().length;
                module._sdc_test_callbacks();
                if (stages().length !== beforeDisabled) {
                  throw Error('Disabled graph diagnostics still emitted');
                }
              } else if (module._sdc_test_callbacks !== undefined || module._sdc_test_gguf_offset !== undefined ||
                  module._sdc_test_gguf_value !== undefined || module._sdc_test_safetensors_offset !== undefined ||
                  module._sdc_test_safetensors_value !== undefined || module._sdc_test_model_tensor_count !== undefined ||
                  module._sdc_test_gguf_shape !== undefined || module._sdc_test_gguf_original_shape_values !== undefined ||
                  module._sdc_test_qwen_timestep !== undefined || module._sdc_test_bf16_weights !== undefined ||
                  module._sdc_test_graph_walk !== undefined || module._sdc_test_conv3d_bias !== undefined ||
                  module._sdc_test_webgpu_performance !== undefined) {
                throw Error('Test probe leaked');
              }
              await core.api.sd_set_log_callback(0n, 0n, 0);
              const count = logs.length;
              if (variant === 'test') {
                module._sdc_test_callbacks();
              }
              if (count !== logs.length) {
                throw Error('Callback unregistration failed');
              }
            } finally {
              await core.api.sd_set_log_callback(0n, 0n, 0);
              core.removeCallback(log);
            }
            let arithmetic = { timestep: [], bf16Weights: [], graphWalk: undefined, conv3dBias: undefined, webgpuPerformance: undefined };
            if (variant === 'test') {
              const { runArithmeticProbes } = await import(origin + '/smoke/arithmetic-probes.mjs');
              arithmetic = await runArithmeticProbes({ module, core, backendNames: testWebGpu ? ['CPU', 'WebGPU'] : ['CPU'] });
            }
            return { passed: true, reads, modelIoReads, ...arithmetic, scope };
          };
          const source = `const run = ${run.toString()}; onmessage = async ({ data }) => { try { postMessage({ result: await run(data) }); } catch (error) { postMessage({ error: String(error.stack || error) }); } };`;
          const url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
          const worker = new Worker(url, { type: 'module' });
          let timer;
          try {
            return await new Promise((resolve, reject) => {
              timer = setTimeout(() => reject(Error(`Worker smoke timed out: ${profile}/${variant}`)), 120000);
              worker.onerror = event => reject(Error(event.message));
              worker.onmessage = ({ data }) => data.error ? reject(Error(data.error)) : resolve({ profile, variant, ...data.result });
              worker.postMessage({ origin: location.origin, base: `${location.origin}/profiles/${profile}/${variant}/`, variant, profile, testWebGpu, scope });
            });
          } finally {
            clearTimeout(timer);
            worker.terminate();
            URL.revokeObjectURL(url);
          }
        }, { profile, variant, testWebGpu, scope: imageSmokeScope({ variant, testWebGpu }) });
        console.log(JSON.stringify(result, null, 2));
        results.push(result);
        // The pipeline wrapper finalizes its tested package snapshot, not build/.
        // Preserve the standalone recorder behavior outside that explicit mode.
        if (!resultFile && phase !== 'regression') {
          const file = path.resolve('build', profile, variant, 'provenance.json');
          const provenance = JSON.parse(await readFile(file, 'utf8'));
          provenance.validation.browserSmoke = true;
          provenance.validation.browserSmokeScope = result.scope;
          await writeFile(file, JSON.stringify(provenance, null, 2) + '\n');
        }
      } catch (error) {
        const failure = { profile, variant, passed: false, error: String(error.stack || error) };
        failures.push(failure);
        console.error(JSON.stringify(failure, null, 2));
      }
    }
  }
  if (failures.length) {
    throw new Error(`${failures.length} image browser smoke configuration(s) failed; see per-profile diagnostics`);
  }
  return results;
}

// Serve the original modules so the Worker resolves their relative imports
// exactly as Node does, including both sparse file fixtures.
const helpers = ['core-contract.mjs', 'model-io-probes.mjs', 'gguf-fixture.mjs', 'model-io-fixtures.mjs'];
if (variants.includes('test')) {
  helpers.push('arithmetic-probes.mjs');
}
const files = new Map(helpers.map(name => ['/smoke/' + name, fileURLToPath(new URL(name, import.meta.url))]));
const results = await withBrowserPackage({ packageRoot, files, run: smoke });
if (resultFile) {
  await writeBrowserResults({ file: resultFile, results });
}
