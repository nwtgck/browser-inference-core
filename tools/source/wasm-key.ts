import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { JSON_SCHEMA, load } from 'js-yaml';
import type { RuntimeName } from '#dto/shared';
import { runtimeNames } from '#tools/shared/contracts';
import { gitRead } from './capture.js';

function mapping(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

// The compile matrix schedules builds. Its two scalar inputs are already part
// of each key. Preserve unknown matrix fields and every other workflow setting.
function workflowInputs({ text }: { text: string }): unknown {
  const workflow: unknown = load(text, { schema: JSON_SCHEMA });
  if (!mapping(workflow) || !mapping(workflow.jobs)) {
    throw new Error('Missing build workflow jobs');
  }
  const jobs = { ...workflow.jobs };
  for (const name of runtimeNames) {
    const id = `${name}-compile`;
    const job = jobs[id];
    if (!mapping(job) || !mapping(job.strategy) || !mapping(job.strategy.matrix)) {
      continue;
    }
    const matrix = job.strategy.matrix;
    if (Object.keys(matrix).length === 1 && Array.isArray(matrix.include) &&
        matrix.include.every((row: unknown) => mapping(row) && Object.keys(row).length === 2 && typeof row.profile === 'string' && typeof row.variant === 'string')) {
      // Copy the path so aliases used elsewhere in the workflow stay intact.
      jobs[id] = { ...job, strategy: { ...job.strategy, matrix: { include: [] } } };
    }
  }
  return { ...workflow, jobs };
}

/** Identify the committed inputs to one Wasm build, independently of its parent commit. */
export async function wasmSourceKey({ checkoutRoot, sourceCommit, runtime, profile, variant, profileConfiguration, variantConfiguration, environment }: {
  checkoutRoot: string; sourceCommit: string; runtime: RuntimeName; profile: string; variant: string;
  profileConfiguration: object; variantConfiguration: object; environment: string;
}): Promise<string> {
  if (!/^[a-f0-9]{40}$/u.test(sourceCommit) || (await gitRead({ sourceRoot: checkoutRoot, args: ['cat-file', '-t', sourceCommit] })).toString().trim() !== 'commit') {
    throw new Error('Expected a full Wasm source commit');
  }
  // Unknown paths, shared tools and the entire DTO tree are inputs by default.
  // Native test fixtures can be part of a runtime's compile snapshot.
  const excluded = ['docs/', '.github/tests/', 'tests/tools/', 'tools/publication/'];
  for (const other of runtimeNames) {
    if (other !== runtime) {
      excluded.push(`runtimes/${other}/`, `tests/runtimes/${other}/`, `tests/runtimes/${other.replaceAll('-', '_')}/`);
    }
  }
  const digest = createHash('sha256');
  digest.update(JSON.stringify({ version: 1, runtime, profile, variant, profileConfiguration, variantConfiguration, environment })).update('\0');
  const decoder = new TextDecoder('utf-8', { fatal: true });
  const tree = await gitRead({ sourceRoot: checkoutRoot, args: ['ls-tree', '-rz', '--full-tree', sourceCommit] });
  for (const entry of decoder.decode(tree).split('\0').filter(Boolean)) {
    const [, mode, oid, path] = /^(100644 blob|100755 blob|120000 blob|160000 commit) ([a-f0-9]{40})\t([\s\S]+)$/u.exec(entry) ?? [];
    if (!mode || !oid || !path) {
      throw new Error('Unsupported Wasm input tree entry');
    }
    if (path === 'README.md' || path === 'AGENTS.md' || excluded.some(prefix => path.startsWith(prefix))) {
      continue;
    }
    let value = oid;
    if (path === `runtimes/${runtime}/config/profiles.json` || path === '.github/workflows/build.yml') {
      const text = decoder.decode(await gitRead({ sourceRoot: checkoutRoot, args: ['cat-file', 'blob', oid] }));
      if (path === '.github/workflows/build.yml') {
        value = JSON.stringify(workflowInputs({ text }));
      } else {
        // CMake consumes variants.json in full. Only the selected profile from
        // profiles.json reaches it via the runtime's TypeScript build options.
        const profiles: unknown = JSON.parse(text);
        if (!mapping(profiles) || !Object.hasOwn(profiles, profile)) {
          throw new Error(`Missing committed Wasm profile: ${profile}`);
        }
        value = JSON.stringify(profiles[profile]);
      }
    }
    digest.update(mode).update('\0').update(path).update('\0').update(value).update('\0');
    if (path === 'runtimes/llama-cpp/vendor/llama.cpp') {
      // Both values are embedded in the binary. Shallow history and Git's
      // abbreviation policy can change them without moving the gitlink.
      const sourceRoot = join(checkoutRoot, path);
      if (mode !== '160000 commit' || !(await gitRead({ sourceRoot, args: ['rev-parse', '--show-prefix'] })).equals(Buffer.from('\n'))) {
        throw new Error('Expected the initialized llama.cpp submodule');
      }
      digest.update(await gitRead({ sourceRoot, args: ['rev-list', '--count', oid] })).update('\0');
      digest.update(await gitRead({ sourceRoot, args: ['rev-parse', '--short', oid] })).update('\0');
    }
  }
  return digest.digest('hex');
}
