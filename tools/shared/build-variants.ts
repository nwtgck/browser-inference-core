import { constants, copyFile, mkdir, rename } from 'node:fs/promises';
import { join } from 'node:path';
import { READ_ENV_BIC_METRICS_MODE } from '#tools/shared/node-env';

export type PairedBuild = { kind: 'paired'; browser: string; test: string };
export type WorkspaceSelection = { profile: string; variant: string; kind: 'native' | 'wasm'; fresh?: boolean; ciWorkspace?: boolean };

/** Isolated CI jobs can use repeatable paths in compiler arguments and line markers. */
export function buildWorkspace({ outputRoot, selection }: { outputRoot: string; selection: WorkspaceSelection }) {
  if (selection.ciWorkspace) {
    if (selection.kind !== 'wasm' || !selection.fresh) {
      throw new Error('--ci-workspace requires --fresh and --kind wasm');
    }
    const root = join(outputRoot, 'ci-workspace');
    return { buildRoot: join(root, 'build'), snapshotRoot: join(root, 'source-inputs') };
  }
  const suffix = [selection.kind, selection.profile, selection.variant];
  return { buildRoot: join(outputRoot, 'build', ...suffix), snapshotRoot: join(outputRoot, 'source-inputs', ...suffix) };
}

/** Validate the mode before creating or cleaning the profile's workspace. */
export function firstBuildVariant({ selection }: { selection: { variant: string; kind: 'native' | 'wasm'; fresh: boolean; configureOnly?: boolean } }): string {
  if (selection.variant !== 'both') {
    return selection.variant;
  }
  if (selection.kind !== 'wasm' || !selection.fresh || selection.configureOnly) {
    throw new Error('Building both variants requires a fresh, complete Wasm build');
  }
  return 'browser';
}

/**
 * Each invocation configures CMake, builds, verifies inputs and finishes staging.
 * Retain the Ninja graph and objects only within this fresh runtime/profile build.
 * Move variant outputs aside so even identical link commands must produce their
 * own runtime, ABI declarations and provenance.
 */
export async function buildVariants<T>({ buildRoot, variant, build }: {
  buildRoot: string; variant: string; build: ({ variant }: { variant: string }) => Promise<T>;
}): Promise<T | PairedBuild> {
  if (variant !== 'both') {
    return build({ variant });
  }
  const outputs = { kind: 'paired', browser: join(buildRoot, 'variants/browser'), test: join(buildRoot, 'variants/test') } as const;
  for (const name of ['browser', 'test'] as const) {
    await build({ variant: name });
    await mkdir(outputs[name], { recursive: true });
    if (name === 'browser' && READ_ENV_BIC_METRICS_MODE() === 'basic') {
      // Ninja appends rows but resets its clock on the next invocation.
      // Keep its live log intact so the second build can still check command hashes.
      try {
        await copyFile(join(buildRoot, '.ninja_log'), join(outputs.browser, '.ninja_log'), constants.COPYFILE_EXCL);
      } catch { /* Missing telemetry must not change the build result. */ }
    }
    for (const member of ['runtime', 'generated', 'target-sources', 'compile_commands.json', 'provenance.json']) {
      await rename(join(buildRoot, member), join(outputs[name], member));
    }
  }
  return outputs;
}
