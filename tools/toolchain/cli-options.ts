import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import type { Options } from 'yargs';
import type { RuntimeName } from '#dto/shared';

export const requiredString = {
  type: 'string',
  demandOption: true,
  requiresArg: true,
  coerce: (value: unknown) => {
    if (typeof value !== 'string' || value.length === 0) {
      throw new Error('Expected one nonempty string option value');
    }
    return value;
  },
} as const satisfies Options;

export const buildVariantDescription = 'Select browser, test, or both. Building both requires --fresh and --kind wasm.';

/** Identical cache options for the aggregate and independently selected runtime CLIs. */
export const cachePlanOptions = {
  'wasm-result': { type: 'boolean', default: false, description: 'Include the committed inputs for the CI Wasm result cache' },
  'checkout-root': requiredString,
  'work-root': requiredString,
  profile: requiredString,
  variant: { ...requiredString, description: 'Select browser, test, or both for a shared build of the pair' },
  'source-commit': requiredString,
  'ccache-version': { ...requiredString, description: 'Version or executable identity of the ccache wrapper' },
  environment: { ...requiredString, description: 'Fingerprint of the host environment used to compile Wasm and its sysroot' },
  os: requiredString,
  arch: requiredString,
  output: requiredString,
} as const;

/** A paired build has its own partition and depends on both validated variants. */
export function selectCacheConfiguration<Configuration, Profile extends object, Variant extends object>({ configuration, select, profile, variant }: {
  configuration: Configuration;
  select: ({ configuration, profile, variant }: { configuration: Configuration; profile: string; variant: string }) => { profile: Profile; variant: Variant };
  profile: string;
  variant: string;
}) {
  if (variant !== 'both') {
    return select({ configuration, profile, variant });
  }
  const browser = select({ configuration, profile, variant: 'browser' });
  const test = select({ configuration, profile, variant: 'test' });
  return { profile: browser.profile, variant: { browser: browser.variant, test: test.variant } };
}

/** The caller selects and validates its own runtime configuration first. */
export async function runCachePlan({ runtime, checkoutRoot, workRoot, profile, variant, profileConfiguration, variantConfiguration, sourceCommit, ccacheVersion, environment, os, arch, wasmResult }: {
  wasmResult?: boolean;
  runtime: RuntimeName; checkoutRoot: string; workRoot: string; profile: string; variant: string;
  profileConfiguration: object; variantConfiguration: object; sourceCommit: string; ccacheVersion: string;
  environment: string; os: string; arch: string;
}) {
  const selectedCheckout = resolve(checkoutRoot);
  const workspace = resolve(workRoot);
  const [{ loadToolchainConfiguration }, { cachePlan, configureCache }] = await Promise.all([
    import('#tools/toolchain/config'), import('#tools/toolchain/cache'),
  ]);
  const toolchain = await loadToolchainConfiguration({ checkoutRoot: selectedCheckout });
  const plan = cachePlan({
    runtime,
    profile,
    variant,
    profileConfiguration,
    variantConfiguration,
    sourceCommit,
    toolchain,
    ccacheVersion,
    platform: { os, arch, environment },
    workspace,
  });
  const wasmKey = wasmResult ? await (await import('#tools/source/wasm-key')).wasmSourceKey({
    checkoutRoot: selectedCheckout,
    sourceCommit,
    runtime,
    profile,
    variant,
    profileConfiguration,
    variantConfiguration,
    environment: plan.identity,
  }) : undefined;
  return { ...plan, ...(wasmKey === undefined ? {} : { wasmKey }), environment: await configureCache({ workRoot: workspace, plan }) };
}

export async function writeCachePlan({ value, output }: { value: Awaited<ReturnType<typeof runCachePlan>>; output: string }): Promise<void> {
  const target = resolve(output);
  const text = `${JSON.stringify(value, undefined, 2)}\n`;
  await mkdir(dirname(target), { recursive: true });
  await writeFile(target, text);
  process.stdout.write(text);
}
