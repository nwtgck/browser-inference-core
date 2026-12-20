import { createHash } from 'node:crypto';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import type { Options } from 'yargs';
import type { RuntimeName } from '#dto/shared';
import { noticeProfiles } from '#tools/shared/contracts';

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

/** A matrix row can use one compiler cache for several independently attested results. */
export async function planRuntimeProfiles<Configuration>({ runtime, configuration, select, options }: {
  runtime: RuntimeName;
  configuration: Configuration;
  select: ({ configuration, profile, variant }: { configuration: Configuration; profile: string; variant: string }) => { profile: object; variant: object };
  options: {
    profile: string; variant: string; 'checkout-root': string; 'work-root': string; 'source-commit': string;
    'ccache-version': string; environment: string; os: string; arch: string; 'wasm-result': boolean;
  };
}) {
  const profiles = options.profile.split('+');
  if (new Set(profiles).size !== profiles.length || (profiles.length > 1 && !options['wasm-result'])) {
    throw new Error('Expected distinct profiles in a Wasm CI build');
  }
  const plans = [];
  for (const profile of profiles) {
    const selected = selectCacheConfiguration({ configuration, select, profile, variant: options.variant });
    const plan = await runCachePlan({
      runtime,
      checkoutRoot: options['checkout-root'],
      workRoot: options['work-root'],
      profile,
      variant: options.variant,
      profileConfiguration: selected.profile,
      variantConfiguration: selected.variant,
      sourceCommit: options['source-commit'],
      ccacheVersion: options['ccache-version'],
      environment: options.environment,
      os: options.os,
      arch: options.arch,
      wasmResult: options['wasm-result'],
    });
    plans.push({ profile, plan });
  }
  const first = plans[0];
  if (!first || plans.some(({ plan }) => plan.ccNamespace !== first.plan.ccNamespace)) {
    throw new Error('Group only profiles with compatible compiler settings');
  }
  if (!options['wasm-result']) {
    return first.plan;
  }
  const members = plans.map(({ profile, plan }) => ({
    profile,
    key: plan.wasmKey,
    identity: plan.identity,
    notices: profile === noticeProfiles[runtime] && options.variant !== 'test',
  }));
  // Keep the prefix stable when appending a profile. Each restored member still
  // needs its own exact, signed input key before it can be installed.
  const prefix = `bicore-result-v2-${runtime}-${first.profile}-${options.variant}-`;
  const wasmKey = createHash('sha256').update(JSON.stringify(members)).digest('hex');
  return { ...first.plan, members, wasmKey, resultPrefix: prefix, groupFallback: profiles.length > 1 ? prefix : '' };
}

export async function writeCachePlan({ value, output }: { value: Awaited<ReturnType<typeof runCachePlan>>; output: string }): Promise<void> {
  const target = resolve(output);
  const text = `${JSON.stringify(value, undefined, 2)}\n`;
  await mkdir(dirname(target), { recursive: true });
  await writeFile(target, text);
  process.stdout.write(text);
}
