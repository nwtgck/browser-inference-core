import { rename, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { JSON_SCHEMA, load } from 'js-yaml';
import { decodeArtifactIntegrity, decodeRootManifest, type RuntimeName, type WasmResult } from '#dto/shared';
import { decodeLlamaProvenance } from '#dto/llama-cpp';
import { decodeStableDiffusionProvenance } from '#dto/stable-diffusion-cpp';
import { decodeSpeechProvenance } from '#dto/speech-cpp';
import { bytesIdentity, copyBoundTree, copyRegularTree, packageFiles, readMetadataBytes } from '#tools/package/files';
import { checkTreeFingerprint } from '#tools/package/integrity';
import { noticeProfiles } from '#tools/shared/contracts';
import { optionalStat, treeIdentity } from '#tools/shared/files';
import { parseJson } from '#tools/shared/json';
import { withOutputDirectories } from '#tools/shared/output';
import { temporaryDirectory } from '#tools/shared/temporary-directory';

type Selection = { runtime: RuntimeName; profile: string; variant: string; key: string; sourceCommit: string; identity: string };

function variants({ selection }: { selection: Selection }) {
  if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/u.test(selection.profile) || !/^[a-f0-9]{64}$/u.test(selection.key) ||
      !/^[a-f0-9]{40}$/u.test(selection.sourceCommit) || !/^[a-f0-9]{32}$/u.test(selection.identity)) {
    throw new Error('Invalid Wasm build selection');
  }
  switch (selection.variant) {
  case 'both': return ['browser', 'test'];
  case 'browser':
  case 'test': return [selection.variant];
  default: throw new Error('Invalid Wasm build variant');
  }
}

/** The online step verifies the signer and passes the SHA-256 of those exact bytes. */
function authorizedResult({ document, verifiedDigest, repository, selection }: {
  document: Buffer; verifiedDigest: string; repository: string; selection: Selection;
}): WasmResult {
  if (bytesIdentity({ data: document }).sha256 !== verifiedDigest) {
    throw new Error('Attested Wasm cache record changed');
  }
  const envelope = decodeArtifactIntegrity({ input: load(new TextDecoder('utf-8', { fatal: true }).decode(document), { schema: JSON_SCHEMA }) });
  const bytes = Buffer.from(envelope.manifest.contents);
  if (envelope.source.repository !== 'https://github.com/' + repository ||
      envelope.manifest.size !== bytes.length || bytesIdentity({ data: bytes }).sha256 !== envelope.manifest.sha256) {
    throw new Error('Unexpected Wasm result inventory');
  }
  checkTreeFingerprint({ fingerprint: envelope.source.tree_fingerprint });
  const manifest = parseJson({ text: envelope.manifest.contents, decode: decodeRootManifest });
  const candidates = manifest.wasmResults?.filter(entry => entry.key === selection.key);
  const result = candidates?.[0];
  if (manifest.sourceCommit !== envelope.source.commit || !result || candidates?.length !== 1 ||
      result.runtime !== selection.runtime || result.profile !== selection.profile || result.variant !== selection.variant ||
      !/^[a-f0-9]{40}$/u.test(result.builtFrom) || !/^[a-f0-9]{64}$/u.test(result.sha256)) {
    throw new Error('No matching attested Wasm result');
  }
  return result;
}

function decodeBuild({ input, runtime }: { input: unknown; runtime: RuntimeName }) {
  switch (runtime) {
  case 'llama-cpp': return decodeLlamaProvenance({ input });
  case 'stable-diffusion-cpp': return decodeStableDiffusionProvenance({ input });
  case 'speech-cpp': return decodeSpeechProvenance({ input });
  }
}

// Preserve the original build commit separately from the selected source.
// Publication still verifies every snapshot, preparation and compilation input.
async function bindSelection({ profileRoot, selection, result, verifiedAgainst }: {
  profileRoot: string; selection: Selection; result: WasmResult; verifiedAgainst: string | undefined;
}): Promise<void> {
  for (const variant of variants({ selection })) {
    const path = join(profileRoot, variant, 'provenance.json');
    const provenance = parseJson({
      text: (await readMetadataBytes({ path })).toString('utf8'),
      decode: ({ input }) => decodeBuild({ input, runtime: selection.runtime }),
    });
    const source = provenance.sourceInputs;
    if (provenance.runtime !== selection.runtime || provenance.profile !== selection.profile || provenance.variant !== variant ||
        provenance.sourceDirty || source.mode !== 'release' || !source.publishable ||
        provenance.sourceCommit !== result.builtFrom || source.sourceCommit !== result.builtFrom ||
        provenance.buildCache.identity !== selection.identity || provenance.buildCache.wasmResult !== undefined) {
      throw new Error('Wrong source or compiler for Wasm result');
    }
    const bound = {
      ...provenance,
      sourceCommit: selection.sourceCommit,
      sourceInputs: { ...source, sourceCommit: selection.sourceCommit },
      buildCache: { ...provenance.buildCache, wasmResult: result, verifiedAgainst },
    };
    await writeFile(path, JSON.stringify(bound, undefined, 2) + '\n');
  }
}

async function inventory({ root }: { root: string }) {
  const files = await packageFiles({ root, exclude: [] });
  const sha256 = treeIdentity({ files: Object.fromEntries(files) }).sha256;
  return { files, sha256 };
}

/** Archive original immutable staging files before binding them to a publication. */
export async function saveWasmResult({ output, cache, selection }: {
  output: string; cache: string; selection: Selection;
}): Promise<WasmResult> {
  const names = variants({ selection });
  const profileRoot = join(output, 'stage', selection.profile);
  const first = names[0];
  if (!first) {
    throw new Error('Missing Wasm variant');
  }
  const { buildCache } = parseJson({
    text: (await readMetadataBytes({ path: join(profileRoot, first, 'provenance.json') })).toString('utf8'),
    decode: ({ input }) => decodeBuild({ input, runtime: selection.runtime }),
  });
  // A partial hit already has a bound receipt. Never overwrite its original
  // cache bytes with the rebound provenance of the new publication.
  if (buildCache.verifiedAgainst && buildCache.wasmResult?.key === selection.key) {
    if ((await inventory({ root: cache })).sha256 !== buildCache.wasmResult.sha256) {
      throw new Error('Restored Wasm cache changed before saving');
    }
    return buildCache.wasmResult;
  }
  // Install the receipt and the raw cache together. If recording fails, an
  // ordinary upload must still see both original, unmodified variants.
  return withOutputDirectories({
    destinations: [cache, profileRoot],
    replace: true,
    prepare: async ({ paths: [target, stage] }) => {
      if (!target || !stage) {
        throw new Error('Missing Wasm result cache path');
      }
      const raw = join(target, 'stage', selection.profile);
      await copyRegularTree({ source: profileRoot, destination: raw });
      const notices = join(output, 'toolchain-licenses');
      if (selection.profile === noticeProfiles[selection.runtime] && names.includes('browser') && await optionalStat({ path: notices })) {
        await copyRegularTree({ source: notices, destination: join(target, 'toolchain-licenses') });
      }
      const { sha256 } = await inventory({ root: target });
      const { runtime, profile, variant, key, sourceCommit } = selection;
      const result: WasmResult = { runtime, profile, variant, key, sha256, builtFrom: sourceCommit };
      await copyRegularTree({ source: raw, destination: stage });
      await bindSelection({ profileRoot: stage, selection, result, verifiedAgainst: undefined });
      return result;
    },
  });
}

/** Reject bad cache data before installing anything in the clean CI output directory. */
export async function restoreWasmResult({ output, cache, selection, repository, document, verifiedDigest }: {
  output: string; cache: string; selection: Selection; repository: string; document: Buffer; verifiedDigest: string;
}): Promise<void> {
  variants({ selection });
  const result = authorizedResult({ selection, repository, document, verifiedDigest });
  const { files, sha256 } = await inventory({ root: cache });
  if (sha256 !== result.sha256) {
    throw new Error('Wasm result does not match attested file identities');
  }
  const notices = [...files.keys()].some(path => path.startsWith('toolchain-licenses/'));
  await withOutputDirectories({
    destinations: [join(output, 'stage', selection.profile), ...(notices ? [join(output, 'toolchain-licenses')] : [])],
    replace: false,
    prepare: async ({ paths: [target, licenses] }) => {
      if (!target) {
        throw new Error('Missing Wasm build output');
      }
      await using scratch = await temporaryDirectory({ prefix: join(output, 'verified-') });
      await copyBoundTree({ source: cache, destination: scratch.root, files });
      const profileRoot = join(scratch.root, 'stage', selection.profile);
      await bindSelection({ profileRoot, selection, result, verifiedAgainst: verifiedDigest });
      await rename(profileRoot, target);
      if (licenses) {
        await rename(join(scratch.root, 'toolchain-licenses'), licenses);
      }
    },
  });
}
