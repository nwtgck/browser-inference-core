import { appendFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { decodeFrozenPublication, type ReportData } from '#dto/shared';
import { decodeConsumerReportEnvelope, type ConsumerReportEnvelope } from '#dto/llama-cpp';
import { runtimeNames } from '#tools/shared/contracts';
import { bytesIdentity, readMetadata, readMetadataBytes } from '#tools/package/files';
import { parseJson } from '#tools/shared/json';
import { withOutputDirectories } from '#tools/shared/output';
import { gitObjectId } from './git.js';
import { checkFrozen, type ConfirmedPublication } from './artifacts.js';
import { repositoryName, type NpmResolution } from './npm-lock.js';

export function publicationMetadata({ repository, commit, data, resolution }: { repository: string; commit: string; data: ReportData; resolution: NpmResolution }) {
  repositoryName({ value: repository });
  gitObjectId({ value: commit });
  if (resolution.specifier !== `github:${repository}#${commit}` || resolution.packageEntry.version !== data.package.version) {
    throw new Error('npm resolution differs from published package');
  }
  const raw = `https://raw.githubusercontent.com/${repository}/${commit}/`;
  return {
    schemaVersion: 2,
    runtime: { package: data.package.name, version: data.package.version, artifactCommit: commit, sourceCommit: data.sourceCommit, manifestFormatVersion: 6 },
    retrieval: { repository, artifactRawBase: raw, sourceRawBase: `https://raw.githubusercontent.com/${repository}/${data.sourceCommit}/`, install: `npm install github:${repository}#${commit}`, manifest: raw + 'manifest.json' },
    npm: resolution,
    source: data.source,
    runtimes: data.runtimes,
    consumerBoundary: 'Select each runtime, profile and Wasm instance explicitly. ABI schemas and validation scopes belong to the selected immutable package.',
  };
}

function installCommands({ specifier }: { specifier: string }): string[] {
  const packages = runtimeNames.map(runtime => `${runtime}-browser-core@${specifier}`);
  return [
    '```sh', `npm install ${specifier}`, '```', '',
    '**Install with explicit package names**', '',
    ...packages.flatMap(value => ['```sh', `npm install ${value}`, '```', '']),
    '**Install all three packages together**', '',
    '```sh', `npm install ${packages.join(' ')}`, '```', '',
  ];
}

export function renderInstallGuide({ repository, commit, sourceCommit, format }: { repository: string; commit: string; sourceCommit: string; format: 'release' | 'git' }): string {
  repositoryName({ value: repository });
  gitObjectId({ value: commit });
  gitObjectId({ value: sourceCommit });
  const git = installCommands({ specifier: `github:${repository}#${commit}` });
  const lines = [
    '# Browser inference runtime artifact', '',
    `Artifact commit: https://github.com/${repository}/commit/${commit}`, '',
    `Source commit: https://github.com/${repository}/commit/${sourceCommit}`, '',
  ];
  switch (format) {
  case 'release': {
    const tag = `s-${sourceCommit.slice(0, 12)}-a-${commit.slice(0, 12)}`;
    lines.push('## Install the prepacked npm archive', '',
      ...installCommands({ specifier: `https://github.com/${repository}/releases/download/${tag}/browser-inference-core.tgz` }),
      '<details>', '<summary>Install from Git (legacy)</summary>', '', ...git, '</details>', '');
    break;
  }
  case 'git':
    lines.push(...git);
    break;
  default: {
    const exhaustive: never = format;
    throw new Error(String(exhaustive));
  }
  }
  return lines.join('\n') + '\n';
}

function renderIntegrationDetails({ metadata }: { metadata: ReturnType<typeof publicationMetadata> }): string {
  const lines = ['| Runtime | ABI | Profiles |', '| --- | --- | --- |'];
  for (const runtime of runtimeNames) {
    const item = metadata.runtimes[runtime];
    lines.push(`| ${runtime} | ${String(item.abiVersion)} | ${Object.keys(item.profiles).join(', ')} |`);
  }
  lines.push('', 'All runtimes are independent modules. Build and smoke results do not certify real-model inference.', '', 'The root manifest binds each runtime manifest; each runtime manifest owns its payload inventory. Check the selected ABI fingerprint before calling native exports.', '', `Complete manifest: [manifest.json](${metadata.retrieval.manifest})`, '');
  for (const runtime of runtimeNames) {
    lines.push(`- [${runtime} manifest](${metadata.retrieval.artifactRawBase}${metadata.runtimes[runtime].manifest})`);
  }
  return lines.join('\n') + '\n';
}

function renderReportMarkdown({ metadata, guide }: { metadata: ReturnType<typeof publicationMetadata>; guide: string | undefined }): string {
  const { runtime: { artifactCommit, sourceCommit }, retrieval: { repository } } = metadata;
  // Only the publishing job knows whether the release asset was uploaded.
  const install = guide ?? renderInstallGuide({ repository, commit: artifactCommit, sourceCommit, format: 'git' });
  return install + renderIntegrationDetails({ metadata });
}

export function renderReport({ repository, commit, data, resolution }: { repository: string; commit: string; data: ReportData; resolution: NpmResolution }): string {
  return renderReportMarkdown({ metadata: publicationMetadata({ repository, commit, data, resolution }), guide: undefined });
}

/** Reuse the confirmed freeze result without repeating source or package validation. */
export async function writeConfirmedReport({ publication, repository, resolution, output, run, summary }: { publication: ConfirmedPublication & { guide?: string }; repository: string; resolution: NpmResolution; output: string; run: { id: number; attempt: number } | undefined; summary: string | undefined }) {
  checkFrozen({ frozen: publication.frozen });
  const result = await writeReport({ repository, commit: publication.commit, data: publication.frozen.report.data, resolution, output, run, guide: publication.guide });
  if (summary !== undefined) {
    await appendFile(summary, '## Consumer integration details\n\n' + renderIntegrationDetails({ metadata: result.metadata }));
  }
  return result;
}

function checkReportRun({ run }: { run: { id: number; attempt: number } }): void {
  if (!Number.isSafeInteger(run.id) || run.id <= 0 || !Number.isSafeInteger(run.attempt) || run.attempt <= 0) {
    throw new Error('Report requires positive workflow run and attempt identities');
  }
}

async function writeReportEnvelope({ directory, repository, commit, sourceCommit, run, markdown, frozenSha256 }: { directory: string; repository: string; commit: string; sourceCommit: string; run: { id: number; attempt: number }; markdown: string; frozenSha256: string | undefined }): Promise<void> {
  checkReportRun({ run });
  const envelope: ConsumerReportEnvelope = { schemaVersion: 1, repository, sourceCommit, artifactCommit: commit, runId: run.id, runAttempt: run.attempt, markdownSha256: bytesIdentity({ data: Buffer.from(markdown) }).sha256, frozenSha256 };
  await writeFile(join(directory, 'report.json'), JSON.stringify(envelope, undefined, 2) + '\n');
  await writeFile(join(directory, 'consumer-update.md'), markdown);
}

export async function writeConfirmedGuide({ publication, repository, output, run, format }: { publication: ConfirmedPublication; repository: string; output: string; run: { id: number; attempt: number }; format: 'release' | 'git' }): Promise<void> {
  checkFrozen({ frozen: publication.frozen });
  const { commit, frozen: { sourceCommit } } = publication;
  const markdown = renderInstallGuide({ repository, commit, sourceCommit, format });
  const receipt = Buffer.from(JSON.stringify(publication.frozen, undefined, 2) + '\n');
  await withOutputDirectories({
    destinations: [output],
    replace: true,
    prepare: async ({ paths: [directory] }) => {
      if (!directory) {
        throw new Error('Missing publication guide output');
      }
      await writeReportEnvelope({ directory, repository, commit, sourceCommit, run, markdown, frozenSha256: bytesIdentity({ data: receipt }).sha256 });
      await writeFile(join(directory, 'frozen.json'), receipt, { mode: 0o600 });
    },
  });
}

/** The guide comes from the publish job that confirmed the artifact commit. */
export async function readConfirmedGuide({ directory, repository, commit, sourceCommit, run }: { directory: string; repository: string; commit: string; sourceCommit: string; run: { id: number; attempt: number } }): Promise<ConfirmedPublication & { guide: string }> {
  repositoryName({ value: repository });
  gitObjectId({ value: commit });
  gitObjectId({ value: sourceCommit });
  checkReportRun({ run });
  const envelope = await readMetadata({ path: join(directory, 'report.json'), decode: decodeConsumerReportEnvelope });
  if (envelope.repository !== repository || envelope.artifactCommit !== commit || envelope.sourceCommit !== sourceCommit || envelope.runId !== run.id || envelope.runAttempt !== run.attempt) {
    throw new Error('Publication guide identity does not match the confirmed workflow publication');
  }
  const markdown = await readMetadataBytes({ path: join(directory, 'consumer-update.md') });
  if (bytesIdentity({ data: markdown }).sha256 !== envelope.markdownSha256) {
    throw new Error('Publication guide Markdown digest mismatch');
  }
  const receipt = await readMetadataBytes({ path: join(directory, 'frozen.json') });
  if (bytesIdentity({ data: receipt }).sha256 !== envelope.frozenSha256) {
    throw new Error('Publication guide frozen receipt digest mismatch');
  }
  const frozen = parseJson({ text: receipt.toString('utf8'), decode: decodeFrozenPublication });
  if (frozen.sourceCommit !== sourceCommit) {
    throw new Error('Publication guide frozen source differs from the selected source');
  }
  checkFrozen({ frozen });
  return { commit, frozen, guide: markdown.toString('utf8') };
}

export async function writeReport({ repository, commit, data, resolution, output, run, guide }: { repository: string; commit: string; data: ReportData; resolution: NpmResolution; output: string; run: { id: number; attempt: number } | undefined; guide: string | undefined }) {
  const metadata = publicationMetadata({ repository, commit, data, resolution });
  const markdown = renderReportMarkdown({ metadata, guide });
  return withOutputDirectories({
    destinations: [output],
    replace: true,
    prepare: async ({ paths }) => {
      const directory = paths[0];
      if (!directory) {
        throw new Error('Missing report output');
      }
      await writeFile(join(directory, 'metadata.json'), JSON.stringify(metadata, undefined, 2) + '\n');
      await writeFile(join(directory, 'report.md'), markdown);
      await writeFile(join(directory, 'package-lock-entry.json'), JSON.stringify(resolution, undefined, 2) + '\n');
      if (run !== undefined) {
        await writeReportEnvelope({ directory, repository, commit, sourceCommit: data.sourceCommit, run, markdown, frozenSha256: undefined });
        // JSON is valid YAML and preserves the complete typed download metadata.
        await writeFile(join(directory, 'consumer-update.yaml'), JSON.stringify(metadata, undefined, 2) + '\n');
      }
      return { metadata, markdown };
    },
  });
}
