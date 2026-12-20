import { relative } from 'node:path';
import type { TestEvent } from 'node:test/reporters';

// Preserve TAP on stdout. Only source locations and durations belong in the archive.
export default async function* durations(source: AsyncIterable<TestEvent>): AsyncGenerator<string> {
  for await (const event of source) {
    if (event.type !== 'test:pass' && event.type !== 'test:fail') {
      continue;
    }
    const { file, line, nesting, details, skip, todo, testNumber } = event.data;
    const path = file ? relative(process.cwd(), file) : '';
    yield JSON.stringify({
      file: /^(?:build\/tooling\/)?(?:\.github\/tests|tests)\/[\w./-]+\.test\.[cm]?js$/u.test(path) ? path : undefined,
      line,
      nesting,
      testNumber,
      durationMs: details.duration_ms,
      failed: event.type === 'test:fail',
      skipped: skip !== undefined && skip !== false,
      todo: todo !== undefined && todo !== false,
    }) + '\n';
  }
}
