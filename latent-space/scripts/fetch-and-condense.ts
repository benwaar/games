#!/usr/bin/env npx tsx

// Fetch sources for a topic, condense into a corpus entry via LLM.
// Usage: npm run condense -- diffusion-models

import { readFileSync, writeFileSync, existsSync } from 'fs';
import { join } from 'path';
import { readSources } from './lib/sources.js';
import { fetchAndClean, truncate } from './lib/fetch.js';
import { readAllCorpus } from './lib/corpus.js';
import { condense } from './lib/llm.js';

const CORPUS_DIR = join(import.meta.dirname, '..', 'corpus');

const slug = process.argv[2];
if (!slug) {
  console.error('Usage: npm run condense -- <topic-slug>');
  process.exit(1);
}

const sourceFile = readSources(slug);
if (!sourceFile) {
  console.error(`No sources found for "${slug}" — run search first.`);
  process.exit(1);
}

console.log(`Fetching ${sourceFile.sources.length} sources for "${slug}"...\n`);

const fetched: { url: string; title: string; content: string }[] = [];
for (const src of sourceFile.sources) {
  process.stdout.write(`  • ${src.title}... `);
  const content = fetchAndClean(src.url);
  if (content) {
    fetched.push({ url: src.url, title: src.title, content: truncate(content) });
    console.log(`${content.length} chars`);
  } else {
    console.log('failed');
  }
}

if (fetched.length === 0) {
  console.error('\nNo content fetched. Check URLs or network.');
  process.exit(1);
}

const existing = readAllCorpus(CORPUS_DIR);
const existingIds = existing.map(e => `${e.id}: ${e.title}`).join(', ');

const isTimeline = slug.match(/^\d{4}-/);
const entryType = isTimeline ? 'timeline' : 'concept';

const systemPrompt = `You are a technical writer building a knowledge corpus about AI and machine learning.

Write a corpus entry in markdown with YAML frontmatter. The entry should:
- Distill the key ideas from multiple sources into a clear, standalone explanation
- Be concise but complete — aim for 200-400 words in the body
- Use simple language, short sentences, bullet points where helpful
- Cross-reference related concepts from the existing corpus

Existing corpus IDs: ${existingIds || 'none yet'}

Output format for a ${entryType} entry:
---
id: ${slug}
title: <clear title>
date: <YYYY-MM when the concept emerged or became prominent>
tags: [<2-5 relevant tags>]
${entryType === 'concept' ? 'requires: [<prerequisite concept IDs from existing corpus>]\nstatus: gap' : 'relates: [<related concept IDs from existing corpus>]'}
summary: <one-line summary>
---

<markdown body>

## Sources

<list each source URL used>

Output ONLY the markdown file content, nothing else.`;

const userContent = fetched.map((f, i) =>
  `### Source ${i + 1}: ${f.title}\nURL: ${f.url}\n\n${f.content}`
).join('\n\n---\n\n');

console.log(`\nCondensing via LLM (${fetched.length} sources)...`);

const result = condense(systemPrompt, userContent);

const targetDir = isTimeline ? 'timeline' : 'concepts';
const targetPath = join(CORPUS_DIR, targetDir, `${slug}.md`);

const existingPath = existsSync(targetPath);
writeFileSync(targetPath, result + '\n');

console.log(`\n${existingPath ? 'Updated' : 'Created'}: ${targetPath}`);
console.log('Run `npm run build` to regenerate graph.json');
