#!/usr/bin/env npx tsx

// Update existing corpus entries — re-search, fetch new sources, re-condense.
// Usage: npm run update -- diffusion-models
//        npm run update -- --stale 90

import { execSync } from 'child_process';
import { join } from 'path';
import { readAllCorpus } from './lib/corpus.js';
import { readSources } from './lib/sources.js';

const CORPUS_DIR = join(import.meta.dirname, '..', 'corpus');
const arg = process.argv[2];

if (!arg) {
  console.error('Usage: npm run update -- <topic-slug>');
  console.error('       npm run update -- --stale <days>');
  process.exit(1);
}

function run(cmd: string) {
  execSync(cmd, { stdio: 'inherit' });
}

if (arg === '--stale') {
  const days = parseInt(process.argv[3] || '90');
  const threshold = new Date();
  threshold.setDate(threshold.getDate() - days);

  const corpus = readAllCorpus(CORPUS_DIR);
  const stale = corpus.filter(c => {
    if (!c.updated) return true;
    return new Date(c.updated) < threshold;
  });

  if (stale.length === 0) {
    console.log(`No entries older than ${days} days.`);
    process.exit(0);
  }

  console.log(`Found ${stale.length} stale entries (>${days} days):\n`);
  for (const c of stale) {
    console.log(`  • ${c.title} (${c.id}) — ${c.updated || 'never updated'}`);
  }
  console.log('\nTo update each one, run:');
  for (const c of stale) {
    console.log(`  npm run update -- ${c.id}`);
  }
} else {
  const slug = arg;
  const existing = readSources(slug);

  if (!existing) {
    console.log(`No existing sources for "${slug}" — running search first.\n`);
    run(`npx tsx ${join(import.meta.dirname, 'search.ts')} "${slug}"`);
  } else {
    console.log(`Re-searching for "${slug}" to find new sources...\n`);
    run(`npx tsx ${join(import.meta.dirname, 'search.ts')} "${slug}"`);
  }

  console.log(`\nCondensing updated sources...\n`);
  run(`npx tsx ${join(import.meta.dirname, 'fetch-and-condense.ts')} "${slug}"`);
}
