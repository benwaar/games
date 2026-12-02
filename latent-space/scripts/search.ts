#!/usr/bin/env npx tsx

// Search for sources on a topic, present results, save curated selection.
// Usage: npm run search -- "diffusion models"

import { execSync } from 'child_process';
import { createInterface } from 'readline';
import { slugify, writeSources, readSources, type Source, type SourceFile } from './lib/sources.js';

const topic = process.argv[2];
if (!topic) {
  console.error('Usage: npm run search -- "topic"');
  process.exit(1);
}

const slug = slugify(topic);

interface SearchResult {
  title: string;
  url: string;
  abstract: string;
}

function search(query: string, num: number = 8): SearchResult[] {
  try {
    const raw = execSync(`ddgr --json --num ${num} "${query}"`, {
      encoding: 'utf-8',
      maxBuffer: 1024 * 1024,
    });
    return JSON.parse(raw);
  } catch {
    console.error('ddgr search failed — is ddgr installed? (brew install ddgr)');
    return [];
  }
}

function prompt(rl: ReturnType<typeof createInterface>, question: string): Promise<string> {
  return new Promise(resolve => rl.question(question, resolve));
}

async function main() {
  const existing = readSources(slug);
  if (existing) {
    console.log(`\nExisting sources for "${slug}" (${existing.sources.length} sources, searched ${existing.searched})`);
    for (const s of existing.sources) {
      console.log(`  • ${s.title} — ${s.url}`);
    }
    console.log('');
  }

  console.log(`Searching: "${topic}"...\n`);
  const results = search(topic);

  if (results.length === 0) {
    console.log('No results found.');
    process.exit(0);
  }

  for (let i = 0; i < results.length; i++) {
    const r = results[i];
    console.log(`  [${i + 1}] ${r.title}`);
    console.log(`      ${r.url}`);
    console.log(`      ${r.abstract.slice(0, 120)}`);
    console.log('');
  }

  const rl = createInterface({ input: process.stdin, output: process.stdout });

  const selection = await prompt(rl, 'Keep which? (e.g. 1,3,5 or "all" or "none"): ');

  let indices: number[];
  if (selection.trim().toLowerCase() === 'all') {
    indices = results.map((_, i) => i);
  } else if (selection.trim().toLowerCase() === 'none') {
    indices = [];
  } else {
    indices = selection.split(',').map(s => parseInt(s.trim()) - 1).filter(i => i >= 0 && i < results.length);
  }

  const sources: Source[] = indices.map(i => ({
    url: results[i].url,
    title: results[i].title,
  }));

  // Merge with existing if present
  if (existing) {
    const existingUrls = new Set(existing.sources.map(s => s.url));
    for (const s of sources) {
      if (!existingUrls.has(s.url)) existing.sources.push(s);
    }
    existing.searched = new Date().toISOString().slice(0, 10);
    const path = writeSources(existing);
    console.log(`\nUpdated: ${path} (${existing.sources.length} total sources)`);
  } else {
    const data: SourceFile = {
      topic: slug,
      searched: new Date().toISOString().slice(0, 10),
      sources,
    };
    const path = writeSources(data);
    console.log(`\nSaved: ${path} (${sources.length} sources)`);
  }

  rl.close();
}

main();
