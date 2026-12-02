#!/usr/bin/env npx tsx

// Gap analysis: compare corpus entries against explainers across repos.
// Usage: npm run gaps

import { join } from 'path';
import { readAllCorpus, type CorpusEntry } from './lib/corpus.js';
import { scanAllExplainers, type ExplainerEntry } from './lib/explainers.js';

const ROOT = join(import.meta.dirname, '..');
const GAMES_ROOT = join(ROOT, '..');
const MUSIC_ROOT = join(GAMES_ROOT, '..', 'music');
const CORPUS_DIR = join(ROOT, 'corpus');

const corpus = readAllCorpus(CORPUS_DIR);
const explainers = scanAllExplainers(GAMES_ROOT, MUSIC_ROOT);

const concepts = corpus.filter(e => e.type === 'concept');
const timeline = corpus.filter(e => e.type === 'timeline');

// --- Corpus gaps (status != solid) ---
const gaps = concepts.filter(c => c.status !== 'solid');

// --- Explainer coverage ---
const corpusTitles = new Set(corpus.map(c => c.title.toLowerCase()));
const corpusIds = new Set(corpus.map(c => c.id.toLowerCase()));

const explainerTopics = new Set(
  explainers.map(e => e.title.toLowerCase())
);

const withoutExplainer = concepts.filter(c =>
  !explainerTopics.has(c.title.toLowerCase()) &&
  !explainers.some(e => e.title.toLowerCase().includes(c.id.toLowerCase()))
);

const orphanExplainers = explainers.filter(e => {
  const t = e.title.toLowerCase();
  return !corpusIds.has(t.replace(/\s+/g, '-')) &&
    !corpus.some(c => c.title.toLowerCase().includes(t) || t.includes(c.id));
});

// --- Stale entries (no updated field or older than 90 days) ---
const staleThreshold = new Date();
staleThreshold.setDate(staleThreshold.getDate() - 90);

const stale = corpus.filter(c => {
  if (!c.updated) return true;
  return new Date(c.updated) < staleThreshold;
});

// --- Classify orphan explainers ---
// Project-specific patterns: match clearly project-scoped items only.
// Rule: an explainer is project-specific only if it names project data/APIs
// OR follows the "Phase N — <content>" pattern for project walkthroughs.
// Generic technique/architecture titles are considered reusable even if no
// corpus concept exists yet — they're candidates to add, not noise to discard.
const projectWalkthroughPatterns = [
  /^phase \d+\s*[—\-]/i,      // "Phase 1 — Schema-Driven Data Pipelines"
  /full story/i,
  /quick reference/i,
  /as an mdp/i,
  /note table/i,
  /python concepts/i,
  /libraries reference/i,
  /compare-engines/i,
  /dataset.*pairs/i,
];

// Check whether the explainer title maps to an existing corpus concept by
// normalising the title to a slug and comparing against all concept IDs and
// titles. If it matches, the explainer is reusable (already has a concept).
// This check is used only for existing corpus entries — new reusable orphans
// should still appear in the reusable list so we know to add concepts for them.
function matchesCorpusConcept(title: string): boolean {
  const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  if (corpusIds.has(slug)) return true;
  if (corpusTitles.has(title.toLowerCase())) return true;
  // partial slug match — e.g. "Variational Autoencoder (VAE)" → "vae"
  return concepts.some(c =>
    slug.includes(c.id.toLowerCase()) || c.id.toLowerCase().includes(slug)
  );
}

function isProjectSpecific(title: string): boolean {
  // If the title clearly matches a reusable corpus concept, it's not project-specific
  if (matchesCorpusConcept(title)) return false;
  return projectWalkthroughPatterns.some(p => p.test(title));
}

const reusableOrphans = orphanExplainers.filter(e => !isProjectSpecific(e.title));
const projectSpecificOrphans = orphanExplainers.filter(e => isProjectSpecific(e.title));

// --- Domain tag summary ---
const domains = ['games', 'music', 'foundations', 'deployment'] as const;
const domainCounts = Object.fromEntries(
  domains.map(d => [d, concepts.filter(c => c.tags.includes(d)).length])
);

// --- Report ---
console.log('# Latent Space — Gap Analysis\n');

console.log(`## Overview\n`);
console.log(`- Corpus: ${corpus.length} entries (${concepts.length} concepts, ${timeline.length} timeline)`);
console.log(`- Explainers: ${explainers.length} across all repos`);
console.log(`- Domain coverage: ${domains.map(d => `${d}: ${domainCounts[d]}`).join(', ')}`);
console.log('');

console.log(`## Corpus gaps (status != solid): ${gaps.length}\n`);
if (gaps.length) {
  for (const c of gaps) {
    console.log(`  [${c.status || 'gap'}] ${c.title} (${c.id})`);
  }
} else {
  console.log('  None — all concepts are solid.');
}
console.log('');

console.log(`## Concepts without matching explainer: ${withoutExplainer.length}\n`);
if (withoutExplainer.length) {
  for (const c of withoutExplainer) {
    console.log(`  • ${c.title} (${c.id})`);
  }
} else {
  console.log('  Full coverage.');
}
console.log('');

console.log(`## Orphan explainers — reusable concepts (candidates for corpus): ${reusableOrphans.length}\n`);
if (reusableOrphans.length) {
  for (const e of reusableOrphans) {
    console.log(`  • [${e.project}] ${e.title}`);
  }
} else {
  console.log('  None — all reusable explainers map to corpus concepts.');
}
console.log('');

console.log(`## Orphan explainers — project-specific (not corpus material): ${projectSpecificOrphans.length}\n`);
if (projectSpecificOrphans.length) {
  for (const e of projectSpecificOrphans) {
    console.log(`  • [${e.project}] ${e.title}`);
  }
} else {
  console.log('  None.');
}
console.log('');

console.log(`## Stale entries (no updated date or >90 days): ${stale.length}\n`);
if (stale.length) {
  for (const c of stale) {
    console.log(`  • ${c.title} (${c.id}) — ${c.updated || 'never updated'}`);
  }
} else {
  console.log('  All entries are fresh.');
}
console.log('');

// Summary
const score = concepts.filter(c => c.status === 'solid').length;
console.log(`## Score: ${score}/${concepts.length} concepts solid, ${withoutExplainer.length} without explainers, ${reusableOrphans.length} reusable orphans, ${projectSpecificOrphans.length} project-specific`);
