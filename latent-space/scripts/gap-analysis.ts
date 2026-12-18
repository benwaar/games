#!/usr/bin/env npx tsx

// Gap analysis: compare corpus entries against explainers across repos.
// Infers mastery level (0-3) per concept from evidence: corpus body, explainers, quizzes.
// Usage: npm run gaps

import { join } from 'path';
import { readdirSync, readFileSync, existsSync } from 'fs';
import { readAllCorpus, inferMastery, MASTERY_LABELS, type CorpusEntry, type MasteryLevel, type MasteryEvidence } from './lib/corpus.js';
import { scanAllExplainers, explainerMatchesConcept, type ExplainerEntry } from './lib/explainers.js';

const ROOT = join(import.meta.dirname, '..');
const GAMES_ROOT = join(ROOT, '..');
const MUSIC_ROOT = process.env.MUSIC_ROOT || join(GAMES_ROOT, '..', 'music');
const TPP_ROOT = process.env.TPP_ROOT || join(GAMES_ROOT, '..', 'tpp');
const ART_ROOT = process.env.ART_ROOT || join(GAMES_ROOT, '..', 'art');
const CORPUS_DIR = join(ROOT, 'corpus');
const QUIZ_DIR = join(CORPUS_DIR, 'quiz');

const corpus = readAllCorpus(CORPUS_DIR);
const explainers = scanAllExplainers(GAMES_ROOT, MUSIC_ROOT, TPP_ROOT, ART_ROOT);

const concepts = corpus.filter(e => e.type === 'concept');
const timeline = corpus.filter(e => e.type === 'timeline');

// --- Quiz coverage ---
const quizConcepts = new Set<string>();
if (existsSync(QUIZ_DIR)) {
  for (const file of readdirSync(QUIZ_DIR).filter(f => f.endsWith('.json'))) {
    try {
      const parsed = JSON.parse(readFileSync(join(QUIZ_DIR, file), 'utf-8'));
      if (parsed.concept) quizConcepts.add(parsed.concept);
    } catch { /* skip bad files */ }
  }
}

// --- Explainer matching ---
const explainerTopics = new Set(explainers.map(e => e.title.toLowerCase()));

function conceptHasExplainer(c: CorpusEntry): ExplainerEntry[] {
  return explainers.filter(e => explainerMatchesConcept(e, c.id, c.title));
}

function hasSubstantialBody(c: CorpusEntry): boolean {
  return c.body.trim().length > 100;
}

// --- Compute mastery per concept ---
interface ConceptMastery {
  concept: CorpusEntry;
  mastery: MasteryLevel;
  evidence: MasteryEvidence;
  matchedExplainers: ExplainerEntry[];
}

const masteryResults: ConceptMastery[] = concepts.map(c => {
  const matched = conceptHasExplainer(c);
  const projectNames = [...new Set(matched.map(e => e.project))];
  const evidence: MasteryEvidence = {
    hasCorpusBody: hasSubstantialBody(c),
    hasExplainer: matched.length > 0,
    hasQuiz: quizConcepts.has(c.id),
    explainerCount: matched.length,
    distinctProjects: projectNames.length,
    projectNames,
  };
  return {
    concept: c,
    mastery: inferMastery(evidence),
    evidence,
    matchedExplainers: matched,
  };
});

// --- Orphan explainers (no corpus match) ---
const corpusTitles = new Set(corpus.map(c => c.title.toLowerCase()));
const corpusIds = new Set(corpus.map(c => c.id.toLowerCase()));

const orphanExplainers = explainers.filter(e => {
  const t = e.title.toLowerCase();
  return !corpusIds.has(t.replace(/\s+/g, '-')) &&
    !corpus.some(c => c.title.toLowerCase().includes(t) || t.includes(c.id));
});

const projectWalkthroughPatterns = [
  /^phase \d+\s*[—\-]/i,
  /full story/i,
  /quick reference/i,
  /as an mdp/i,
  /note table/i,
  /python concepts/i,
  /libraries reference/i,
  /compare-engines/i,
  /dataset.*pairs/i,
];

function matchesCorpusConcept(title: string): boolean {
  const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  if (corpusIds.has(slug)) return true;
  if (corpusTitles.has(title.toLowerCase())) return true;
  return concepts.some(c =>
    slug.includes(c.id.toLowerCase()) || c.id.toLowerCase().includes(slug)
  );
}

function isProjectSpecific(title: string): boolean {
  if (matchesCorpusConcept(title)) return false;
  return projectWalkthroughPatterns.some(p => p.test(title));
}

const reusableOrphans = orphanExplainers.filter(e => !isProjectSpecific(e.title));
const projectSpecificOrphans = orphanExplainers.filter(e => isProjectSpecific(e.title));

// --- Stale entries ---
const staleThreshold = new Date();
staleThreshold.setDate(staleThreshold.getDate() - 90);

const stale = corpus.filter(c => {
  if (!c.updated) return true;
  return new Date(c.updated) < staleThreshold;
});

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
console.log(`- Quizzes: ${quizConcepts.size} concepts covered`);
console.log(`- Domain coverage: ${domains.map(d => `${d}: ${domainCounts[d]}`).join(', ')}`);
console.log('');

// Group by mastery level
const byLevel = new Map<MasteryLevel, ConceptMastery[]>();
for (const level of [0, 1, 2, 3] as MasteryLevel[]) {
  byLevel.set(level, masteryResults.filter(r => r.mastery === level));
}

console.log(`## Mastery breakdown\n`);
for (const [level, items] of byLevel) {
  const label = MASTERY_LABELS[level];
  const bar = '█'.repeat(items.length) || '';
  console.log(`  ${level} ${label.padEnd(8)} ${String(items.length).padStart(2)}  ${bar}`);
}
console.log('');

// Detail per level
for (const [level, items] of byLevel) {
  if (items.length === 0) continue;
  const label = MASTERY_LABELS[level];
  console.log(`## ${level} — ${label} (${items.length})\n`);
  for (const r of items) {
    const flags: string[] = [];
    if (r.evidence.hasCorpusBody) flags.push('corpus');
    if (r.evidence.hasExplainer) flags.push(`${r.evidence.explainerCount} explainer${r.evidence.explainerCount > 1 ? 's' : ''}`);
    if (r.evidence.hasQuiz) flags.push('quiz');
    const evidence = flags.length ? flags.join(', ') : 'none';
    console.log(`  ${r.concept.title} (${r.concept.id}) — ${evidence}`);
  }
  console.log('');
}

// Orphans
console.log(`## Orphan explainers — reusable (candidates for corpus): ${reusableOrphans.length}\n`);
if (reusableOrphans.length) {
  for (const e of reusableOrphans) {
    console.log(`  • [${e.project}] ${e.title}`);
  }
} else {
  console.log('  None — all reusable explainers map to corpus concepts.');
}
console.log('');

console.log(`## Orphan explainers — project-specific: ${projectSpecificOrphans.length}\n`);
if (projectSpecificOrphans.length) {
  for (const e of projectSpecificOrphans) {
    console.log(`  • [${e.project}] ${e.title}`);
  }
} else {
  console.log('  None.');
}
console.log('');

console.log(`## Stale entries (>90 days or never updated): ${stale.length}\n`);
if (stale.length) {
  for (const c of stale) {
    console.log(`  • ${c.title} (${c.id}) — ${c.updated || 'never'}`);
  }
} else {
  console.log('  All entries are fresh.');
}
console.log('');

// Summary score
const counts = Object.fromEntries(
  ([0, 1, 2, 3] as MasteryLevel[]).map(l => [l, byLevel.get(l)!.length])
);
console.log(`## Score: ${counts[3]} solid, ${counts[2]} applied, ${counts[1]} learning, ${counts[0]} gap — out of ${concepts.length} concepts`);
