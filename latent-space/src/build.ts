#!/usr/bin/env node

// Build script: reads corpus markdown files, extracts frontmatter, generates graph.json
// Also reads corpus/quiz/ JSON files and bundles them into dist/quiz.json

import { readFileSync, readdirSync, writeFileSync, mkdirSync, existsSync } from 'fs';
import { join } from 'path';
import { readCorpusDir, inferMastery, describeMastery, MASTERY_LABELS, type MasteryLevel } from '../scripts/lib/corpus.js';
import { scanAllExplainers, explainerMatchesConcept } from '../scripts/lib/explainers.js';

const ROOT = join(import.meta.dirname, '..');
const CORPUS_DIR = join(ROOT, 'corpus');
const DIST_DIR = join(ROOT, 'dist');
const GAMES_ROOT = join(ROOT, '..');
const MUSIC_ROOT = process.env.MUSIC_ROOT || join(GAMES_ROOT, '..', 'music');
const TPP_ROOT = process.env.TPP_ROOT || join(GAMES_ROOT, '..', 'tpp');
const ART_ROOT = process.env.ART_ROOT || join(GAMES_ROOT, '..', 'art');
const QUIZ_DIR = join(CORPUS_DIR, 'quiz');

const GITHUB_REPOS: Record<string, { base: string; root: string }> = {
  shared:  { base: 'https://github.com/benwaar/games/blob/main', root: GAMES_ROOT },
  lipu:    { base: 'https://github.com/benwaar/games/blob/main', root: GAMES_ROOT },
  akesi:   { base: 'https://github.com/benwaar/games/blob/main', root: GAMES_ROOT },
  tpp:     { base: 'https://github.com/benwaar/tpp/blob/main', root: TPP_ROOT },
};

function explainerUrl(e: { project: string; file: string }): string | undefined {
  const musicPrefix = 'music/';
  if (e.project.startsWith(musicPrefix)) {
    const relPath = e.file.slice(MUSIC_ROOT.length + 1);
    return `https://github.com/benwaar/music/blob/main/${relPath}`;
  }
  if (e.project.startsWith('art/')) {
    const relPath = e.file.slice(ART_ROOT.length + 1);
    return `https://github.com/benwaar/art/blob/main/${relPath}`;
  }
  const repo = GITHUB_REPOS[e.project];
  if (!repo) return undefined;
  const relPath = e.file.slice(repo.root.length + 1);
  return `${repo.base}/${relPath}`;
}

function buildGraph(concepts, timeline) {
  // Gather evidence for mastery inference
  const explainers = scanAllExplainers(GAMES_ROOT, MUSIC_ROOT, TPP_ROOT, ART_ROOT);
  const quizConcepts = new Set<string>();
  if (existsSync(QUIZ_DIR)) {
    for (const file of readdirSync(QUIZ_DIR).filter(f => f.endsWith('.json'))) {
      try {
        const parsed = JSON.parse(readFileSync(join(QUIZ_DIR, file), 'utf-8'));
        if (parsed.concept) quizConcepts.add(parsed.concept);
      } catch { /* skip */ }
    }
  }

  const nodes = concepts.map(c => {
    const matchedExplainers = explainers.filter(e =>
      explainerMatchesConcept(e, c.id, c.title)
    );
    const projectNames = [...new Set(matchedExplainers.map(e => e.project))];
    const evidence = {
      hasCorpusBody: (c.body || '').trim().length > 100,
      hasExplainer: matchedExplainers.length > 0,
      hasQuiz: quizConcepts.has(c.id),
      explainerCount: matchedExplainers.length,
      distinctProjects: projectNames.length,
      projectNames,
    };
    const mastery = inferMastery(evidence);

    return {
      id: c.id,
      title: c.title,
      date: c.date,
      tags: c.tags || [],
      requires: c.requires || [],
      relates: c.relates || [],
      status: MASTERY_LABELS[mastery],
      mastery,
      masteryReason: describeMastery(mastery, evidence),
      summary: c.summary || '',
      type: 'concept',
      source: c.source,
      explainers: matchedExplainers.map(e => ({ project: e.project, title: e.title, url: explainerUrl(e) })),
    };
  });

  for (const t of timeline) {
    nodes.push({
      id: t.id,
      title: t.title,
      date: t.date,
      tags: t.tags || [],
      relates: t.relates || [],
      summary: t.summary || '',
      type: 'timeline',
      source: t.source,
    });
  }

  const edges = [];

  for (const c of concepts) {
    for (const req of (c.requires || [])) {
      edges.push({ source: req, target: c.id, type: 'requires' });
    }
    for (const rel of (c.relates || [])) {
      edges.push({ source: rel, target: c.id, type: 'relates' });
    }
  }

  for (const t of timeline) {
    for (const rel of (t.relates || [])) {
      edges.push({ source: rel, target: t.id, type: 'relates' });
    }
  }

  const allExplainers = explainers.map(e => ({
    project: e.project,
    title: e.title,
    url: explainerUrl(e),
    concepts: concepts
      .filter(c => explainerMatchesConcept(e, c.id, c.title))
      .map(c => c.id),
  }));

  return { nodes, edges, explainers: allExplainers, built: new Date().toISOString() };
}

function buildQuiz() {
  const quizDir = join(CORPUS_DIR, 'quiz');
  if (!existsSync(quizDir)) {
    console.log('  No corpus/quiz/ directory found — skipping quiz bundle');
    return [];
  }

  const files = readdirSync(quizDir).filter(f => f.endsWith('.json'));
  const allQuestions: unknown[] = [];
  let fileCount = 0;

  for (const file of files) {
    const filePath = join(quizDir, file);
    let parsed: { concept: string; questions: unknown[] };
    try {
      parsed = JSON.parse(readFileSync(filePath, 'utf-8'));
    } catch (err) {
      console.error(`  ERROR: Failed to parse ${file}: ${err}`);
      process.exit(1);
    }

    if (!parsed.concept || !Array.isArray(parsed.questions)) {
      console.error(`  ERROR: ${file} missing "concept" or "questions" array`);
      process.exit(1);
    }

    for (const q of parsed.questions) {
      allQuestions.push({ concept: parsed.concept, ...q });
    }
    fileCount++;
  }

  return { questions: allQuestions, fileCount };
}

const concepts = readCorpusDir(CORPUS_DIR, 'concepts');
const timeline = readCorpusDir(CORPUS_DIR, 'timeline');
const graph = buildGraph(concepts, timeline);

mkdirSync(DIST_DIR, { recursive: true });
writeFileSync(join(DIST_DIR, 'graph.json'), JSON.stringify(graph, null, 2));

console.log(`Built graph: ${graph.nodes.length} nodes, ${graph.edges.length} edges`);
console.log(`  Concepts: ${concepts.length}`);
console.log(`  Timeline: ${timeline.length}`);
console.log(`  Output: dist/graph.json`);

const quiz = buildQuiz();
if (quiz && quiz.questions) {
  writeFileSync(join(DIST_DIR, 'quiz.json'), JSON.stringify(quiz.questions, null, 2));
  console.log(`\nBuilt quiz: ${quiz.questions.length} questions from ${quiz.fileCount} concept files`);
  const byConcept = {};
  for (const q of quiz.questions) {
    const c = (q as any).concept;
    byConcept[c] = (byConcept[c] || 0) + 1;
  }
  const byDiff = { beginner: 0, intermediate: 0, advanced: 0 };
  for (const q of quiz.questions) {
    const d = (q as any).difficulty as string;
    if (d in byDiff) byDiff[d]++;
  }
  console.log(`  Difficulty: ${byDiff.beginner} beginner, ${byDiff.intermediate} intermediate, ${byDiff.advanced} advanced`);
  console.log(`  Output: dist/quiz.json`);
}
