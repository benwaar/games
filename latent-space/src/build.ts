#!/usr/bin/env node

// Build script: reads corpus markdown files, extracts frontmatter, generates graph.json
// Also reads corpus/quiz/ JSON files and bundles them into dist/quiz.json

import { readFileSync, readdirSync, writeFileSync, mkdirSync, existsSync } from 'fs';
import { join, basename } from 'path';

const CORPUS_DIR = join(import.meta.dirname, '..', 'corpus');
const DIST_DIR = join(import.meta.dirname, '..', 'dist');

function parseFrontmatter(content) {
  const match = content.match(/^---\n([\s\S]*?)\n---\n([\s\S]*)$/);
  if (!match) return null;

  const meta = {};
  for (const line of match[1].split('\n')) {
    const colonIdx = line.indexOf(':');
    if (colonIdx === -1) continue;
    const key = line.slice(0, colonIdx).trim();
    let value = line.slice(colonIdx + 1).trim();

    if (value.startsWith('[') && value.endsWith(']')) {
      const inner = value.slice(1, -1).trim();
      value = inner === '' ? [] : inner.split(',').map(s => s.trim().replace(/^["']|["']$/g, ''));
    }
    meta[key] = value;
  }

  return { meta, body: match[2].trim() };
}

function readCorpusDir(subdir) {
  const dir = join(CORPUS_DIR, subdir);
  const files = readdirSync(dir).filter(f => f.endsWith('.md'));

  return files.map(file => {
    const content = readFileSync(join(dir, file), 'utf-8');
    const parsed = parseFrontmatter(content);
    if (!parsed) return null;
    return { ...parsed.meta, body: parsed.body, source: `${subdir}/${file}` };
  }).filter(Boolean);
}

function buildGraph(concepts, timeline) {
  const nodes = concepts.map(c => ({
    id: c.id,
    title: c.title,
    date: c.date,
    tags: c.tags || [],
    requires: c.requires || [],
    relates: c.relates || [],
    status: c.status || 'gap',
    summary: c.summary || '',
    type: 'concept',
    source: c.source,
  }));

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

  return { nodes, edges, built: new Date().toISOString() };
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

const concepts = readCorpusDir('concepts');
const timeline = readCorpusDir('timeline');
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
