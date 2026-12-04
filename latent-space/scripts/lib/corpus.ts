import { readFileSync, readdirSync, existsSync } from 'fs';
import { join } from 'path';

export interface FrontmatterData {
  [key: string]: string | string[];
}

export type MasteryLevel = 0 | 1 | 2 | 3;

export const MASTERY_LABELS: Record<MasteryLevel, string> = {
  0: 'gap',
  1: 'learning',
  2: 'applied',
  3: 'solid',
};

export interface CorpusEntry {
  id: string;
  title: string;
  date: string;
  tags: string[];
  requires?: string[];
  relates?: string[];
  status?: string;
  summary: string;
  sources?: string[];
  updated?: string;
  type: 'concept' | 'timeline';
  source: string;
  body: string;
}

export function parseFrontmatter(content: string): { meta: FrontmatterData; body: string } | null {
  const match = content.match(/^---\n([\s\S]*?)\n---\n([\s\S]*)$/);
  if (!match) return null;

  const meta: FrontmatterData = {};
  for (const line of match[1].split('\n')) {
    const colonIdx = line.indexOf(':');
    if (colonIdx === -1) continue;
    const key = line.slice(0, colonIdx).trim();
    let value: string | string[] = line.slice(colonIdx + 1).trim();

    if (typeof value === 'string' && value.startsWith('[') && value.endsWith(']')) {
      const inner = value.slice(1, -1).trim();
      value = inner === '' ? [] : inner.split(',').map(s => s.trim().replace(/^["']|["']$/g, ''));
    }
    meta[key] = value;
  }

  return { meta, body: match[2].trim() };
}

export function readCorpusDir(corpusDir: string, subdir: string): CorpusEntry[] {
  const dir = join(corpusDir, subdir);
  if (!existsSync(dir)) return [];

  const files = readdirSync(dir).filter(f => f.endsWith('.md'));
  const type = subdir === 'timeline' ? 'timeline' : 'concept';

  return files.map(file => {
    const content = readFileSync(join(dir, file), 'utf-8');
    const parsed = parseFrontmatter(content);
    if (!parsed) return null;
    const m = parsed.meta;
    return {
      id: m.id as string,
      title: m.title as string,
      date: m.date as string,
      tags: (m.tags as string[]) || [],
      requires: m.requires as string[] | undefined,
      relates: m.relates as string[] | undefined,
      status: m.status as string | undefined,
      summary: (m.summary as string) || '',
      sources: m.sources as string[] | undefined,
      updated: m.updated as string | undefined,
      type,
      source: `${subdir}/${file}`,
      body: parsed.body,
    };
  }).filter(Boolean) as CorpusEntry[];
}

export function readAllCorpus(corpusDir: string): CorpusEntry[] {
  return [
    ...readCorpusDir(corpusDir, 'concepts'),
    ...readCorpusDir(corpusDir, 'timeline'),
  ];
}

export function existingIds(corpusDir: string): Set<string> {
  return new Set(readAllCorpus(corpusDir).map(e => e.id));
}

export interface MasteryEvidence {
  hasCorpusBody: boolean;
  hasExplainer: boolean;
  hasQuiz: boolean;
  explainerCount: number;
  distinctProjects: number;
  projectNames: string[];
}

export function inferMastery(evidence: MasteryEvidence): MasteryLevel {
  const { hasCorpusBody, hasExplainer, hasQuiz, distinctProjects } = evidence;

  if (distinctProjects >= 2) return 3;
  if (hasExplainer) return 2;
  if (hasCorpusBody || hasQuiz) return 1;

  return 0;
}

export function describeMastery(level: MasteryLevel, evidence: MasteryEvidence): string {
  if (level === 3) return `Applied in ${evidence.projectNames.join(', ')}`;
  if (level === 2) return `Explainer in ${evidence.projectNames.join(', ')}`;
  if (level === 1) return evidence.hasCorpusBody ? 'Has corpus write-up' : 'Has quiz questions';
  return 'No coverage yet';
}
