import { readdirSync, readFileSync, existsSync } from 'fs';
import { join, basename } from 'path';

export interface ExplainerEntry {
  file: string;
  project: string;
  title: string;
  tags: string[];
}

function extractTitle(content: string): string {
  const match = content.match(/^#\s+(.+)/m);
  return match ? match[1].trim() : '';
}

function scanDir(dir: string, project: string): ExplainerEntry[] {
  if (!existsSync(dir)) return [];

  return readdirSync(dir)
    .filter(f => f.endsWith('.md') && f !== 'README.md')
    .map(file => {
      const content = readFileSync(join(dir, file), 'utf-8');
      return {
        file: join(dir, file),
        project,
        title: extractTitle(content) || basename(file, '.md'),
        tags: [],
      };
    });
}

function slugify(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
}

function stripPrefix(title: string): string {
  return title.replace(/^(phase|session|part|step)\s*\d+\s*[—–:-]\s*/i, '');
}

function normalize(text: string): string {
  return text.toLowerCase().replace(/s$/, '');
}

export function explainerMatchesConcept(explainer: ExplainerEntry, conceptId: string, conceptTitle: string): boolean {
  const eTitle = explainer.title.toLowerCase();
  const eStripped = stripPrefix(eTitle);
  const eSlug = slugify(eStripped);
  const cId = conceptId.toLowerCase();
  const cTitle = conceptTitle.toLowerCase();

  if (eTitle === cTitle) return true;
  if (eStripped === cTitle) return true;
  if (eTitle.includes(cId)) return true;
  if (eSlug.includes(cId)) return true;
  if (normalize(eSlug).includes(normalize(cId))) return true;
  if (cId.includes(eSlug)) return true;
  return false;
}

export function scanAllExplainers(gamesRoot: string, musicRoot?: string, tppRoot?: string, artRoot?: string): ExplainerEntry[] {
  const entries: ExplainerEntry[] = [];

  entries.push(...scanDir(join(gamesRoot, 'explainers'), 'shared'));
  entries.push(...scanDir(join(gamesRoot, 'lipu', 'explainers'), 'lipu'));
  entries.push(...scanDir(join(gamesRoot, 'akesi', 'explainers'), 'akesi'));

  if (musicRoot && existsSync(musicRoot)) {
    for (const project of readdirSync(musicRoot)) {
      const explDir = join(musicRoot, project, 'explainers');
      if (existsSync(explDir)) {
        entries.push(...scanDir(explDir, `music/${project}`));
      }
    }
  }

  if (tppRoot && existsSync(tppRoot)) {
    entries.push(...scanDir(join(tppRoot, 'explainers'), 'tpp'));
  }

  if (artRoot && existsSync(artRoot)) {
    for (const project of readdirSync(artRoot)) {
      const explDir = join(artRoot, project, 'explainers');
      if (existsSync(explDir)) {
        entries.push(...scanDir(explDir, `art/${project}`));
      }
    }
  }

  return entries;
}
