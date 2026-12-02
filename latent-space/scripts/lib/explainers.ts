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

export function scanAllExplainers(gamesRoot: string, musicRoot?: string): ExplainerEntry[] {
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

  return entries;
}
