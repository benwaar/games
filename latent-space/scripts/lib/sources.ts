import { readFileSync, writeFileSync, existsSync, mkdirSync } from 'fs';
import { join } from 'path';

export interface Source {
  url: string;
  title: string;
  note?: string;
}

export interface SourceFile {
  topic: string;
  searched: string;
  sources: Source[];
}

const SOURCES_DIR = join(import.meta.dirname, '..', '..', 'sources');

export function slugify(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/(^-|-$)/g, '');
}

export function sourcePath(slug: string): string {
  return join(SOURCES_DIR, `${slug}.json`);
}

export function readSources(slug: string): SourceFile | null {
  const path = sourcePath(slug);
  if (!existsSync(path)) return null;
  return JSON.parse(readFileSync(path, 'utf-8'));
}

export function writeSources(data: SourceFile): string {
  mkdirSync(SOURCES_DIR, { recursive: true });
  const path = sourcePath(data.topic);
  writeFileSync(path, JSON.stringify(data, null, 2) + '\n');
  return path;
}
