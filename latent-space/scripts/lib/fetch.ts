import { execSync } from 'child_process';

export function fetchAndClean(url: string): string {
  try {
    const html = execSync(`curl -sL --max-time 15 "${url}"`, {
      encoding: 'utf-8',
      maxBuffer: 5 * 1024 * 1024,
    });

    const markdown = execSync('pandoc -f html -t markdown --wrap=none', {
      input: html,
      encoding: 'utf-8',
      maxBuffer: 5 * 1024 * 1024,
    });

    return markdown.trim();
  } catch {
    return '';
  }
}

export function truncate(text: string, maxChars: number = 8000): string {
  if (text.length <= maxChars) return text;
  return text.slice(0, maxChars) + '\n\n[...truncated]';
}
