import { execSync } from 'child_process';
import { readFileSync, existsSync } from 'fs';
import { join } from 'path';

interface LlmConfig {
  url: string;
  model: string;
  apiKey: string;
}

function loadConfig(): LlmConfig {
  const envPath = join(import.meta.dirname, '..', '..', '.env');
  const env: Record<string, string> = {};

  if (existsSync(envPath)) {
    for (const line of readFileSync(envPath, 'utf-8').split('\n')) {
      const match = line.match(/^([A-Z_]+)=(.+)$/);
      if (match) env[match[1]] = match[2];
    }
  }

  return {
    url: process.env.CLAUDE_GW_URL || env.CLAUDE_GW_URL || '',
    model: process.env.CLAUDE_GW_MODEL || env.CLAUDE_GW_MODEL || 'uk.anthropic.claude-sonnet-5',
    apiKey: process.env.GATEWAY_UK_KEY || env.GATEWAY_UK_KEY || '',
  };
}

export function condense(systemPrompt: string, userContent: string): string {
  const config = loadConfig();

  if (!config.url || !config.apiKey) {
    throw new Error('Missing CLAUDE_GW_URL or GATEWAY_UK_KEY — set in .env or environment');
  }

  const payload = {
    model: config.model,
    max_tokens: 4096,
    system: systemPrompt,
    messages: [{ role: 'user', content: userContent }],
  };

  const result = execSync(
    `curl -sS --max-time 60 "${config.url}" ` +
    `-H "Content-Type: application/json" ` +
    `-H "x-api-key: ${config.apiKey}" ` +
    `-H "anthropic-version: 2023-06-01" ` +
    `--data-raw ${JSON.stringify(JSON.stringify(payload))}`,
    { encoding: 'utf-8', maxBuffer: 2 * 1024 * 1024 },
  );

  const response = JSON.parse(result);
  if (response.content?.[0]?.text) return response.content[0].text;
  throw new Error(`LLM response error: ${JSON.stringify(response)}`);
}
