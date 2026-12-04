import { readFileSync, writeFileSync } from 'fs';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = join(__dirname, '..');

interface GraphNode {
  id: string;
  title: string;
  summary?: string;
  date?: string;
  tags?: string[];
  status?: string;
  type: 'concept' | 'timeline';
}

interface GraphEdge {
  source: string;
  target: string;
  type: string;
}

interface Graph {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

const DOMAIN_TAGS = ['foundations', 'games', 'music', 'deployment'] as const;

const TYPE_ENC: Record<string, number> = { concept: 0, timeline: 1 };
const STATUS_ENC: Record<string, number> = { gap: 0, learning: 1, solid: 2 };

function extractYear(date?: string): number {
  if (!date) return 0;
  const year = parseInt(date.split('-')[0], 10);
  return isNaN(year) ? 0 : year;
}

function main() {
  const graphPath = join(root, 'dist', 'graph.json');
  const graph: Graph = JSON.parse(readFileSync(graphPath, 'utf-8'));

  const { nodes, edges } = graph;

  // Build index: id -> position
  const idToIdx = new Map<string, number>();
  nodes.forEach((n, i) => idToIdx.set(n.id, i));

  // Compute degree from edges
  const degreeIn = new Array<number>(nodes.length).fill(0);
  const degreeOut = new Array<number>(nodes.length).fill(0);

  const edgeRows: string[] = [];
  let invalidEdges = 0;

  for (const e of edges) {
    const src = idToIdx.get(e.source);
    const tgt = idToIdx.get(e.target);
    if (src === undefined || tgt === undefined) {
      invalidEdges++;
      continue;
    }
    degreeOut[src]++;
    degreeIn[tgt]++;
    edgeRows.push(`${src},${tgt},${e.type}`);
  }

  // Build edges.csv
  const edgesCsv = [
    '# source_idx -> target_idx mapping; see dist/node_map.json for id lookup',
    'source_idx,target_idx,type',
    ...edgeRows,
  ].join('\n');

  writeFileSync(join(root, 'dist', 'edges.csv'), edgesCsv, 'utf-8');

  // Build nodes.csv
  const nodeHeader = [
    'idx',
    'id',
    'title',
    'summary',
    'type',
    'status',
    'degree_in',
    'degree_out',
    'date_year',
    ...DOMAIN_TAGS.map(t => `tag_${t}`),
  ].join(',');

  const nodeRows = nodes.map((n, i) => {
    const typeEnc = TYPE_ENC[n.type] ?? 0;
    const statusEnc = n.type === 'timeline' ? -1 : (STATUS_ENC[n.status ?? 'gap'] ?? 0);
    const year = extractYear(n.date);
    const tagBits = DOMAIN_TAGS.map(t => (n.tags?.includes(t) ? 1 : 0));
    const title = `"${n.title.replace(/"/g, '""')}"`;
    const summary = `"${(n.summary ?? '').replace(/"/g, '""')}"`;
    return [i, n.id, title, summary, typeEnc, statusEnc, degreeIn[i], degreeOut[i], year, ...tagBits].join(',');
  });

  const nodesCsv = [nodeHeader, ...nodeRows].join('\n');
  writeFileSync(join(root, 'dist', 'nodes.csv'), nodesCsv, 'utf-8');

  // Build node_map.json: index -> id
  const nodeMap: Record<string, string> = {};
  nodes.forEach((n, i) => { nodeMap[String(i)] = n.id; });
  writeFileSync(join(root, 'dist', 'node_map.json'), JSON.stringify(nodeMap, null, 2), 'utf-8');

  // Verify edge indices
  const validEdgeCount = edgeRows.length;
  const nodeCount = nodes.length;

  console.log(`Exported ${nodeCount} nodes, ${validEdgeCount} edges to dist/edges.csv, dist/nodes.csv, dist/node_map.json`);
  if (invalidEdges > 0) {
    console.warn(`Warning: ${invalidEdges} edges skipped — unknown source or target id`);
  }

  // Validation
  let outOfRange = 0;
  for (const row of edgeRows) {
    const [src, tgt] = row.split(',').map(Number);
    if (src < 0 || src >= nodeCount || tgt < 0 || tgt >= nodeCount) outOfRange++;
  }

  console.log(`Validation: ${outOfRange === 0 ? 'OK' : `FAIL — ${outOfRange} out-of-range indices`}`);
  console.log(`  nodes.csv rows: ${nodeRows.length} (expected ${nodeCount})`);
  console.log(`  edges.csv rows: ${validEdgeCount} (expected ${edges.length - invalidEdges})`);
}

main();
