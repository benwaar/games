import { readFileSync } from 'fs';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, '..');

// ── types ────────────────────────────────────────────────────────────────────

interface GraphNode {
  id: string;
  title: string;
  type: 'concept' | 'timeline';
  tags: string[];
  status?: string;
  requires?: string[];
  relates?: string[];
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

interface NodeMetrics {
  id: string;
  title: string;
  inDegree: number;
  outDegree: number;
  totalDegree: number;
  clustering: number;
  betweenness: number;
}

// ── load ─────────────────────────────────────────────────────────────────────

function loadGraph(): Graph {
  const raw = readFileSync(join(ROOT, 'dist', 'graph.json'), 'utf-8');
  return JSON.parse(raw) as Graph;
}

// ── degree ───────────────────────────────────────────────────────────────────

function computeDegrees(
  nodeIds: string[],
  edges: GraphEdge[],
): Map<string, { in: number; out: number }> {
  const deg = new Map<string, { in: number; out: number }>(
    nodeIds.map(id => [id, { in: 0, out: 0 }]),
  );
  for (const e of edges) {
    const src = deg.get(e.source);
    const tgt = deg.get(e.target);
    if (src) src.out++;
    if (tgt) tgt.in++;
  }
  return deg;
}

// ── adjacency ────────────────────────────────────────────────────────────────

function buildAdjacency(
  nodeIds: string[],
  edges: GraphEdge[],
): Map<string, Set<string>> {
  const adj = new Map<string, Set<string>>(nodeIds.map(id => [id, new Set()]));
  for (const e of edges) {
    adj.get(e.source)?.add(e.target);
    adj.get(e.target)?.add(e.source); // undirected neighbourhood
  }
  return adj;
}

// ── clustering coefficient ───────────────────────────────────────────────────

function computeClustering(adj: Map<string, Set<string>>): Map<string, number> {
  const result = new Map<string, number>();
  for (const [node, neighbours] of adj) {
    const nbArr = [...neighbours];
    const k = nbArr.length;
    if (k < 2) {
      result.set(node, 0);
      continue;
    }
    let triangles = 0;
    for (let i = 0; i < nbArr.length; i++) {
      for (let j = i + 1; j < nbArr.length; j++) {
        if (adj.get(nbArr[i])?.has(nbArr[j])) triangles++;
      }
    }
    result.set(node, (2 * triangles) / (k * (k - 1)));
  }
  return result;
}

// ── BFS shortest paths ───────────────────────────────────────────────────────

function bfsShortestPaths(
  source: string,
  adj: Map<string, Set<string>>,
): { dist: Map<string, number>; pred: Map<string, string[]> } {
  const dist = new Map<string, number>([[source, 0]]);
  const pred = new Map<string, string[]>();
  const queue: string[] = [source];

  while (queue.length) {
    const v = queue.shift()!;
    for (const w of adj.get(v) ?? []) {
      if (!dist.has(w)) {
        dist.set(w, dist.get(v)! + 1);
        pred.set(w, [v]);
        queue.push(w);
      } else if (dist.get(w) === dist.get(v)! + 1) {
        pred.get(w)!.push(v);
      }
    }
  }
  return { dist, pred };
}

// ── betweenness centrality (Brandes algorithm) ───────────────────────────────

function computeBetweenness(
  nodeIds: string[],
  adj: Map<string, Set<string>>,
): Map<string, number> {
  const bc = new Map<string, number>(nodeIds.map(id => [id, 0]));

  for (const s of nodeIds) {
    const stack: string[] = [];
    const { dist, pred } = bfsShortestPaths(s, adj);

    // number of shortest paths from s to each node
    const sigma = new Map<string, number>(nodeIds.map(id => [id, 0]));
    sigma.set(s, 1);

    // BFS order
    const queue = [s];
    const visited = new Set([s]);
    while (queue.length) {
      const v = queue.shift()!;
      stack.push(v);
      for (const w of adj.get(v) ?? []) {
        if (!visited.has(w)) {
          visited.add(w);
          queue.push(w);
        }
        if (dist.get(w) === dist.get(v)! + 1) {
          sigma.set(w, sigma.get(w)! + sigma.get(v)!);
        }
      }
    }

    const delta = new Map<string, number>(nodeIds.map(id => [id, 0]));
    while (stack.length) {
      const w = stack.pop()!;
      for (const v of pred.get(w) ?? []) {
        const contribution =
          (sigma.get(v)! / sigma.get(w)!) * (1 + delta.get(w)!);
        delta.set(v, delta.get(v)! + contribution);
      }
      if (w !== s) {
        bc.set(w, bc.get(w)! + delta.get(w)!);
      }
    }
  }

  // normalise for undirected graph: divide by (n-1)(n-2)
  const n = nodeIds.length;
  const norm = n > 2 ? (n - 1) * (n - 2) : 1;
  for (const [id, val] of bc) {
    bc.set(id, val / norm);
  }
  return bc;
}

// ── connected components ─────────────────────────────────────────────────────

function connectedComponents(
  nodeIds: string[],
  adj: Map<string, Set<string>>,
): string[][] {
  const visited = new Set<string>();
  const components: string[][] = [];

  for (const start of nodeIds) {
    if (visited.has(start)) continue;
    const component: string[] = [];
    const queue = [start];
    while (queue.length) {
      const v = queue.shift()!;
      if (visited.has(v)) continue;
      visited.add(v);
      component.push(v);
      for (const w of adj.get(v) ?? []) {
        if (!visited.has(w)) queue.push(w);
      }
    }
    components.push(component);
  }

  return components.sort((a, b) => b.length - a.length);
}

// ── topological sort (Kahn) on requires edges ────────────────────────────────

function topologicalSort(
  nodes: GraphNode[],
  edges: GraphEdge[],
): { order: string[]; longestChain: string[]; cycles: string[] } {
  const conceptIds = new Set(
    nodes.filter(n => n.type === 'concept').map(n => n.id),
  );
  const reqEdges = edges.filter(
    e => e.type === 'requires' && conceptIds.has(e.source) && conceptIds.has(e.target),
  );

  // in-degree for requires edges: target is the prerequisite (must come first)
  // edge: source requires target → target must come before source
  const inDeg = new Map<string, number>(
    [...conceptIds].map(id => [id, 0]),
  );
  const outNeighbours = new Map<string, string[]>(
    [...conceptIds].map(id => [id, []]),
  );

  for (const e of reqEdges) {
    // source = prerequisite, target = dependent
    // prerequisite must come before dependent in study order
    outNeighbours.get(e.source)!.push(e.target);
    inDeg.set(e.target, (inDeg.get(e.target) ?? 0) + 1);
  }

  const queue = [...conceptIds].filter(id => inDeg.get(id) === 0);
  const order: string[] = [];

  while (queue.length) {
    queue.sort(); // deterministic output
    const v = queue.shift()!;
    order.push(v);
    for (const w of outNeighbours.get(v) ?? []) {
      inDeg.set(w, inDeg.get(w)! - 1);
      if (inDeg.get(w) === 0) queue.push(w);
    }
  }

  const cycles = [...conceptIds].filter(id => !order.includes(id));

  // longest chain: DP over topological order (source=prereq → target=dependent)
  // chainLen[v] = longest path ending AT v
  const chainLen = new Map<string, number>([...conceptIds].map(id => [id, 1]));
  const chainPrev = new Map<string, string | null>([...conceptIds].map(id => [id, null]));

  for (const v of order) {
    for (const w of outNeighbours.get(v) ?? []) {
      if (chainLen.get(v)! + 1 > chainLen.get(w)!) {
        chainLen.set(w, chainLen.get(v)! + 1);
        chainPrev.set(w, v);
      }
    }
  }

  // find end of longest chain (most advanced concept)
  let endNode = [...conceptIds].reduce((best, id) =>
    chainLen.get(id)! > chainLen.get(best)! ? id : best,
  );

  const longestChain: string[] = [];
  let cur: string | null = endNode;
  while (cur) {
    longestChain.unshift(cur);
    cur = chainPrev.get(cur) ?? null;
  }

  return { order, longestChain, cycles };
}

// ── density ───────────────────────────────────────────────────────────────────

function density(n: number, e: number): number {
  return n > 1 ? e / (n * (n - 1)) : 0;
}

// ── formatting ────────────────────────────────────────────────────────────────

function fmt(n: number, decimals = 4): string {
  return n.toFixed(decimals);
}

function topN<T>(arr: T[], key: (x: T) => number, n = 10): T[] {
  return [...arr].sort((a, b) => key(b) - key(a)).slice(0, n);
}

function label(id: string, nodes: GraphNode[]): string {
  return nodes.find(n => n.id === id)?.title ?? id;
}

// ── main ─────────────────────────────────────────────────────────────────────

function main(): void {
  const { nodes, edges } = loadGraph();
  const nodeIds = nodes.map(n => n.id);

  const degrees = computeDegrees(nodeIds, edges);
  const adj = buildAdjacency(nodeIds, edges);
  const clustering = computeClustering(adj);
  const betweenness = computeBetweenness(nodeIds, adj);
  const components = connectedComponents(nodeIds, adj);

  const metrics: NodeMetrics[] = nodes.map(n => {
    const d = degrees.get(n.id)!;
    return {
      id: n.id,
      title: n.title,
      inDegree: d.in,
      outDegree: d.out,
      totalDegree: d.in + d.out,
      clustering: clustering.get(n.id) ?? 0,
      betweenness: betweenness.get(n.id) ?? 0,
    };
  });

  const { order: topoOrder, longestChain, cycles } = topologicalSort(nodes, edges);

  const avgClustering =
    metrics.reduce((s, m) => s + m.clustering, 0) / metrics.length;

  const isolated = metrics.filter(m => m.totalDegree <= 1);

  // ── print report ────────────────────────────────────────────────────────────

  const lines: string[] = [];
  const p = (s: string) => lines.push(s);

  p('# Latent Space — Graph Metrics');
  p('');
  p('## Overview');
  p(`- Nodes: ${nodes.length}, Edges: ${edges.length}`);
  p(`- Density: ${fmt(density(nodes.length, edges.length))}`);
  p(`- Connected components: ${components.length}`);
  if (components.length > 1) {
    p(`  - Largest: ${components[0].length} nodes`);
    p(`  - Isolated singletons: ${components.filter(c => c.length === 1).length}`);
  }
  p('');

  p('## Hub nodes (highest total degree)');
  for (const [i, m] of topN(metrics, m => m.totalDegree).entries()) {
    p(`  ${i + 1}. ${m.title} (degree: ${m.totalDegree}, in: ${m.inDegree}, out: ${m.outDegree})`);
  }
  p('');

  p('## Critical prerequisites (highest out-degree — most things depend on these)');
  for (const [i, m] of topN(metrics, m => m.outDegree).entries()) {
    p(`  ${i + 1}. ${m.title} (${m.outDegree} concepts depend on this)`);
  }
  p('');

  p('## Most dependent concepts (highest in-degree — requires the most prerequisites)');
  for (const [i, m] of topN(metrics, m => m.inDegree).entries()) {
    p(`  ${i + 1}. ${m.title} (requires ${m.inDegree} other concepts)`);
  }
  p('');

  p('## Isolated nodes (degree 0 or 1)');
  if (isolated.length === 0) {
    p('  None — all nodes are connected.');
  } else {
    for (const m of isolated) {
      p(`  - ${m.title} (degree: ${m.totalDegree})`);
    }
  }
  p('');

  p('## Clustering');
  p(`  Average clustering coefficient: ${fmt(avgClustering)}`);
  p('');
  p('  Most clustered:');
  for (const [i, m] of topN(metrics, m => m.clustering, 5).entries()) {
    p(`    ${i + 1}. ${m.title} (${fmt(m.clustering)})`);
  }
  p('');
  p('  Least clustered (excluding zero):');
  const nonZero = metrics.filter(m => m.clustering > 0);
  const bottom5 = [...nonZero].sort((a, b) => a.clustering - b.clustering).slice(0, 5);
  for (const [i, m] of bottom5.entries()) {
    p(`    ${i + 1}. ${m.title} (${fmt(m.clustering)})`);
  }
  p('');

  p('## Betweenness centrality');
  p('  Top 10 bridge nodes:');
  for (const [i, m] of topN(metrics, m => m.betweenness).entries()) {
    p(`    ${i + 1}. ${m.title} (${fmt(m.betweenness)})`);
  }
  p('');

  p('## Prerequisite chain analysis');
  p('');
  p(`  Longest prerequisite chain (${longestChain.length} steps):`);
  p(`    ${longestChain.map(id => label(id, nodes)).join(' → ')}`);
  p('');

  if (cycles.length > 0) {
    p(`  Cycles detected (${cycles.length} nodes not in sort):`);
    for (const id of cycles) {
      p(`    - ${label(id, nodes)}`);
    }
    p('');
  }

  p('  Suggested study order (topological — foundations first):');
  const conceptNodes = nodes.filter(n => n.type === 'concept');
  for (const [i, id] of topoOrder.entries()) {
    p(`    ${String(i + 1).padStart(3)}. ${label(id, nodes)}`);
  }

  console.log(lines.join('\n'));
}

main();
