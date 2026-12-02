// Tiny nonogram solver — deterministic, zero-dependency, Node 22 (erasable TS).
//
// Strategy: exact line solving by prefix/suffix DP (every placement of a line is
// considered; cells forced in all placements are fixed), queue-based propagation
// over rows and columns, then depth-first search. Branching picks the line with
// the fewest consistent placements; when that count is small we branch over whole
// placements of the line, otherwise over a single cell (trying the value that
// occurs in more placements first). Search is bounded by a deterministic work
// budget (counted in line solves), never by the wall clock, so two runs on the
// same set write byte-identical output. Puzzles are attempted smallest-first and
// unused budget rolls forward to larger puzzles.
//
// Contract: one run reads /input/i001..i010/puzzle.txt and writes
// /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the directories (as the kit's
// starter does) for local grading.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states.
const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty

const DEBUG = process.env.MAKEFUN_DEBUG === '1';

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  area: number;
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  const cols: number[][] = [];
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { id, w, h, rows, cols, area: w * h };
}

// ---------------------------------------------------------------------------
// Exact line solver.
//
// line: Int8Array of U/F/E, clue: block lengths.
// Writes forced cells into `forced` (U = not forced, F/E = forced) and returns
// false when no placement is consistent with the known cells.
// Uses prefix/suffix placement DP plus per-cell possible-filled / possible-empty
// tests. All segment tests are O(1) via prefix counts of fillable/emptiable cells.
// ---------------------------------------------------------------------------

const MAXN = 72;
const MAXK = 40;
const pref = new Uint8Array((MAXN + 1) * (MAXK + 1));
const suff = new Uint8Array((MAXN + 1) * (MAXK + 1));
const cntA = new Uint32Array((MAXN + 1) * (MAXK + 1));
const fillPre = new Int32Array(MAXN + 1); // fillPre[i+1]-fillPre[i] = line[i] !== E
const empPre = new Int32Array(MAXN + 1); // empPre[i+1]-empPre[i] = line[i] !== F

function segFillable(a: number, b: number): boolean {
  return fillPre[b + 1] - fillPre[a] === b - a + 1;
}

function solveLine(line: Int8Array, clue: number[], forced: Int8Array): boolean {
  const n = line.length;
  const k = clue.length;
  const stride = k + 1;
  for (let i = 0; i < n; i++) {
    fillPre[i + 1] = fillPre[i] + (line[i] !== E ? 1 : 0);
    empPre[i + 1] = empPre[i] + (line[i] !== F ? 1 : 0);
  }
  // pref[i][j]: first j blocks placeable in cells [0..i).
  for (let j = 0; j <= k; j++) pref[j] = j === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    const base = i * stride;
    const prev = (i - 1) * stride;
    pref[base] = line[i - 1] !== F && pref[prev] === 1 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (line[i - 1] !== F && pref[prev + j] === 1) v = 1;
      else {
        const b = clue[j - 1]!;
        if (b <= i) {
          const s = i - b;
          // Block j-1 starts at 0 only when it is the first block (j === 1).
          if (
            segFillable(s, i - 1) &&
            (s === 0
              ? j === 1
              : line[s - 1] !== F && pref[(s - 1) * stride + j - 1] === 1)
          ) {
            v = 1;
          }
        }
      }
      pref[base + j] = v;
    }
  }
  if (pref[n * stride + k] !== 1) return false;
  // suff[i][j]: blocks j..k-1 placeable in cells [i..n).
  for (let j = 0; j <= k; j++) suff[n * stride + j] = j === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * stride;
    const next = (i + 1) * stride;
    suff[base + k] = line[i] !== F && suff[next + k] === 1 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = 0;
      if (line[i] !== F && suff[next + j] === 1) v = 1;
      else {
        const b = clue[j]!;
        const e = i + b;
        if (e <= n && segFillable(i, e - 1)) {
          if (e === n) v = j + 1 === k ? 1 : 0;
          else if (line[e] !== F && suff[(e + 1) * stride + j + 1] === 1) v = 1;
        }
      }
      suff[base + j] = v;
    }
  }
  // Per-cell forced values.
  for (let p = 0; p < n; p++) {
    if (line[p] !== U) {
      forced[p] = U;
      continue;
    }
    // Possibly filled: some block j covers p.
    let canFill = false;
    for (let j = 0; j < k && !canFill; j++) {
      const b = clue[j]!;
      const sMin = Math.max(0, p - b + 1);
      const sMax = Math.min(p, n - b);
      for (let s = sMin; s <= sMax; s++) {
        const e = s + b;
        if (!segFillable(s, e - 1)) continue;
        if (s !== 0 && !(line[s - 1] !== F && pref[(s - 1) * stride + j] === 1)) continue;
        if (s === 0 && j !== 0) continue;
        if (e === n) {
          if (j + 1 === k) {
            canFill = true;
            break;
          }
        } else if (line[e] !== F && suff[(e + 1) * stride + j + 1] === 1) {
          canFill = true;
          break;
        }
      }
    }
    // Possibly empty: blocks split around p.
    let canEmpty = false;
    if (line[p] !== F) {
      for (let j = 0; j <= k; j++) {
        if (pref[p * stride + j] === 1 && suff[(p + 1) * stride + j] === 1) {
          canEmpty = true;
          break;
        }
      }
    }
    if (canFill && !canEmpty) forced[p] = F;
    else if (canEmpty && !canFill) forced[p] = E;
    else if (!canFill && !canEmpty) return false;
    else forced[p] = U;
  }
  return true;
}

// Count consistent placements of a line, capped at cap+1 (cap+1 means "> cap").
function countPlacements(line: Int8Array, clue: number[], cap: number): number {
  const n = line.length;
  const k = clue.length;
  const stride = k + 1;
  const lim = cap + 1;
  for (let i = 0; i < n; i++) {
    fillPre[i + 1] = fillPre[i] + (line[i] !== E ? 1 : 0);
    empPre[i + 1] = empPre[i] + (line[i] !== F ? 1 : 0);
  }
  for (let j = 0; j <= k; j++) cntA[j] = j === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    const base = i * stride;
    const prev = (i - 1) * stride;
    cntA[base] = line[i - 1] !== F ? cntA[prev] : 0;
    for (let j = 1; j <= k; j++) {
      let v = line[i - 1] !== F ? cntA[prev + j] : 0;
      const b = clue[j - 1]!;
      if (b <= i) {
        const s = i - b;
        if (
          segFillable(s, i - 1) &&
          (s === 0 || (line[s - 1] !== F && cntA[(s - 1) * stride + j - 1] > 0))
        ) {
          v += s === 0 ? (j === 1 ? 1 : 0) : cntA[(s - 1) * stride + j - 1];
          if (v > cap) v = lim;
        }
      }
      cntA[base + j] = v > cap ? lim : v;
    }
  }
  return cntA[n * stride + k];
}

// Enumerate all consistent placements of a line (as arrays of filled positions),
// up to `limit` placements. Assumes countPlacements(line, clue, limit) <= limit.
function enumPlacements(
  line: Int8Array,
  clue: number[],
  limit: number,
  out: number[][],
): void {
  const n = line.length;
  const k = clue.length;
  const filled: number[] = [];
  const rec = (j: number, pos: number): void => {
    if (out.length >= limit) return;
    if (j === k) {
      // Remaining cells must be empty-able.
      for (let i = pos; i < n; i++) if (line[i] === F) return;
      out.push(filled.slice());
      return;
    }
    const b = clue[j]!;
    // Block j starts at s; cells [pos..s) must be empty-able, cell s-1 separator.
    const minSpanAfter = clue.slice(j + 1).reduce((a, c) => a + c + 1, 0);
    for (let s = pos; s + b + minSpanAfter <= n; s++) {
      if (s > pos && line[s - 1] === F) break; // separator cell filled: no later start works either? No: later s shifts separator; continue.
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === F) { ok = false; break; }
      if (!ok) break; // a filled cell before s blocks all later starts too (it would sit in the gap)
      for (let i = s; i < s + b; i++) if (line[i] === E) { ok = false; break; }
      if (!ok) continue;
      if (s + b < n && line[s + b] === F) continue; // separator after block filled
      for (let i = s; i < s + b; i++) filled.push(i);
      rec(j + 1, s + b + 1);
      filled.length -= b;
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (mulberry32). Fixed seeds only: two runs on the same set
// make the same choices, so outputs stay byte-identical. Randomization is
// essential on near-unconstrained random puzzles, where a fixed search order
// thrashes; restarts with a fresh random stream explore different paths.
// ---------------------------------------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return (): number => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashSeed(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

// ---------------------------------------------------------------------------
// Solver state for one puzzle.
// ---------------------------------------------------------------------------

interface Solver {
  p: Puzzle;
  grid: Int8Array; // h*w, row-major
  // scratch
  lineBuf: Int8Array;
  forcedBuf: Int8Array;
  queue: number[];
  inQueue: Uint8Array;
  nodes: number; // line solves performed in the current attempt
  budget: number; // max line solves per attempt for this puzzle
  exhausted: boolean;
  rng: () => number; // deterministic random stream for this puzzle
}

function makeSolver(p: Puzzle): Solver {
  const n = Math.max(p.w, p.h);
  return {
    p,
    grid: new Int8Array(p.w * p.h),
    lineBuf: new Int8Array(n),
    forcedBuf: new Int8Array(n),
    queue: [],
    inQueue: new Uint8Array(p.h + p.w),
    nodes: 0,
    budget: 0,
    exhausted: false,
    rng: mulberry32(hashSeed(p.id + ':' + p.w + 'x' + p.h)),
  };
}

function lineId(isRow: boolean, idx: number, h: number): number {
  return isRow ? idx : h + idx;
}

function enqueue(s: Solver, id: number): void {
  if (s.inQueue[id] === 0) {
    s.inQueue[id] = 1;
    s.queue.push(id);
  }
}

// Extract a line into lineBuf; returns its length.
function extractLine(s: Solver, isRow: boolean, idx: number): number {
  const { p, grid, lineBuf } = s;
  if (isRow) {
    const off = idx * p.w;
    for (let i = 0; i < p.w; i++) lineBuf[i] = grid[off + i]!;
    return p.w;
  }
  for (let i = 0; i < p.h; i++) lineBuf[i] = grid[i * p.w + idx]!;
  return p.h;
}

// Apply forced cells of a solved line; enqueue affected perpendicular lines.
// Returns false on internal inconsistency (should not happen).
function applyForced(s: Solver, isRow: boolean, idx: number, n: number): boolean {
  const { p, grid, lineBuf, forcedBuf } = s;
  for (let i = 0; i < n; i++) {
    const f = forcedBuf[i]!;
    if (f === U || lineBuf[i] !== U) continue;
    if (isRow) {
      grid[idx * p.w + i] = f;
      enqueue(s, lineId(false, i, p.h));
    } else {
      grid[i * p.w + idx] = f;
      enqueue(s, lineId(true, i, p.h));
    }
  }
  return true;
}

// Propagate to a fixed point from the current queue. Returns false on contradiction.
function propagate(s: Solver): boolean {
  const { p } = s;
  let head = 0;
  while (head < s.queue.length) {
    const id = s.queue[head++]!;
    s.inQueue[id] = 0;
    const isRow = id < p.h;
    const idx = isRow ? id : id - p.h;
    const n = extractLine(s, isRow, idx);
    s.nodes++;
    if (s.nodes > s.budget) {
      s.exhausted = true;
      return false;
    }
    const ok = solveLine(
      s.lineBuf.subarray(0, n),
      isRow ? p.rows[idx]! : p.cols[idx]!,
      s.forcedBuf,
    );
    if (!ok) return false;
    applyForced(s, isRow, idx, n);
  }
  s.queue.length = 0;
  return true;
}

function countUnknown(s: Solver): number {
  let c = 0;
  for (let i = 0; i < s.grid.length; i++) if (s.grid[i] === U) c++;
  return c;
}

function gridSolved(s: Solver): boolean {
  return countUnknown(s) === 0;
}

// Verify a fully decided grid against every clue.
function verifyGrid(s: Solver): boolean {
  const { p, grid } = s;
  const clueOf = (cells: number[]): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === F) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.h; y++) {
    const row: number[] = [];
    for (let x = 0; x < p.w; x++) row.push(grid[y * p.w + x]!);
    if (!same(clueOf(row), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.w; x++) {
    const col: number[] = [];
    for (let y = 0; y < p.h; y++) col.push(grid[y * p.w + x]!);
    if (!same(clueOf(col), p.cols[x]!)) return false;
  }
  return true;
}

// Pick the branching line: among lines with the fewest unknown cells, the one
// with the fewest consistent placements > 1. Returns {isRow, idx, count} or
// null when no line has unknowns (solved) — placement counts are only computed
// for the tied lines, keeping node cost low.
function pickBranchLine(s: Solver): { isRow: boolean; idx: number; count: number } | null {
  const { p } = s;
  const CAP = 64;
  // First pass: fewest unknown cells per line (cheap scan).
  let minUnknown = Infinity;
  const countUnknownLine = (isRow: boolean, idx: number): number => {
    const n = extractLine(s, isRow, idx);
    let u = 0;
    for (let i = 0; i < n; i++) if (s.lineBuf[i] === U) u++;
    return u;
  };
  for (let y = 0; y < p.h; y++) {
    const u = countUnknownLine(true, y);
    if (u > 0 && u < minUnknown) minUnknown = u;
  }
  for (let x = 0; x < p.w; x++) {
    const u = countUnknownLine(false, x);
    if (u > 0 && u < minUnknown) minUnknown = u;
  }
  if (minUnknown === Infinity) return null;
  // Second pass: placement counts only among lines tied for fewest unknowns.
  let best: { isRow: boolean; idx: number; count: number } | null = null;
  const consider = (isRow: boolean, idx: number): void => {
    const n = extractLine(s, isRow, idx);
    let u = 0;
    for (let i = 0; i < n; i++) if (s.lineBuf[i] === U) u++;
    if (u !== minUnknown) return;
    const clue = isRow ? p.rows[idx]! : p.cols[idx]!;
    const c = countPlacements(s.lineBuf.subarray(0, n), clue, CAP);
    if (c <= 1) return;
    if (best === null || c < best.count) best = { isRow, idx, count: c };
  };
  for (let y = 0; y < p.h; y++) {
    consider(true, y);
    if (best !== null && best.count === 2) return best;
  }
  for (let x = 0; x < p.w; x++) {
    consider(false, x);
    if (best !== null && best.count === 2) return best;
  }
  return best;
}

// Trial-assign one cell and propagate on a scratch copy of the state.
// Returns 'ok' | 'contra' | 'solved' | 'exhausted'. On 'solved' the solved grid
// is kept; otherwise the solver state is restored. Consumes budget like any
// other propagation, so probing stays inside the deterministic work budget.
function tryCell(s: Solver, pos: number, value: number): 'ok' | 'contra' | 'solved' | 'exhausted' {
  const savedGrid = s.grid.slice();
  const savedQueue = s.queue.slice();
  const savedInQueue = s.inQueue.slice();
  const w = s.p.w;
  const y = Math.floor(pos / w);
  const x = pos % w;
  s.grid[pos] = value;
  enqueue(s, lineId(true, y, s.p.h));
  enqueue(s, lineId(false, x, s.p.h));
  const ok = propagate(s);
  let r: 'ok' | 'contra' | 'solved' | 'exhausted';
  if (!ok) r = s.exhausted ? 'exhausted' : 'contra';
  else r = gridSolved(s) ? 'solved' : 'ok';
  if (r !== 'solved') {
    s.grid.set(savedGrid);
    s.queue = savedQueue;
    s.inQueue.set(savedInQueue);
  }
  return r;
}

// One probing round: try both values of each candidate cell (unknown cells of
// the most constrained lines). A value that contradicts forces the opposite.
// Returns 'solved' | 'contra' | 'exhausted' | 'progress' | 'none'.
function probeRound(s: Solver): 'solved' | 'contra' | 'exhausted' | 'progress' | 'none' {
  const { p } = s;
  // Collect candidate cells from the most constrained lines.
  const lineUnknowns: { isRow: boolean; idx: number; u: number }[] = [];
  for (let y = 0; y < p.h; y++) {
    const n = extractLine(s, true, y);
    let u = 0;
    for (let i = 0; i < n; i++) if (s.lineBuf[i] === U) u++;
    if (u > 0) lineUnknowns.push({ isRow: true, idx: y, u });
  }
  for (let x = 0; x < p.w; x++) {
    const n = extractLine(s, false, x);
    let u = 0;
    for (let i = 0; i < n; i++) if (s.lineBuf[i] === U) u++;
    if (u > 0) lineUnknowns.push({ isRow: false, idx: x, u });
  }
  if (lineUnknowns.length === 0) return 'none';
  lineUnknowns.sort((a, b) => a.u - b.u);
  const candidates: number[] = [];
  const seen = new Set<number>();
  for (const ln of lineUnknowns) {
    if (candidates.length >= 40) break;
    if (ln.u > 12 && ln !== lineUnknowns[0]) continue;
    const n = extractLine(s, ln.isRow, ln.idx);
    for (let i = 0; i < n; i++) {
      if (s.lineBuf[i] !== U) continue;
      const pos = ln.isRow ? ln.idx * p.w + i : i * p.w + ln.idx;
      if (seen.has(pos)) continue;
      seen.add(pos);
      candidates.push(pos);
      if (candidates.length >= 40) break;
    }
  }
  let forcedAny = false;
  for (const pos of candidates) {
    if (s.grid[pos] !== U) continue;
    const y = Math.floor(pos / p.w);
    const x = pos % p.w;
    const rF = tryCell(s, pos, F);
    if (rF === 'solved') return 'solved';
    if (rF === 'exhausted') return 'exhausted';
    if (rF === 'contra') {
      s.grid[pos] = E;
      enqueue(s, lineId(true, y, p.h));
      enqueue(s, lineId(false, x, p.h));
      if (!propagate(s)) return s.exhausted ? 'exhausted' : 'contra';
      if (gridSolved(s)) return verifyGrid(s) ? 'solved' : 'contra';
      forcedAny = true;
      continue;
    }
    const rE = tryCell(s, pos, E);
    if (rE === 'solved') return 'solved';
    if (rE === 'exhausted') return 'exhausted';
    if (rE === 'contra') {
      s.grid[pos] = F;
      enqueue(s, lineId(true, y, p.h));
      enqueue(s, lineId(false, x, p.h));
      if (!propagate(s)) return s.exhausted ? 'exhausted' : 'contra';
      if (gridSolved(s)) return verifyGrid(s) ? 'solved' : 'contra';
      forcedAny = true;
    }
  }
  return forcedAny ? 'progress' : 'none';
}

// Probing depth: probe at DFS nodes up to this depth (0 = root only).
const PROBE_MAX_DEPTH = 2;

// Depth-first search. Returns 'solved' | 'exhausted' | 'unsat'.
// Operates on solver state `s` (grid mutated in place, restored on backtrack).
function dfs(s: Solver, depth: number): 'solved' | 'exhausted' | 'unsat' {
  if (!propagate(s)) {
    if (s.exhausted) return 'exhausted';
    return 'unsat';
  }
  if (gridSolved(s)) return verifyGrid(s) ? 'solved' : 'unsat';
  if (s.exhausted) return 'exhausted';
  if (depth > 600) return 'exhausted'; // safety; placement branches keep depth low
  if (DEBUG && depth === 0) {
    console.error(`root ${s.p.id} unknowns=${countUnknown(s)} nodes=${s.nodes}`);
  }

  // Probing: trial assignments that contradict force the opposite value.
  if (depth <= PROBE_MAX_DEPTH) {
    for (let round = 0; round < 3; round++) {
      const pr = probeRound(s);
      if (DEBUG) console.error(`  probe d=${depth} round=${round} -> ${pr} unknowns=${countUnknown(s)} nodes=${s.nodes}`);
      if (pr === 'solved') return 'solved';
      if (pr === 'contra') return 'unsat';
      if (pr === 'exhausted') return 'exhausted';
      if (pr === 'none') break;
      if (!propagate(s)) return s.exhausted ? 'exhausted' : 'unsat';
      if (gridSolved(s)) return verifyGrid(s) ? 'solved' : 'unsat';
    }
  }

  const branch = pickBranchLine(s);
  if (branch === null) return gridSolved(s) ? 'solved' : 'unsat';
  const { p } = s;
  const n = extractLine(s, branch.isRow, branch.idx);
  const clue = branch.isRow ? p.rows[branch.idx]! : p.cols[branch.idx]!;

  if (branch.count <= 32) {
    // Branch over whole placements of the line, in deterministic random order.
    const placements: number[][] = [];
    enumPlacements(s.lineBuf.subarray(0, n), clue, 33, placements);
    if (placements.length === 0) return 'unsat';
    for (let i = placements.length - 1; i > 0; i--) {
      const j = Math.floor(s.rng() * (i + 1));
      const tmp = placements[i]!;
      placements[i] = placements[j]!;
      placements[j] = tmp;
    }
    for (const pl of placements) {
      const saved = s.grid.slice();
      // Set the whole line from this placement.
      const filledSet = new Set(pl);
      if (branch.isRow) {
        for (let i = 0; i < n; i++) {
          if (s.grid[branch.idx * p.w + i] === U) {
            s.grid[branch.idx * p.w + i] = filledSet.has(i) ? F : E;
            enqueue(s, lineId(false, i, p.h));
          }
        }
      } else {
        for (let i = 0; i < n; i++) {
          if (s.grid[i * p.w + branch.idx] === U) {
            s.grid[i * p.w + branch.idx] = filledSet.has(i) ? F : E;
            enqueue(s, lineId(true, i, p.h));
          }
        }
      }
      const r = dfs(s, depth + 1);
      if (r === 'solved' || r === 'exhausted') return r;
      s.grid.set(saved);
      s.queue.length = 0;
      s.inQueue.fill(0);
    }
    return 'unsat';
  }

  // Single-cell branch on a random unknown cell of the chosen line.
  const unknownCells: number[] = [];
  for (let i = 0; i < n; i++) if (s.lineBuf[i] === U) unknownCells.push(i);
  if (unknownCells.length === 0) return 'unsat';
  const cell = unknownCells[Math.floor(s.rng() * unknownCells.length)]!;
  // Value order: majority-first usually, minority-first sometimes (randomized).
  const savedLine = s.lineBuf.slice(0, n);
  savedLine[cell] = F;
  const fillCount = countPlacements(savedLine, clue, 1 << 20);
  savedLine[cell] = E;
  const emptyCount = countPlacements(savedLine, clue, 1 << 20);
  let order = fillCount >= emptyCount ? [F, E] : [E, F];
  if (s.rng() < 0.25) order = [order[1]!, order[0]!];
  for (const v of order) {
    const saved = s.grid.slice();
    if (branch.isRow) {
      s.grid[branch.idx * p.w + cell] = v;
      // A guessed value shrinks this line's placements too: reprocess both lines.
      enqueue(s, lineId(false, cell, p.h));
      enqueue(s, lineId(true, branch.idx, p.h));
    } else {
      s.grid[cell * p.w + branch.idx] = v;
      enqueue(s, lineId(true, cell, p.h));
      enqueue(s, lineId(false, branch.idx, p.h));
    }
    const r = dfs(s, depth + 1);
    if (r === 'solved' || r === 'exhausted') return r;
    s.grid.set(saved);
    s.queue.length = 0;
    s.inQueue.fill(0);
  }
  return 'unsat';
}

// Solve one puzzle with DFS and randomized restarts. Returns the solver (grid
// holds the solution when solved) and total nodes spent.
function solvePuzzle(s: Solver, totalBudget: number): { solved: boolean; nodes: number } {
  const { p } = s;
  const attemptBudget = Math.max(8000, Math.floor(totalBudget / 5));
  let spent = 0;
  let attempts = 0;
  for (;;) {
    attempts++;
    s.grid.fill(U);
    s.nodes = 0;
    s.exhausted = false;
    s.queue.length = 0;
    s.inQueue.fill(0);
    for (let y = 0; y < p.h; y++) enqueue(s, lineId(true, y, p.h));
    for (let x = 0; x < p.w; x++) enqueue(s, lineId(false, x, p.h));
    s.budget = Math.min(attemptBudget, totalBudget - spent);
    if (s.budget <= 0) break;
    const r = dfs(s, 0);
    spent += s.nodes;
    if (DEBUG) {
      console.error(
        `${p.id} dfs attempt=${attempts} result=${r} nodes=${s.nodes} spent=${spent}/${totalBudget}`,
      );
    }
    if (r === 'solved') return { solved: true, nodes: spent };
    if (r === 'unsat') return { solved: false, nodes: spent }; // truly no solution (cannot happen: planted grid exists)
    if (spent >= totalBudget) break;
  }
  return { solved: false, nodes: spent };
}

function gridText(s: Solver): string {
  const { p, grid } = s;
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === F ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// Total deterministic work budget (line solves) for the whole set, split by
// area across puzzles, smallest first; unused budget rolls forward. Per-puzzle
// caps by size class: small puzzles solve in a few hundred nodes, mid-size
// ones get headroom, and the 60-70 puzzles get only a token DFS budget (this
// search cannot crack near-unconstrained random puzzles of that size, so
// burning the wall on them would only risk the whole run).
const TOTAL_BUDGET = 300000;

function puzzleCap(area: number): number {
  if (area < 800) return 8000;
  if (area <= 2500) return 60000;
  return 25000;
}

function main(): void {
  const ids = readdirSync(IN_DIR).sort();
  const puzzles: Puzzle[] = ids.map((id) =>
    parsePuzzle(id, readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8')),
  );
  puzzles.sort((a, b) => a.area - b.area);
  const totalArea = puzzles.reduce((a, p) => a + p.area, 0);
  let extra = 0;
  for (const p of puzzles) {
    const share = Math.max(2000, Math.floor((TOTAL_BUDGET * p.area) / totalArea));
    const budget = Math.min(share + extra, puzzleCap(p.area));
    const s = makeSolver(p);
    const { solved, nodes } = solvePuzzle(s, budget);
    extra = solved ? Math.max(0, budget - nodes) : 0;
    if (DEBUG) {
      console.error(
        `${p.id} ${p.w}x${p.h} result=${solved ? 'solved' : 'failed'} nodes=${nodes} budget=${budget} extra=${extra}`,
      );
    }
    mkdirSync(join(OUT_DIR, p.id), { recursive: true });
    writeFileSync(join(OUT_DIR, p.id, 'solution.txt'), gridText(s));
  }
}

main();
