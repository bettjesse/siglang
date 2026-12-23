import * as THREE from "three";

/** Closest points between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection 5.1.9). */
export function closestSegments(p1: THREE.Vector3, q1: THREE.Vector3, p2: THREE.Vector3, q2: THREE.Vector3) {
  const d1 = q1.clone().sub(p1);
  const d2 = q2.clone().sub(p2);
  const r = p1.clone().sub(p2);
  const a = d1.dot(d1);
  const e = d2.dot(d2);
  const f = d2.dot(r);
  const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
  let s: number;
  let t: number;
  if (a <= 1e-12 && e <= 1e-12) {
    s = t = 0;
  } else if (a <= 1e-12) {
    s = 0;
    t = clamp01(f / e);
  } else {
    const c = d1.dot(r);
    if (e <= 1e-12) {
      t = 0;
      s = clamp01(-c / a);
    } else {
      const b = d1.dot(d2);
      const denom = a * e - b * b;
      s = denom > 1e-12 ? clamp01((b * f - c * e) / denom) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp01(-c / a);
      } else if (t > 1) {
        t = 1;
        s = clamp01((b - c) / a);
      }
    }
  }
  const a1 = p1.clone().addScaledVector(d1, s);
  const a2 = p2.clone().addScaledVector(d2, t);
  return { a: a1, b: a2, dist: a1.distanceTo(a2) };
}

export interface Capsule {
  from: THREE.Vector3;
  to: THREE.Vector3;
}

/**
 * How far to move each capsule so they end up at least `minDist` apart (axis to axis), split evenly.
 * Returns the offset for `second`; apply the negation to `first`. Zero when already clear.
 */
export function separation(first: Capsule, second: Capsule, minDist: number): THREE.Vector3 {
  const { a, b, dist } = closestSegments(first.from, first.to, second.from, second.to);
  if (dist >= minDist) return new THREE.Vector3();
  let n = b.clone().sub(a);
  if (n.lengthSq() < 1e-8) {
    // Axes touch: separate across both axes, or (if parallel) perpendicular to them, preferring up.
    const d1 = first.to.clone().sub(first.from);
    n = d1.clone().cross(second.to.clone().sub(second.from));
    if (n.lengthSq() < 1e-8) {
      n = new THREE.Vector3(0, 1, 0).addScaledVector(d1, -d1.y / Math.max(d1.lengthSq(), 1e-8));
      if (n.lengthSq() < 1e-8) n.set(0, 0, 1);
    }
    const apart = second.from.clone().sub(first.from);
    if (n.dot(apart) < 0 || (Math.abs(n.dot(apart)) < 1e-6 && n.y < 0)) n.negate();
  }
  return n.normalize().multiplyScalar((minDist - dist) / 2);
}

const CELL = 0.02;

interface Column {
  front: number;
  back: number;
}

/**
 * Coarse body volume: for each 2 cm (width, height) column, the front and back of the mesh.
 * Built from the avatar's vertices in rest pose; `include` filters out the arms.
 */
export class BodyProfile {
  private cols = new Map<number, Column>();

  constructor(points: Iterable<THREE.Vector3>, include: (p: THREE.Vector3) => boolean = () => true) {
    const raw = new Map<number, Column>();
    const rows = new Map<number, Set<number>>();
    for (const p of points) {
      if (!include(p)) continue;
      const iy = Math.round(p.y / CELL);
      const ix = Math.round(p.x / CELL);
      const c = raw.get(key(ix, iy));
      if (c) {
        c.front = Math.max(c.front, p.z);
        c.back = Math.min(c.back, p.z);
      } else {
        raw.set(key(ix, iy), { front: p.z, back: p.z });
      }
      let row = rows.get(iy);
      if (!row) rows.set(iy, (row = new Set()));
      row.add(ix);
    }
    // Large triangles leave columns with few or no vertices: fill gaps within each row from the
    // nearest neighbour, then take the extent of each 3x3 neighbourhood.
    for (const [iy, row] of rows) {
      const xs = [...row].sort((m, n) => m - n);
      for (let ix = xs[0]; ix <= xs[xs.length - 1]; ix++) {
        if (row.has(ix)) continue;
        for (let r = 1; ; r++) {
          const near = raw.get(key(ix - r, iy)) ?? raw.get(key(ix + r, iy));
          if (near) {
            raw.set(key(ix, iy), { ...near });
            break;
          }
        }
      }
    }
    for (const k of raw.keys()) {
      const iy = Math.round(k / ROW);
      const ix = k - iy * ROW;
      let front = -Infinity;
      let back = Infinity;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const n = raw.get(key(ix + dx, iy + dy));
          if (n) {
            front = Math.max(front, n.front);
            back = Math.min(back, n.back);
          }
        }
      }
      this.cols.set(k, { front, back });
    }
  }

  /**
   * How far `p` would have to move forward (+z) to be in front of the body; 0 if it is outside.
   * Blends neighbouring columns so the answer changes smoothly as a hand moves.
   */
  depth(p: THREE.Vector3): number {
    const fx = p.x / CELL;
    const fy = p.y / CELL;
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    let w = 0;
    let front = 0;
    let back = 0;
    for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
      const c = this.cols.get(key(x0 + dx, y0 + dy));
      if (!c) continue;
      const cw = (dx ? fx - x0 : 1 - (fx - x0)) * (dy ? fy - y0 : 1 - (fy - y0));
      w += cw;
      front += c.front * cw;
      back += c.back * cw;
    }
    if (w < 1e-6) return 0;
    front /= w;
    back /= w;
    if (p.z <= back || p.z >= front) return 0;
    // Fade out toward the silhouette, where only some of the neighbouring columns are body.
    return (front - p.z) * w;
  }
}

const ROW = 1024;
const key = (ix: number, iy: number) => iy * ROW + ix;
