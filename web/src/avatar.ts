import * as THREE from "three";
import type { ResolvedPose } from "./timeline.ts";
import type { Vec3 } from "./types.ts";

const SKIN = new THREE.MeshStandardMaterial({ color: 0x8d5a3b, roughness: 0.6 });
const SHIRT = new THREE.MeshStandardMaterial({ color: 0x1f6f8b, roughness: 0.8 });
const DARK = new THREE.MeshStandardMaterial({ color: 0x1b1b1b, roughness: 0.5 });
const WHITE = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.3 });

const SHOULDER: Vec3 = [0.19, 1.42, 0];
const UPPER_ARM = 0.28;
const FOREARM = 0.26;
// Wrist to knuckles along the hand.
const KNUCKLE_Y = 0.088;
const ELBOW_POLE = new THREE.Vector3(0.6, -1, -0.35).normalize();

const UP = new THREE.Vector3(0, 1, 0);

/** Places a unit-height cylinder so it spans from a to b. */
function span(mesh: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3) {
  const d = new THREE.Vector3().subVectors(b, a);
  mesh.position.copy(a).addScaledVector(d, 0.5);
  mesh.scale.set(1, d.length(), 1);
  mesh.quaternion.setFromUnitVectors(UP, d.normalize());
}

/** Analytic two-bone IK: returns the elbow position for a wrist target. */
export function solveElbow(shoulder: THREE.Vector3, target: THREE.Vector3, a: number, b: number, pole: THREE.Vector3) {
  const toT = new THREE.Vector3().subVectors(target, shoulder);
  const d = THREE.MathUtils.clamp(toT.length(), Math.abs(a - b) + 1e-3, a + b - 1e-3);
  const n = toT.normalize();
  const wrist = shoulder.clone().addScaledVector(n, d);
  const x = (a * a - b * b + d * d) / (2 * d);
  const h = Math.sqrt(Math.max(0, a * a - x * x));
  const bend = pole.clone().addScaledVector(n, -pole.dot(n)).normalize();
  const elbow = shoulder.clone().addScaledVector(n, x).addScaledVector(bend, h);
  return { elbow, wrist };
}

interface Finger {
  joints: THREE.Group[];
}

class Hand {
  readonly root = new THREE.Group();
  private fingers: Finger[] = [];
  private thumb: Finger;

  constructor() {
    const palm = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.085, 0.026), SKIN);
    palm.position.y = 0.045;
    this.root.add(palm);

    const xs = [-0.027, -0.009, 0.009, 0.027];
    const lens = [[0.04, 0.025, 0.02], [0.044, 0.028, 0.022], [0.041, 0.026, 0.02], [0.032, 0.02, 0.018]];
    xs.forEach((x, i) => {
      const f = this.chain(lens[i], 0.0085);
      f.joints[0].position.set(x, KNUCKLE_Y, 0);
      this.root.add(f.joints[0]);
      this.fingers.push(f);
    });
    this.thumb = this.chain([0.035, 0.03, 0.025], 0.01);
    this.thumb.joints[0].position.set(-0.03, 0.02, 0.01);
    this.root.add(this.thumb.joints[0]);
  }

  private chain(lens: number[], r: number): Finger {
    const joints: THREE.Group[] = [];
    let parent: THREE.Object3D | undefined;
    for (const len of lens) {
      const j = new THREE.Group();
      const seg = new THREE.Mesh(new THREE.CapsuleGeometry(r, len - r, 4, 8), SKIN);
      seg.position.y = len / 2;
      j.add(seg);
      if (parent) {
        j.position.y = (parent.userData.len as number);
        parent.add(j);
      }
      j.userData.len = len;
      joints.push(j);
      parent = j;
    }
    return { joints };
  }

  apply(p: ResolvedPose) {
    const s = p.shape;
    const maxBend = [1.55, 1.7, 1.2];
    const fan = [0.22, 0.06, -0.1, -0.22];
    this.fingers.forEach((f, i) => {
      f.joints.forEach((j, k) => (j.rotation.x = s.fingers[i][k] * maxBend[k]));
      f.joints[0].rotation.z = s.spread * fan[i];
    });
    const [t0, t1, t2] = this.thumb.joints;
    const open = 0.5 + s.thumbOut * 0.8;
    t0.rotation.set(s.thumb * 0.8, 0, THREE.MathUtils.lerp(open, -0.45, s.thumb));
    t1.rotation.x = s.thumb * 0.5;
    t2.rotation.x = s.thumb * 0.6;
  }
}

/** One arm built in signer space; the right arm is mirrored by its parent group. */
class Arm {
  readonly root = new THREE.Group();
  private upper: THREE.Mesh;
  private fore: THREE.Mesh;
  private elbowBall: THREE.Mesh;
  private hand = new Hand();
  private shoulder = new THREE.Vector3(...SHOULDER);

  constructor() {
    const cyl = (r: number) => new THREE.Mesh(new THREE.CylinderGeometry(r, r * 0.9, 1, 12), SHIRT);
    this.upper = cyl(0.045);
    this.fore = cyl(0.035);
    this.fore.material = SKIN;
    this.elbowBall = new THREE.Mesh(new THREE.SphereGeometry(0.038, 12, 8), SKIN);
    const shoulderBall = new THREE.Mesh(new THREE.SphereGeometry(0.055, 16, 12), SHIRT);
    shoulderBall.position.copy(this.shoulder);
    this.root.add(this.upper, this.fore, this.elbowBall, shoulderBall, this.hand.root);
  }

  apply(p: ResolvedPose) {
    const target = new THREE.Vector3(...p.pos);
    // `pos` may place the knuckle rather than the wrist (HandPose.at).
    if (p.knuckle) target.sub(new THREE.Vector3(0, KNUCKLE_Y * p.knuckle, 0).applyQuaternion(p.rot));
    const { elbow, wrist } = solveElbow(this.shoulder, target, UPPER_ARM, FOREARM, ELBOW_POLE);
    span(this.upper, this.shoulder, elbow);
    span(this.fore, elbow, wrist);
    this.elbowBall.position.copy(elbow);
    this.hand.root.position.copy(wrist);
    this.hand.root.quaternion.copy(p.rot);
    this.hand.apply(p);
  }
}

export class Avatar {
  readonly root = new THREE.Group();
  private right = new Arm();
  private left = new Arm();

  constructor() {
    const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.15, 0.32, 8, 16), SHIRT);
    torso.scale.set(1.2, 1, 0.65);
    torso.position.y = 1.2;
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.05, 0.12, 12), SKIN);
    neck.position.y = 1.5;
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.11, 32, 24), SKIN);
    head.scale.set(0.9, 1.1, 0.95);
    head.position.y = 1.65;
    const hair = new THREE.Mesh(new THREE.SphereGeometry(0.113, 32, 16, 0, Math.PI * 2, 0, Math.PI / 2.2), DARK);
    hair.scale.copy(head.scale);
    hair.position.copy(head.position).add(new THREE.Vector3(0, 0.01, -0.005));
    const face = new THREE.Group();
    face.position.copy(head.position);
    for (const sx of [-1, 1]) {
      const eye = new THREE.Mesh(new THREE.SphereGeometry(0.016, 12, 8), WHITE);
      eye.position.set(sx * 0.037, 0.02, 0.092);
      const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.008, 8, 6), DARK);
      pupil.position.set(sx * 0.037, 0.02, 0.106);
      const brow = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.006, 0.006), DARK);
      brow.position.set(sx * 0.037, 0.048, 0.1);
      face.add(eye, pupil, brow);
    }
    const mouth = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.007, 0.006), DARK);
    mouth.position.set(0, -0.05, 0.098);
    face.add(mouth);
    const hips = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.16, 0.2, 16), DARK);
    hips.scale.z = 0.65;
    hips.position.y = 0.93;

    const rightSide = new THREE.Group();
    rightSide.scale.x = -1; // avatar's right hand appears on the viewer's left
    rightSide.add(this.right.root);
    const leftSide = new THREE.Group();
    leftSide.add(this.left.root);

    this.root.add(torso, neck, head, hair, face, hips, rightSide, leftSide);
  }

  apply(pose: { right: ResolvedPose; left: ResolvedPose }) {
    this.right.apply(pose.right);
    this.left.apply(pose.left);
  }

  /** The procedural avatar has no face rig; facial grammar is VRM-only. */
  update(_dt: number, _nmm?: string) {}
}
