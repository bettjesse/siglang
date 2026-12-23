import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { VRMHumanBoneName, VRMLoaderPlugin, VRMUtils, type VRM } from "@pixiv/three-vrm";
import { solveElbow } from "./avatar.ts";
import { BodyProfile, separation } from "./collide.ts";
import type { ResolvedPose, ResolvedShape } from "./timeline.ts";

export type Nmm = "brow-down" | "brow-up" | "head-shake" | "head-nod";

/*
 * Sign data is authored in "signer space" for the procedural avatar (see types.ts): metres,
 * x mirrored per hand (x > 0 = toward that hand's own side), shoulder at (0.19, 1.42, 0).
 * We solve each arm as a LEFT arm in that mirrored space on the VRM's normalized rig
 * (rest = T-pose, identity rotations, model facing +Z), then mirror the result for the right arm.
 */

// Vertical anchors: where body landmarks of the procedural avatar the signs were authored on
// (shoulders 1.42, chin ~1.53, eyes ~1.67) sit on the loaded model. Sign positions are wrist
// positions, so matching bodies (not "contact points") keeps fingers clear of the face.
const Y_ANCHORS: { signer: number; ref: "hand" | "shoulder" | "chin" | "eyes" }[] = [
  { signer: 0.92, ref: "hand" },
  { signer: 1.42, ref: "shoulder" },
  { signer: 1.53, ref: "chin" },
  { signer: 1.67, ref: "eyes" },
];
const SIGNER_SHOULDER_X = 0.19;
// From the chin up, sideways positions are measured against the head (half its width, ear to ear), so a
// hand beside the head stays beside it whatever the model's head size. Between shoulders and chin the two blend.
const SIGNER_HEAD_HALF = 0.1;
const SIGNER_SHOULDER_Y = 1.42;
const SIGNER_CHIN_Y = 1.53;

/** Signer-space x at signer-space height y -> model x. */
export function sidewaysToModel(x: number, y: number, xScale: number, headHalf: number): number {
  const byBody = x * xScale;
  const out = Math.abs(x) - SIGNER_HEAD_HALF;
  const byHead = Math.sign(x) * (out <= 0 ? (Math.abs(x) / SIGNER_HEAD_HALF) * headHalf : headHalf + out * xScale);
  const nearHead = Math.min(1, Math.max(0, (y - SIGNER_SHOULDER_Y) / (SIGNER_CHIN_Y - SIGNER_SHOULDER_Y)));
  return byBody + nearHead * (byHead - byBody);
}
const ELBOW_POLE = new THREE.Vector3(0.3, -1, -0.2).normalize();
const FOREARM_TWIST_SHARE = 0.6;
const FINGER_BEND = [1.55, 1.7, 1.2];
const FINGER_FAN = [0.22, 0.06, -0.1, -0.22];
// Collision proxies (metres): hands and forearms are capsules around their bones.
const HAND_RADIUS = 0.016;
const FOREARM_RADIUS = 0.035;
const BODY_CLEARANCE = 0.012;
// Points along the forearm checked against the body, as fractions of the way from wrist to elbow.
const FOREARM_PROBES = [0.25, 0.5];
const CONSTRAINT_PASSES = 3;
// Corrections ease in and out over roughly this time constant instead of snapping (seconds).
const CORRECTION_EASE = 0.06;

const Y = new THREE.Vector3(0, 1, 0);
const Z = new THREE.Vector3(0, 0, 1);

// Our hand frame (fingers +Y, palm normal +Z, thumb -X) -> VRM left hand bone frame
// (fingers +X, palm normal -Y, thumb +Z).
const HAND_FRAME = new THREE.Quaternion().setFromRotationMatrix(
  new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, -1), new THREE.Vector3(-1, 0, 0)),
);

const FINGERS = ["Index", "Middle", "Ring", "Little"] as const;
const SEGMENTS = ["Proximal", "Intermediate", "Distal"] as const;

/** Mirror a rotation across the YZ plane (left side <-> right side). */
const mirrorQ = (q: THREE.Quaternion) => new THREE.Quaternion(q.x, -q.y, -q.z, q.w);

/** Where a hand is headed this frame, in model space (right hand already mirrored to its real side). */
interface HandTarget {
  wrist: THREE.Vector3;
  /** Knuckles and fingertips, relative to the wrist. */
  knuckles: THREE.Vector3;
  tips: THREE.Vector3;
}

interface ArmPose {
  upper: THREE.Quaternion;
  lower: THREE.Quaternion;
  hand: THREE.Quaternion;
  fingers: Map<string, THREE.Quaternion>; // bone suffix (e.g. "IndexProximal") -> local rotation
}

export class VrmAvatar {
  readonly root: THREE.Object3D;
  private shoulder: THREE.Vector3; // left upper arm, model space
  private upperLen: number;
  private foreLen: number;
  private xScale: number;
  private headHalf: number; // half the head's width at eye height
  private yMap: { signer: number; model: number }[];
  private thumbRest: THREE.Vector3;
  private palmLen: number;
  private fingerLen: number;
  private body: BodyProfile;
  private time = 0;
  private nextBlink = 2;
  private weights: Record<string, number> = { angry: 0, surprised: 0, blink: 0 };
  private headNod = 0;
  private headShake = 0;
  private lastDt = 1 / 60;
  private correction = { left: new THREE.Vector3(), right: new THREE.Vector3() };

  private vrm: VRM;

  private constructor(vrm: VRM) {
    this.vrm = vrm;
    this.root = vrm.scene;
    const pos = (name: VRMHumanBoneName) => {
      const node = vrm.humanoid.getNormalizedBoneNode(name);
      if (!node) throw new Error(`avatar is missing bone ${name}`);
      return node.getWorldPosition(new THREE.Vector3());
    };
    vrm.scene.updateMatrixWorld(true);
    this.shoulder = pos("leftUpperArm");
    const elbow = pos("leftLowerArm");
    const wrist = pos("leftHand");
    this.upperLen = this.shoulder.distanceTo(elbow);
    this.foreLen = elbow.distanceTo(wrist);
    this.xScale = this.shoulder.x / SIGNER_SHOULDER_X;
    this.thumbRest = pos("leftThumbProximal").sub(pos("leftThumbMetacarpal")).normalize();
    const knuckle = pos("leftMiddleProximal");
    this.palmLen = wrist.distanceTo(knuckle);
    this.fingerLen = knuckle.distanceTo(pos("leftMiddleDistal")) + 0.02;
    // Arms stick out sideways in the rest T-pose, so a width limit inside the shoulders leaves the body.
    // It also leaves out the hips, which hands at rest brush against.
    const torsoHalfWidth = this.shoulder.x * 0.8;
    this.body = new BodyProfile(meshPoints(vrm.scene), (p) => Math.abs(p.x) < torsoHalfWidth);

    const head = pos("head");
    const eyeNode = vrm.humanoid.getNormalizedBoneNode("leftEye");
    const eyeY = eyeNode ? eyeNode.getWorldPosition(new THREE.Vector3()).y : head.y + 0.06;
    const faceUnit = eyeY - head.y; // base of skull to eyes
    const refs = {
      hand: this.shoulder.y - (this.upperLen + this.foreLen) * 0.98,
      shoulder: this.shoulder.y,
      chin: head.y - faceUnit * 0.5,
      eyes: eyeY,
    };
    this.yMap = Y_ANCHORS.map((a) => ({ signer: a.signer, model: refs[a.ref] }));
    this.headHalf = 0;
    for (const p of meshPoints(vrm.scene)) {
      if (Math.abs(p.y - eyeY) < 0.03) this.headHalf = Math.max(this.headHalf, Math.abs(p.x));
    }
  }

  static async load(url: string, onProgress?: (fraction: number) => void): Promise<VrmAvatar> {
    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    const gltf = await loader.loadAsync(url, (e) => {
      if (e.lengthComputable && e.total) onProgress?.(e.loaded / e.total);
    });
    const vrm = gltf.userData.vrm as VRM | undefined;
    if (!vrm) throw new Error(`${url} is not a VRM file`);
    VRMUtils.removeUnnecessaryVertices(gltf.scene);
    VRMUtils.combineSkeletons(gltf.scene);
    VRMUtils.rotateVRM0(vrm);
    vrm.scene.traverse((o) => (o.frustumCulled = false));
    return new VrmAvatar(vrm);
  }

  /** Eye height, for camera framing. */
  get eyeHeight(): number {
    return this.yMap[this.yMap.length - 1].model;
  }

  lookAt(target: THREE.Object3D) {
    if (this.vrm.lookAt) this.vrm.lookAt.target = target;
  }

  apply(pose: { right: ResolvedPose; left: ResolvedPose }) {
    // Hand-authored signs and the straight paths between them can put a hand inside the body or the
    // other hand; nudge the wrist targets apart before solving the arms.
    const left = this.handTarget(pose.left, false);
    const right = this.handTarget(pose.right, true);
    const wanted = { left: left.wrist.clone(), right: right.wrist.clone() };
    for (let i = 0; i < CONSTRAINT_PASSES; i++) {
      this.separate(left, right);
      this.keepInFront(left, false);
      this.keepInFront(right, true);
    }
    const follow = 1 - Math.exp(-this.lastDt / CORRECTION_EASE);
    for (const side of ["left", "right"] as const) {
      const h = side === "left" ? left : right;
      this.correction[side].lerp(h.wrist.sub(wanted[side]), follow);
      h.wrist.copy(wanted[side]).add(this.correction[side]);
    }
    this.setArm("left", this.solveArm(left.wrist, pose.left));
    this.setArm("right", this.mirrorArm(this.solveArm(mirrorX(right.wrist), pose.right)));
  }

  /** Advances blinking, breathing, facial grammar and spring bones (hair). */
  update(dt: number, nmm?: Nmm) {
    this.time += dt;
    if (dt > 0) this.lastDt = dt;
    const ease = 1 - Math.exp(-dt * 8);
    const approach = (key: string, target: number) => (this.weights[key] += (target - this.weights[key]) * ease);

    approach("angry", nmm === "brow-down" ? 0.3 : 0);
    approach("surprised", nmm === "brow-up" ? 0.45 : 0);
    this.headNod += ((nmm === "head-nod" ? 1 : 0) - this.headNod) * ease;
    this.headShake += ((nmm === "head-shake" ? 1 : 0) - this.headShake) * ease;

    if (this.time > this.nextBlink) this.nextBlink = this.time + 2.5 + Math.random() * 3;
    const sinceBlink = this.time - (this.nextBlink - 2.5);
    this.weights.blink = sinceBlink >= 0 && sinceBlink < 0.15 ? Math.sin((sinceBlink / 0.15) * Math.PI) : 0;

    const em = this.vrm.expressionManager;
    if (em) for (const [k, v] of Object.entries(this.weights)) em.setValue(k, v);

    const h = this.vrm.humanoid;
    const neck = h.getNormalizedBoneNode("neck");
    const head = h.getNormalizedBoneNode("head");
    const tilt = (nmm === "brow-up" ? -0.08 : nmm === "brow-down" ? 0.06 : 0);
    if (head) {
      head.rotation.set(
        tilt + this.headNod * 0.18 * Math.sin(this.time * 2 * Math.PI * 2.2),
        this.headShake * 0.3 * Math.sin(this.time * 2 * Math.PI * 2.5),
        0,
      );
    }
    if (neck) neck.rotation.x = tilt * 0.5;
    const chest = h.getNormalizedBoneNode("upperChest") ?? h.getNormalizedBoneNode("chest");
    if (chest) chest.rotation.x = Math.sin(this.time * 1.6) * 0.012;

    this.vrm.update(dt);
  }

  // ---- mapping and solving ----

  private toModel(p: [number, number, number]): THREE.Vector3 {
    const m = this.yMap;
    let y: number;
    if (p[1] <= m[0].signer) {
      y = m[0].model + (p[1] - m[0].signer);
    } else if (p[1] >= m[m.length - 1].signer) {
      y = m[m.length - 1].model + (p[1] - m[m.length - 1].signer);
    } else {
      const i = m.findIndex((a) => a.signer >= p[1]);
      const a = m[i - 1];
      const b = m[i];
      y = a.model + ((p[1] - a.signer) / (b.signer - a.signer)) * (b.model - a.model);
    }
    return new THREE.Vector3(sidewaysToModel(p[0], p[1], this.xScale, this.headHalf), y, this.shoulder.z + 0.02 + p[2] * 0.8);
  }

  private handTarget(p: ResolvedPose, mirrored: boolean): HandTarget {
    const wrist = this.toModel(p.pos);
    const handW = p.rot.clone().multiply(HAND_FRAME);
    // Hand bone frame: fingers +X, palm toward -Y. Fingers bend toward the palm side.
    const along = new THREE.Vector3(1, 0, 0).applyQuaternion(handW);
    const palmward = new THREE.Vector3(0, -1, 0).applyQuaternion(handW);
    const avg = (j: number) => p.shape.fingers.reduce((sum, f) => sum + f[j], 0) / 4;
    const bend = avg(0) * FINGER_BEND[0] + avg(1) * FINGER_BEND[1] * 0.5;
    const knuckles = along.clone().multiplyScalar(this.palmLen);
    if (p.knuckle) wrist.addScaledVector(knuckles, -p.knuckle); // `pos` placed the knuckle, not the wrist
    const tips = knuckles.clone().add(
      along.multiplyScalar(Math.cos(bend)).addScaledVector(palmward, Math.sin(bend)).multiplyScalar(this.fingerLen * (1 - 0.3 * avg(2))),
    );
    if (mirrored) for (const v of [wrist, knuckles, tips]) v.x = -v.x;
    return { wrist, knuckles, tips };
  }

  /** Keeps the hands, and the forearms, from passing through each other. */
  private separate(left: HandTarget, right: HandTarget) {
    const bones = (h: HandTarget) => {
      const k = h.wrist.clone().add(h.knuckles);
      return [{ from: h.wrist, to: k }, { from: k, to: h.wrist.clone().add(h.tips) }];
    };
    let hands = new THREE.Vector3();
    for (const a of bones(left)) {
      for (const b of bones(right)) {
        const push = separation(a, b, 2 * HAND_RADIUS);
        if (push.lengthSq() > hands.lengthSq()) hands = push;
      }
    }
    left.wrist.sub(hands);
    right.wrist.add(hands);

    const leftElbow = solveElbow(this.shoulder, left.wrist, this.upperLen, this.foreLen, ELBOW_POLE).elbow;
    const rightElbow = mirrorX(solveElbow(this.shoulder, mirrorX(right.wrist), this.upperLen, this.foreLen, ELBOW_POLE).elbow);
    const arms = separation({ from: leftElbow, to: left.wrist }, { from: rightElbow, to: right.wrist }, 2 * FOREARM_RADIUS);
    left.wrist.sub(arms);
    right.wrist.add(arms);
  }

  /** Moves a hand forward until the wrist, palm, fingertips and forearm are clear of the body. */
  private keepInFront(h: HandTarget, mirrored: boolean) {
    const points = [h.wrist, h.wrist.clone().addScaledVector(h.knuckles, 0.5), h.wrist.clone().add(h.knuckles), h.wrist.clone().add(h.tips)];
    // Probe a little behind each point so the push grows smoothly from zero at BODY_CLEARANCE out.
    let push = Math.max(...points.map((pt) => this.body.depth(pt.clone().setZ(pt.z - BODY_CLEARANCE))));
    // A hand reaching across the chest can clear it while its forearm cuts through. Moving the wrist
    // forward moves a point partway to the elbow by less, so it needs a bigger push.
    const solved = solveElbow(this.shoulder, mirrored ? mirrorX(h.wrist) : h.wrist, this.upperLen, this.foreLen, ELBOW_POLE).elbow;
    const elbow = mirrored ? mirrorX(solved) : solved;
    for (const toElbow of FOREARM_PROBES) {
      const pt = h.wrist.clone().lerp(elbow, toElbow);
      push = Math.max(push, this.body.depth(pt.setZ(pt.z - FOREARM_RADIUS)) / (1 - toElbow));
    }
    h.wrist.z += push;
  }

  private solveArm(target: THREE.Vector3, p: ResolvedPose): ArmPose {
    const { elbow, wrist } = solveElbow(this.shoulder, target, this.upperLen, this.foreLen, ELBOW_POLE);
    const upperDir = elbow.clone().sub(this.shoulder).normalize();
    const foreDir = wrist.clone().sub(elbow).normalize();

    // Elbow hinge: in the T-pose the forearm flexes toward +Z, i.e. about the bone's -Y axis,
    // so the bones' local +Y must point along -(upper x fore).
    let up = new THREE.Vector3().crossVectors(upperDir, foreDir);
    if (up.lengthSq() < 1e-4) up = new THREE.Vector3().crossVectors(upperDir, Z);
    up.normalize().negate();

    const upperW = frame(upperDir, up);
    let lowerW = frame(foreDir, up);
    const handW = p.rot.clone().multiply(HAND_FRAME);

    // Let the forearm carry part of the wrist's roll so the wrist doesn't look wrung.
    const rel = lowerW.clone().invert().multiply(handW);
    const twist = new THREE.Quaternion(rel.x, 0, 0, rel.w);
    if (twist.lengthSq() > 1e-8) {
      twist.normalize();
      lowerW = lowerW.multiply(new THREE.Quaternion().slerp(twist, FOREARM_TWIST_SHARE));
    }

    return {
      upper: upperW,
      lower: upperW.clone().invert().multiply(lowerW),
      hand: lowerW.clone().invert().multiply(handW),
      fingers: this.solveFingers(p.shape),
    };
  }

  private solveFingers(s: ResolvedShape): Map<string, THREE.Quaternion> {
    const out = new Map<string, THREE.Quaternion>();
    FINGERS.forEach((finger, i) => {
      SEGMENTS.forEach((seg, j) => {
        const curl = new THREE.Quaternion().setFromAxisAngle(Z, -s.fingers[i][j] * FINGER_BEND[j]);
        if (j === 0) {
          const fan = new THREE.Quaternion().setFromAxisAngle(Y, -s.spread * FINGER_FAN[i]);
          curl.premultiply(fan);
        }
        out.set(finger + seg, curl);
      });
    });

    // Thumb: yaw from alongside the index (0) to perpendicular (thumbOut 1), then across/under the palm.
    const yaw = THREE.MathUtils.lerp(0.35, 1.45, s.thumbOut) - s.thumb * 1.1;
    const dip = s.thumb * 0.7;
    const dir = new THREE.Vector3(Math.cos(yaw) * Math.cos(dip), -Math.sin(dip), Math.sin(yaw) * Math.cos(dip));
    out.set("ThumbMetacarpal", new THREE.Quaternion().setFromUnitVectors(this.thumbRest, dir.normalize()));
    const flexAxis = new THREE.Vector3().crossVectors(this.thumbRest, new THREE.Vector3(0, -1, 0)).normalize();
    out.set("ThumbProximal", new THREE.Quaternion().setFromAxisAngle(flexAxis, s.thumb * 0.5));
    out.set("ThumbDistal", new THREE.Quaternion().setFromAxisAngle(flexAxis, s.thumb * 0.7));
    return out;
  }

  private mirrorArm(a: ArmPose): ArmPose {
    const fingers = new Map<string, THREE.Quaternion>();
    for (const [k, q] of a.fingers) fingers.set(k, mirrorQ(q));
    return { upper: mirrorQ(a.upper), lower: mirrorQ(a.lower), hand: mirrorQ(a.hand), fingers };
  }

  private setArm(side: "left" | "right", a: ArmPose) {
    const h = this.vrm.humanoid;
    const set = (bone: string, q: THREE.Quaternion) => h.getNormalizedBoneNode(`${side}${bone}` as VRMHumanBoneName)?.quaternion.copy(q);
    set("UpperArm", a.upper);
    set("LowerArm", a.lower);
    set("Hand", a.hand);
    for (const [k, q] of a.fingers) set(k, q);
  }
}

const mirrorX = (v: THREE.Vector3) => new THREE.Vector3(-v.x, v.y, v.z);

/** Every vertex of the avatar's meshes, in model space, as currently posed. */
function* meshPoints(root: THREE.Object3D): Generator<THREE.Vector3> {
  const meshes: THREE.Mesh[] = [];
  root.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh);
  });
  for (const m of meshes) {
    const n = m.geometry.getAttribute("position").count;
    for (let i = 0; i < n; i++) yield m.localToWorld(m.getVertexPosition(i, new THREE.Vector3()));
  }
}

/** Rotation whose local +X points along `dir` and local +Y as close to `up` as possible. */
function frame(dir: THREE.Vector3, up: THREE.Vector3): THREE.Quaternion {
  const x = dir.clone();
  const y = up.clone();
  y.sub(x.clone().multiplyScalar(y.dot(x))).normalize();
  const z = new THREE.Vector3().crossVectors(x, y);
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}

