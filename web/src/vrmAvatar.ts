import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { VRMHumanBoneName, VRMLoaderPlugin, VRMUtils, type VRM } from "@pixiv/three-vrm";
import { solveElbow } from "./avatar.ts";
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
const ELBOW_POLE = new THREE.Vector3(0.3, -1, -0.2).normalize();
const FOREARM_TWIST_SHARE = 0.6;
const FINGER_BEND = [1.55, 1.7, 1.2];
const FINGER_FAN = [0.22, 0.06, -0.1, -0.22];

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
  private yMap: { signer: number; model: number }[];
  private thumbRest: THREE.Vector3;
  private time = 0;
  private nextBlink = 2;
  private weights: Record<string, number> = { angry: 0, surprised: 0, blink: 0 };
  private headNod = 0;
  private headShake = 0;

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
    this.setArm("left", this.solveArm(pose.left));
    this.setArm("right", this.mirrorArm(this.solveArm(pose.right)));
  }

  /** Advances blinking, breathing, facial grammar and spring bones (hair). */
  update(dt: number, nmm?: Nmm) {
    this.time += dt;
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
    return new THREE.Vector3(p[0] * this.xScale, y, this.shoulder.z + 0.02 + p[2] * 0.8);
  }

  private solveArm(p: ResolvedPose): ArmPose {
    const target = this.toModel(p.pos);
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

/** Rotation whose local +X points along `dir` and local +Y as close to `up` as possible. */
function frame(dir: THREE.Vector3, up: THREE.Vector3): THREE.Quaternion {
  const x = dir.clone();
  const y = up.clone();
  y.sub(x.clone().multiplyScalar(y.dot(x))).normalize();
  const z = new THREE.Vector3().crossVectors(x, y);
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}

