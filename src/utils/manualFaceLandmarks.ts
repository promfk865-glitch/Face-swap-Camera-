import type { NormalizedLandmark } from '@mediapipe/tasks-vision';

export interface ManualFacePins {
  leftEye: { x: number; y: number };
  rightEye: { x: number; y: number };
  nose: { x: number; y: number };
  mouth: { x: number; y: number };
}

let canonicalTemplate: Array<{ x: number; y: number; z: number }> | null = null;

/**
 * Registers a clean 478-point frontal MediaPipe landmark template captured from bundled portraits
 * so manual 4-pin face calibration matches the exact vertex indices of FaceMeshTriangulation.
 */
export function registerCanonicalFaceTemplate(landmarks: NormalizedLandmark[]) {
  if (landmarks.length >= 468 && !canonicalTemplate) {
    canonicalTemplate = landmarks.map((lm) => ({ x: lm.x, y: lm.y, z: lm.z }));
  }
}

export function getCanonicalEyeMidpoint(
  tpl: Array<{ x: number; y: number; z: number }>,
): { lx: number; ly: number; rx: number; ry: number; mx: number; my: number; nx: number; ny: number } {
  const lx = ((tpl[33]?.x ?? 0.36) + (tpl[133]?.x ?? 0.43)) * 0.5;
  const ly = ((tpl[33]?.y ?? 0.42) + (tpl[133]?.y ?? 0.42)) * 0.5;
  const rx = ((tpl[362]?.x ?? 0.57) + (tpl[263]?.x ?? 0.64)) * 0.5;
  const ry = ((tpl[362]?.y ?? 0.42) + (tpl[263]?.y ?? 0.42)) * 0.5;
  const mx = ((tpl[13]?.x ?? 0.5) + (tpl[14]?.x ?? 0.5)) * 0.5;
  const my = ((tpl[13]?.y ?? 0.66) + (tpl[14]?.y ?? 0.68)) * 0.5;
  const nx = tpl[4]?.x ?? 0.5;
  const ny = tpl[4]?.y ?? 0.55;
  return { lx, ly, rx, ry, mx, my, nx, ny };
}

/**
 * Fallback mathematical frontal face mesh template if called before a portrait finishes preloading.
 */
function buildFallbackCanonicalTemplate(): Array<{ x: number; y: number; z: number }> {
  const pts: Array<{ x: number; y: number; z: number }> = new Array(478);
  for (let i = 0; i < 478; i++) {
    pts[i] = { x: 0.5, y: 0.5, z: 0 };
  }
  // Anchor critical indices so similarity transform and oval/eye/lip regions behave cleanly
  pts[33] = { x: 0.34, y: 0.42, z: 0 };
  pts[133] = { x: 0.43, y: 0.42, z: 0 };
  pts[362] = { x: 0.57, y: 0.42, z: 0 };
  pts[263] = { x: 0.66, y: 0.42, z: 0 };
  pts[4] = { x: 0.50, y: 0.55, z: -0.04 };
  pts[168] = { x: 0.50, y: 0.42, z: -0.02 };
  pts[13] = { x: 0.50, y: 0.66, z: -0.02 };
  pts[14] = { x: 0.50, y: 0.68, z: -0.02 };
  pts[10] = { x: 0.50, y: 0.20, z: 0 };
  pts[152] = { x: 0.50, y: 0.85, z: 0 };
  pts[234] = { x: 0.24, y: 0.50, z: 0.05 };
  pts[454] = { x: 0.76, y: 0.50, z: 0.05 };
  return pts;
}

/**
 * Synthesizes a full 478-point NormalizedLandmark mesh from 4 user-placed pins
 * (Left Eye, Right Eye, Nose, Mouth) so images like masks, cartoons, or skulls warp smoothly.
 */
export function synthesizeLandmarksFromManualPins(pins: ManualFacePins): NormalizedLandmark[] {
  const tpl = canonicalTemplate ?? buildFallbackCanonicalTemplate();
  const ref = getCanonicalEyeMidpoint(tpl);

  // Ensure leftEye is visually left of rightEye (swap if user placed them reversed)
  const leftEye = pins.leftEye.x <= pins.rightEye.x ? pins.leftEye : pins.rightEye;
  const rightEye = pins.leftEye.x <= pins.rightEye.x ? pins.rightEye : pins.leftEye;

  const refEyeMidX = (ref.lx + ref.rx) * 0.5;
  const refEyeMidY = (ref.ly + ref.ry) * 0.5;
  const refEx = ref.rx - ref.lx;
  const refEy = ref.ry - ref.ly;
  const refEyeDist = Math.max(0.04, Math.hypot(refEx, refEy));
  const refAngle = Math.atan2(refEy, refEx);
  const refDownX = -Math.sin(refAngle);
  const refDownY = Math.cos(refAngle);
  const refMouthDist = Math.max(
    0.06,
    (ref.mx - refEyeMidX) * refDownX + (ref.my - refEyeMidY) * refDownY,
  );
  const refNoseDist = Math.max(
    0.03,
    (ref.nx - refEyeMidX) * refDownX + (ref.ny - refEyeMidY) * refDownY,
  );

  const userEyeMidX = (leftEye.x + rightEye.x) * 0.5;
  const userEyeMidY = (leftEye.y + rightEye.y) * 0.5;
  const userEx = rightEye.x - leftEye.x;
  const userEy = rightEye.y - leftEye.y;
  const userEyeDist = Math.max(0.04, Math.hypot(userEx, userEy));
  const userAngle = Math.atan2(userEy, userEx);
  const cosA = Math.cos(userAngle);
  const sinA = Math.sin(userAngle);
  const userRightX = cosA;
  const userRightY = sinA;
  const userDownX = -sinA;
  const userDownY = cosA;

  const hScale = userEyeDist / refEyeDist;
  const userMouthDist = Math.max(
    userEyeDist * 0.45,
    (pins.mouth.x - userEyeMidX) * userDownX + (pins.mouth.y - userEyeMidY) * userDownY,
  );
  const vScaleRaw = userMouthDist / refMouthDist;
  const vScale = Math.min(hScale * 1.55, Math.max(hScale * 0.65, vScaleRaw));

  // Subtle horizontal & vertical nose-offset alignment so custom drawings match pin centers tightly
  const refCos = Math.cos(-refAngle);
  const refSin = Math.sin(-refAngle);
  const userNoseU = (pins.nose.x - userEyeMidX) * userRightX + (pins.nose.y - userEyeMidY) * userRightY;
  const userNoseV = (pins.nose.x - userEyeMidX) * userDownX + (pins.nose.y - userEyeMidY) * userDownY;
  const expectedNoseV = refNoseDist * vScale;
  const noseOffsetU = userNoseU;
  const noseOffsetV = userNoseV - expectedNoseV;

  return tpl.map((pt) => {
    const dx = pt.x - refEyeMidX;
    const dy = pt.y - refEyeMidY;
    // Rotate canonical point into canonical eye-aligned axes
    const u = dx * refCos - dy * refSin;
    const v = dx * refSin + dy * refCos;

    // Weight nose shift strongest around mid-face (v near refNoseDist)
    const noseInfluence = Math.max(0, 1 - Math.abs(v - refNoseDist) / (refMouthDist * 1.1));
    const su = u * hScale + noseOffsetU * noseInfluence * 0.55;
    const sv = v * vScale + noseOffsetV * noseInfluence * 0.55;

    const fx = userEyeMidX + su * userRightX + sv * userDownX;
    const fy = userEyeMidY + su * userRightY + sv * userDownY;

    return {
      x: Math.min(0.995, Math.max(0.005, fx)),
      y: Math.min(0.995, Math.max(0.005, fy)),
      z: pt.z * hScale,
      visibility: 1,
    };
  });
}

export function defaultPinsForImage(): ManualFacePins {
  return {
    leftEye: { x: 0.36, y: 0.42 },
    rightEye: { x: 0.64, y: 0.42 },
    nose: { x: 0.50, y: 0.56 },
    mouth: { x: 0.50, y: 0.72 },
  };
}
