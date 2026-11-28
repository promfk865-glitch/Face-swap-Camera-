import { computeSideOcclusionWeights } from './faceDetectHelper';
import { INNER_LIP_RING, SKIN_SAMPLE_INDICES } from './faceMeshTriangulation';
import { getStaticMaskAsset, type MaskOverlayId } from './maskOverlay2d';

const CAM_VERTEX = `
  attribute vec2 aPos;
  attribute vec2 aUv;
  uniform vec4 uUvRect;
  varying vec2 vUv;
  void main() {
    vUv = aUv * uUvRect.zw + uUvRect.xy;
    gl_Position = vec4(aPos, 0.0, 1.0);
  }
`;

const CAM_FRAGMENT = `
  precision mediump float;
  uniform sampler2D uCamTex;
  varying vec2 vUv;
  void main() {
    gl_FragColor = texture2D(uCamTex, vUv);
  }
`;

const MOUTH_VERTEX = `
  attribute vec2 aPos;
  attribute float aEdge;
  varying float vEdge;
  void main() {
    vEdge = aEdge;
    gl_Position = vec4(aPos, 0.0, 1.0);
  }
`;

const MOUTH_FRAGMENT = `
  precision mediump float;
  uniform float uAlpha;
  varying float vEdge;
  void main() {
    vec3 deepCavity = vec3(0.055, 0.015, 0.025);
    vec3 lipShadow = vec3(0.14, 0.04, 0.055);
    vec3 col = mix(deepCavity, lipShadow, vEdge);
    gl_FragColor = vec4(col, uAlpha);
  }
`;

const MESH_VERTEX = `
  attribute vec2 aPos;
  attribute vec2 aUv;
  attribute float aAlpha;
  uniform vec4 uAtlasUvRect;
  varying vec2 vUv;
  varying float vAlpha;
  void main() {
    vUv = clamp(aUv, 0.0, 1.0) * uAtlasUvRect.zw + uAtlasUvRect.xy;
    vAlpha = aAlpha;
    gl_Position = vec4(aPos, 0.0, 1.0);
  }
`;

const MESH_FRAGMENT = `
  precision mediump float;
  uniform sampler2D uFaceTex;
  uniform float uOpacity;
  uniform vec3 uColorGain;
  varying vec2 vUv;
  varying float vAlpha;
  void main() {
    vec4 tex = texture2D(uFaceTex, vUv);
    vec3 matched = clamp(tex.rgb * uColorGain, 0.0, 1.0);
    gl_FragColor = vec4(matched, tex.a * vAlpha * uOpacity);
  }
`;

export interface FaceSwapDrawTarget {
  personKey: string;
  faceKey: string;
  faceImage: HTMLImageElement;
  srcLandmarks: Array<{ x: number; y: number }>;
  liveLandmarks: Array<{ x: number; y: number; z?: number }>;
  jawOpen: number;
  opacityScale?: number;
}

export interface CharacterAtlasPreloadEntry {
  faceKey: string;
  image: HTMLImageElement;
  srcLandmarks: Array<{ x: number; y: number }>;
}

interface CachedFaceAtlasEntry {
  faceKey: string;
  slotIndex: number;
  uvRect: Float32Array; // [offsetU, offsetV, scaleU, scaleV]
  uvBuf: WebGLBuffer;
  alphaBuf: WebGLBuffer;
  avgRgb: [number, number, number];
  lastUsedSeq: number;
}

interface CachedMaskAtlasEntry {
  uvRect: Float32Array;
}

function compileShader(gl: WebGLRenderingContext, type: number, src: string): WebGLShader {
  const s = gl.createShader(type)!;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  return s;
}

function createProgram(gl: WebGLRenderingContext, vSrc: string, fSrc: string): WebGLProgram {
  const prog = gl.createProgram()!;
  gl.attachShader(prog, compileShader(gl, gl.VERTEX_SHADER, vSrc));
  gl.attachShader(prog, compileShader(gl, gl.FRAGMENT_SHADER, fSrc));
  gl.linkProgram(prog);
  return prog;
}

function getSourceDimensions(source: TexImageSource): { w: number; h: number } {
  if (source instanceof HTMLVideoElement) {
    return { w: source.videoWidth, h: source.videoHeight };
  }
  if (source instanceof HTMLCanvasElement) {
    return { w: source.width, h: source.height };
  }
  if (source instanceof HTMLImageElement) {
    return { w: source.naturalWidth || source.width, h: source.naturalHeight || source.height };
  }
  return { w: (source as ImageBitmap).width ?? 0, h: (source as ImageBitmap).height ?? 0 };
}

function createFast2dCanvas(w = 1, h = 1): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D | null;
} {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx =
    canvas.getContext('2d', { alpha: false, desynchronized: true }) ??
    canvas.getContext('2d');
  return { canvas, ctx };
}

export class FaceWarpGlRenderer {
  private displayCanvas: HTMLCanvasElement;
  private displayCtx: CanvasRenderingContext2D | null;

  // Dedicated offscreen WebGL canvas (preserveDrawingBuffer: false avoids DOM compositor copies)
  private glCanvas: HTMLCanvasElement;
  private gl: WebGLRenderingContext;

  // Ping-pong offscreen staging buffers to decouple video decode / MediaPipe readback from GL upload
  private swapBuffers: [HTMLCanvasElement, HTMLCanvasElement];
  private swapCtxs: [CanvasRenderingContext2D | null, CanvasRenderingContext2D | null];
  private activeSwapIdx = 0;

  private camProg: WebGLProgram;
  private mouthProg: WebGLProgram;
  private meshProg: WebGLProgram;

  // Cached uniform & attribute locations (eliminates per-frame driver lookups)
  private camLocs: {
    aPos: number;
    aUv: number;
    uUvRect: WebGLUniformLocation | null;
    uCamTex: WebGLUniformLocation | null;
  };
  private mouthLocs: {
    aPos: number;
    aEdge: number;
    uAlpha: WebGLUniformLocation | null;
  };
  private meshLocs: {
    aPos: number;
    aUv: number;
    aAlpha: number;
    uAtlasUvRect: WebGLUniformLocation | null;
    uFaceTex: WebGLUniformLocation | null;
    uOpacity: WebGLUniformLocation | null;
    uColorGain: WebGLUniformLocation | null;
  };

  private camTex: WebGLTexture;

  // Single GPU Texture Atlas for all character face images (4x4 slots)
  private atlasTex: WebGLTexture;
  private atlasSize: number;
  private atlasCols = 4;
  private atlasMaxSlots = 16;
  private atlasSlotSize: number;
  private atlasPad: number;
  private atlasInnerSize: number;
  private tileCanvas: HTMLCanvasElement;
  private tileCtx: CanvasRenderingContext2D | null;
  private faceCache = new Map<string, CachedFaceAtlasEntry>();
  private freeAtlasSlots: number[] = [];
  private atlasUseSeq = 0;
  private activeSingleFace: CachedFaceAtlasEntry | null = null;

  // Single GPU Texture Atlas for static 2D mask overlays (4x2 slots)
  private maskAtlasTex: WebGLTexture;
  private maskAtlasW: number;
  private maskAtlasH: number;
  private maskSlotSize: number;
  private maskAtlasCache = new Map<MaskOverlayId, CachedMaskAtlasEntry>();
  private maskTileCanvas: HTMLCanvasElement;
  private maskTileCtx: CanvasRenderingContext2D | null;
  private nextMaskSlot = 0;

  private quadPosBuf: WebGLBuffer;
  private quadUvBuf: WebGLBuffer;
  private meshPosBuf: WebGLBuffer;
  private meshIdxBuf: WebGLBuffer;
  private mouthPosBuf: WebGLBuffer;
  private mouthEdgeBuf: WebGLBuffer;
  private dynamicAlphaBuf: WebGLBuffer;
  private maskPosBuf: WebGLBuffer;
  private maskUvBuf: WebGLBuffer;

  // Reusable typed arrays for zero-GC per-frame rendering
  private quadPosArr = new Float32Array(8);
  private quadUvArr = new Float32Array(8);
  private fullUvRect = new Float32Array([0, 0, 1, 1]);
  private fanPosArr = new Float32Array((INNER_LIP_RING.length + 2) * 2);
  private fanEdgeArr = new Float32Array(INNER_LIP_RING.length + 2);
  private meshPosArr: Float32Array | null = null;
  private maskPosArr = new Float32Array(8);
  private maskUvArr = new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]);
  private dynamicAlphas: Float32Array | null = null;
  private triangleCount = 0;
  private defaultVertexAlphas: Float32Array | null = null;

  private sampleCanvas: HTMLCanvasElement;
  private sampleCtx: CanvasRenderingContext2D | null;
  private smoothedGainByPerson = new Map<string, [number, number, number]>();
  private lastGainSampleByPerson = new Map<string, number>();
  private disposed = false;

  constructor(canvas: HTMLCanvasElement) {
    this.displayCanvas = canvas;
    this.displayCtx =
      canvas.getContext('2d', { alpha: false, desynchronized: true }) ??
      canvas.getContext('2d');

    this.glCanvas = document.createElement('canvas');
    this.glCanvas.width = Math.max(1, canvas.width || 720);
    this.glCanvas.height = Math.max(1, canvas.height || 960);

    const gl = this.glCanvas.getContext('webgl', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
      desynchronized: true,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('WebGL unavailable');
    this.gl = gl;

    const swap0 = createFast2dCanvas(this.glCanvas.width, this.glCanvas.height);
    const swap1 = createFast2dCanvas(this.glCanvas.width, this.glCanvas.height);
    this.swapBuffers = [swap0.canvas, swap1.canvas];
    this.swapCtxs = [swap0.ctx, swap1.ctx];

    this.sampleCanvas = document.createElement('canvas');
    this.sampleCanvas.width = 64;
    this.sampleCanvas.height = 64;
    this.sampleCtx = this.sampleCanvas.getContext('2d', { willReadFrequently: true });

    this.camProg = createProgram(gl, CAM_VERTEX, CAM_FRAGMENT);
    this.mouthProg = createProgram(gl, MOUTH_VERTEX, MOUTH_FRAGMENT);
    this.meshProg = createProgram(gl, MESH_VERTEX, MESH_FRAGMENT);

    this.camLocs = {
      aPos: gl.getAttribLocation(this.camProg, 'aPos'),
      aUv: gl.getAttribLocation(this.camProg, 'aUv'),
      uUvRect: gl.getUniformLocation(this.camProg, 'uUvRect'),
      uCamTex: gl.getUniformLocation(this.camProg, 'uCamTex'),
    };
    this.mouthLocs = {
      aPos: gl.getAttribLocation(this.mouthProg, 'aPos'),
      aEdge: gl.getAttribLocation(this.mouthProg, 'aEdge'),
      uAlpha: gl.getUniformLocation(this.mouthProg, 'uAlpha'),
    };
    this.meshLocs = {
      aPos: gl.getAttribLocation(this.meshProg, 'aPos'),
      aUv: gl.getAttribLocation(this.meshProg, 'aUv'),
      aAlpha: gl.getAttribLocation(this.meshProg, 'aAlpha'),
      uAtlasUvRect: gl.getUniformLocation(this.meshProg, 'uAtlasUvRect'),
      uFaceTex: gl.getUniformLocation(this.meshProg, 'uFaceTex'),
      uOpacity: gl.getUniformLocation(this.meshProg, 'uOpacity'),
      uColorGain: gl.getUniformLocation(this.meshProg, 'uColorGain'),
    };

    // TEXTURE0: dynamic camera/video frame texture
    this.camTex = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.camTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    // TEXTURE1: persistent 4x4 Character Face Texture Atlas
    const maxTexSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 2048;
    this.atlasSize = maxTexSize >= 2048 ? 2048 : 1024;
    this.atlasSlotSize = this.atlasSize / this.atlasCols;
    this.atlasPad = this.atlasSize >= 2048 ? 4 : 2;
    this.atlasInnerSize = this.atlasSlotSize - this.atlasPad * 2;
    for (let i = this.atlasMaxSlots - 1; i >= 0; i--) {
      this.freeAtlasSlots.push(i);
    }

    this.tileCanvas = document.createElement('canvas');
    this.tileCanvas.width = this.atlasSlotSize;
    this.tileCanvas.height = this.atlasSlotSize;
    this.tileCtx = this.tileCanvas.getContext('2d');

    this.atlasTex = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.atlasTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      this.atlasSize,
      this.atlasSize,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      null,
    );

    // TEXTURE2: persistent 4x2 Mask Overlay Texture Atlas
    this.maskSlotSize = maxTexSize >= 2048 ? 512 : 256;
    this.maskAtlasW = this.maskSlotSize * 4;
    this.maskAtlasH = this.maskSlotSize * 2;
    this.maskTileCanvas = document.createElement('canvas');
    this.maskTileCanvas.width = this.maskSlotSize;
    this.maskTileCanvas.height = this.maskSlotSize;
    this.maskTileCtx = this.maskTileCanvas.getContext('2d');

    this.maskAtlasTex = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.maskAtlasTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      this.maskAtlasW,
      this.maskAtlasH,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      null,
    );
    gl.activeTexture(gl.TEXTURE0);

    this.quadPosBuf = gl.createBuffer()!;
    this.quadUvBuf = gl.createBuffer()!;
    this.meshPosBuf = gl.createBuffer()!;
    this.meshIdxBuf = gl.createBuffer()!;
    this.mouthPosBuf = gl.createBuffer()!;
    this.mouthEdgeBuf = gl.createBuffer()!;
    this.dynamicAlphaBuf = gl.createBuffer()!;
    this.maskPosBuf = gl.createBuffer()!;
    this.maskUvBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.maskUvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.maskUvArr, gl.STATIC_DRAW);
  }

  /**
   * Copies the current video/camera source into the back offscreen staging canvas and swaps buffers,
   * keeping MediaPipe ROI extraction and WebGL texture upload decoupled from active video decoding.
   */
  stageSourceFrame(source: CanvasImageSource, width: number, height: number): HTMLCanvasElement {
    const w = Math.max(1, Math.round(width));
    const h = Math.max(1, Math.round(height));
    const idx = this.activeSwapIdx;
    const buf = this.swapBuffers[idx];
    if (buf.width !== w || buf.height !== h) {
      buf.width = w;
      buf.height = h;
    }
    const ctx = this.swapCtxs[idx];
    if (ctx) {
      ctx.drawImage(source, 0, 0, w, h);
    }
    this.activeSwapIdx = idx === 0 ? 1 : 0;
    return buf;
  }

  private ensureTargetSize(width: number, height: number) {
    const w = Math.max(1, Math.round(width));
    const h = Math.max(1, Math.round(height));
    if (this.glCanvas.width !== w || this.glCanvas.height !== h) {
      this.glCanvas.width = w;
      this.glCanvas.height = h;
    }
    if (this.displayCanvas.width !== w || this.displayCanvas.height !== h) {
      this.displayCanvas.width = w;
      this.displayCanvas.height = h;
    }
  }

  private presentOffscreenBuffer(width: number, height: number) {
    const ctx = this.displayCtx;
    if (!ctx) return;
    this.gl.flush();
    ctx.drawImage(this.glCanvas, 0, 0, width, height);
  }

  setTriangulation(indices: Uint16Array, vertexAlphas: Float32Array) {
    if (this.disposed) return;
    const gl = this.gl;
    this.triangleCount = indices.length;
    this.defaultVertexAlphas = vertexAlphas;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshIdxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
  }

  preloadCharacterAssets(entries: CharacterAtlasPreloadEntry[]) {
    if (this.disposed) return;
    for (const entry of entries) {
      if (entry.image && entry.srcLandmarks.length > 0) {
        this.getOrCreateFaceGl(entry.faceKey, entry.image, entry.srcLandmarks);
      }
    }
  }

  private allocateAtlasSlot(): number {
    if (this.freeAtlasSlots.length > 0) {
      return this.freeAtlasSlots.pop()!;
    }
    // Evict least-recently-used slot (skipping currently active single face if possible)
    let lruEntry: CachedFaceAtlasEntry | null = null;
    for (const entry of this.faceCache.values()) {
      if (entry === this.activeSingleFace && this.faceCache.size > 1) continue;
      if (!lruEntry || entry.lastUsedSeq < lruEntry.lastUsedSeq) {
        lruEntry = entry;
      }
    }
    if (lruEntry) {
      const slot = lruEntry.slotIndex;
      this.gl.deleteBuffer(lruEntry.uvBuf);
      this.gl.deleteBuffer(lruEntry.alphaBuf);
      this.faceCache.delete(lruEntry.faceKey);
      return slot;
    }
    return 0;
  }

  private uploadImageToAtlasSlot(image: HTMLImageElement, slotIndex: number): Float32Array {
    const gl = this.gl;
    const col = slotIndex % this.atlasCols;
    const row = Math.floor(slotIndex / this.atlasCols);
    const slotX = col * this.atlasSlotSize;
    const slotY = row * this.atlasSlotSize;
    const pad = this.atlasPad;
    const inner = this.atlasInnerSize;

    const ctx = this.tileCtx;
    if (ctx) {
      ctx.clearRect(0, 0, this.atlasSlotSize, this.atlasSlotSize);
      // Draw core face into padded region and extrude 1px outer borders to prevent atlas bleed
      ctx.drawImage(image, pad, pad, inner, inner);
      // Top & bottom edge clamp
      ctx.drawImage(this.tileCanvas, pad, pad, inner, 1, pad, 0, inner, pad);
      ctx.drawImage(this.tileCanvas, pad, pad + inner - 1, inner, 1, pad, pad + inner, inner, pad);
      // Left & right edge clamp
      ctx.drawImage(this.tileCanvas, pad, 0, 1, this.atlasSlotSize, 0, 0, pad, this.atlasSlotSize);
      ctx.drawImage(
        this.tileCanvas,
        pad + inner - 1,
        0,
        1,
        this.atlasSlotSize,
        pad + inner,
        0,
        pad,
        this.atlasSlotSize,
      );
    }

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.atlasTex);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      slotX,
      slotY,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      this.tileCanvas,
    );
    gl.activeTexture(gl.TEXTURE0);

    return new Float32Array([
      (slotX + pad) / this.atlasSize,
      (slotY + pad) / this.atlasSize,
      inner / this.atlasSize,
      inner / this.atlasSize,
    ]);
  }

  private getOrCreateFaceGl(
    faceKey: string,
    image: HTMLImageElement,
    srcLandmarks: Array<{ x: number; y: number }>,
  ): CachedFaceAtlasEntry {
    const existing = this.faceCache.get(faceKey);
    if (existing) {
      existing.lastUsedSeq = ++this.atlasUseSeq;
      return existing;
    }

    const gl = this.gl;
    const slotIndex = this.allocateAtlasSlot();
    const uvRect = this.uploadImageToAtlasSlot(image, slotIndex);

    const uvs = new Float32Array(srcLandmarks.length * 2);
    const alphas = new Float32Array(srcLandmarks.length);
    for (let i = 0; i < srcLandmarks.length; i++) {
      uvs[i * 2] = srcLandmarks[i].x;
      uvs[i * 2 + 1] = srcLandmarks[i].y;
      alphas[i] = this.defaultVertexAlphas?.[i] ?? 1.0;
    }

    const uvBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);

    const alphaBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, alphaBuf);
    gl.bufferData(gl.ARRAY_BUFFER, alphas, gl.STATIC_DRAW);

    const cached: CachedFaceAtlasEntry = {
      faceKey,
      slotIndex,
      uvRect,
      uvBuf,
      alphaBuf,
      avgRgb: this.sampleSkinRgb(image, srcLandmarks),
      lastUsedSeq: ++this.atlasUseSeq,
    };
    this.faceCache.set(faceKey, cached);
    return cached;
  }

  private getOrCreateMaskAtlasEntry(maskId: MaskOverlayId): CachedMaskAtlasEntry | null {
    if (maskId === 'none') return null;
    const existing = this.maskAtlasCache.get(maskId);
    if (existing) return existing;
    const asset = getStaticMaskAsset(maskId);
    if (!asset) return null;

    const slotIdx = Math.min(7, this.nextMaskSlot++);
    const col = slotIdx % 4;
    const row = Math.floor(slotIdx / 4);
    const slotX = col * this.maskSlotSize;
    const slotY = row * this.maskSlotSize;
    const pad = 2;
    const inner = this.maskSlotSize - pad * 2;

    const ctx = this.maskTileCtx;
    if (ctx) {
      ctx.clearRect(0, 0, this.maskSlotSize, this.maskSlotSize);
      ctx.drawImage(asset.canvas, pad, pad, inner, inner);
    }

    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.maskAtlasTex);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      slotX,
      slotY,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      this.maskTileCanvas,
    );
    gl.activeTexture(gl.TEXTURE0);

    const entry: CachedMaskAtlasEntry = {
      uvRect: new Float32Array([
        (slotX + pad) / this.maskAtlasW,
        (slotY + pad) / this.maskAtlasH,
        inner / this.maskAtlasW,
        inner / this.maskAtlasH,
      ]),
    };
    this.maskAtlasCache.set(maskId, entry);
    return entry;
  }

  invalidateFaceCache(faceKey: string) {
    const cached = this.faceCache.get(faceKey);
    if (cached) {
      if (this.activeSingleFace === cached) {
        this.activeSingleFace = null;
      }
      this.gl.deleteBuffer(cached.uvBuf);
      this.gl.deleteBuffer(cached.alphaBuf);
      this.freeAtlasSlots.push(cached.slotIndex);
      this.faceCache.delete(faceKey);
    }
  }

  setCharacterFace(image: HTMLImageElement, srcLandmarks: Array<{ x: number; y: number }>, faceKey = image.src) {
    if (this.disposed) return;
    this.activeSingleFace = this.getOrCreateFaceGl(faceKey, image, srcLandmarks);
    this.smoothedGainByPerson.delete('live');
    this.lastGainSampleByPerson.delete('live');
  }

  clearCharacterFace() {
    this.activeSingleFace = null;
  }

  private sampleSkinRgb(
    source: CanvasImageSource,
    landmarks: Array<{ x: number; y: number }>,
  ): [number, number, number] {
    const ctx = this.sampleCtx;
    if (!ctx) return [0.5, 0.45, 0.42];
    try {
      ctx.drawImage(source, 0, 0, 64, 64);
      const data = ctx.getImageData(0, 0, 64, 64).data;
      let r = 0, g = 0, b = 0, count = 0;
      for (const idx of SKIN_SAMPLE_INDICES) {
        const lm = landmarks[idx];
        if (!lm) continue;
        const px = Math.min(63, Math.max(0, Math.round(lm.x * 63)));
        const py = Math.min(63, Math.max(0, Math.round(lm.y * 63)));
        const off = (py * 64 + px) * 4;
        const sr = data[off] / 255;
        const sg = data[off + 1] / 255;
        const sb = data[off + 2] / 255;
        const lum = 0.299 * sr + 0.587 * sg + 0.114 * sb;
        // Skip dark hair / shadow outlier pixels that skew warm tint gain
        if (lum < 0.08) continue;
        r += sr;
        g += sg;
        b += sb;
        count++;
      }
      if (count === 0) return [0.5, 0.45, 0.42];
      return [
        Math.max(0.10, r / count),
        Math.max(0.10, g / count),
        Math.max(0.10, b / count),
      ];
    } catch {
      return [0.5, 0.45, 0.42];
    }
  }

  renderFrame(
    source: TexImageSource,
    width: number,
    height: number,
    mirrored: boolean,
    landmarks: Array<{ x: number; y: number; z?: number }> | null,
    jawOpen: number,
    opacity: number,
    maskOverlayId: MaskOverlayId = 'none',
  ) {
    if (this.disposed) return;
    const { w: srcW, h: srcH } = getSourceDimensions(source);
    if (srcW <= 0 || srcH <= 0) return;
    if (source instanceof HTMLVideoElement && source.readyState < 2) return;

    this.ensureTargetSize(width, height);
    const gl = this.gl;
    gl.viewport(0, 0, width, height);
    gl.clearColor(0.035, 0.043, 0.063, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const { ndcScaleX, ndcScaleY } = this.drawBackgroundFrame(source, srcW, srcH, width, height, mirrored);
    if (landmarks) {
      const single = this.activeSingleFace;
      if (single && this.triangleCount > 0) {
        this.bindAtlasForMeshBatch();
        this.drawWarpedFacePass(
          source,
          'live',
          single,
          landmarks,
          jawOpen,
          opacity,
          mirrored,
          ndcScaleX,
          ndcScaleY,
        );
      }

      if (maskOverlayId !== 'none') {
        this.drawStatic2dMaskPass(maskOverlayId, landmarks, srcW, srcH, mirrored, ndcScaleX, ndcScaleY);
      }
    }

    this.presentOffscreenBuffer(width, height);
  }

  renderMultiFaceFrame(
    source: TexImageSource,
    width: number,
    height: number,
    mirrored: boolean,
    targets: FaceSwapDrawTarget[],
    opacity: number,
    maskOverlayId: MaskOverlayId = 'none',
    maskLandmarksList: Array<Array<{ x: number; y: number; z?: number }>> = [],
  ) {
    if (this.disposed) return;
    const { w: srcW, h: srcH } = getSourceDimensions(source);
    if (srcW <= 0 || srcH <= 0) return;
    if (source instanceof HTMLVideoElement && source.readyState < 2) return;

    this.ensureTargetSize(width, height);
    const gl = this.gl;
    gl.viewport(0, 0, width, height);
    gl.clearColor(0.035, 0.043, 0.063, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const { ndcScaleX, ndcScaleY } = this.drawBackgroundFrame(source, srcW, srcH, width, height, mirrored);

    if (this.triangleCount > 0 && targets.length > 0) {
      // Ensure every character asset is in the atlas BEFORE setting mesh batch state
      const resolvedEntries: Array<{ target: FaceSwapDrawTarget; entry: CachedFaceAtlasEntry }> = [];
      for (const target of targets) {
        resolvedEntries.push({
          target,
          entry: this.getOrCreateFaceGl(target.faceKey, target.faceImage, target.srcLandmarks),
        });
      }

      this.bindAtlasForMeshBatch();
      for (const { target, entry } of resolvedEntries) {
        this.drawWarpedFacePass(
          source,
          target.personKey,
          entry,
          target.liveLandmarks,
          target.jawOpen,
          opacity * (target.opacityScale ?? 1.0),
          mirrored,
          ndcScaleX,
          ndcScaleY,
        );
      }
    }

    if (maskOverlayId !== 'none') {
      const lmSources =
        maskLandmarksList.length > 0
          ? maskLandmarksList
          : targets.map((t) => t.liveLandmarks);
      for (const lms of lmSources) {
        this.drawStatic2dMaskPass(maskOverlayId, lms, srcW, srcH, mirrored, ndcScaleX, ndcScaleY);
      }
    }

    this.presentOffscreenBuffer(width, height);
  }

  private bindAtlasForMeshBatch() {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.atlasTex);
    gl.activeTexture(gl.TEXTURE0);
  }

  private drawStatic2dMaskPass(
    maskId: MaskOverlayId,
    landmarks: Array<{ x: number; y: number }>,
    srcW: number,
    srcH: number,
    mirrored: boolean,
    ndcScaleX: number,
    ndcScaleY: number,
  ) {
    const maskEntry = this.getOrCreateMaskAtlasEntry(maskId);
    if (!maskEntry || landmarks.length < 300) return;
    const gl = this.gl;

    const mapX = (nx: number) => (mirrored ? 1.0 - nx : nx);
    const l33 = landmarks[33];
    const l133 = landmarks[133];
    const r362 = landmarks[362];
    const r263 = landmarks[263];
    if (!l33 || !l133 || !r362 || !r263) return;

    const p1x = mapX((l33.x + l133.x) * 0.5) * srcW;
    const p1y = ((l33.y + l133.y) * 0.5) * srcH;
    const p2x = mapX((r362.x + r263.x) * 0.5) * srcW;
    const p2y = ((r362.y + r263.y) * 0.5) * srcH;

    // Order left-to-right on screen so headwear & glasses stay upright regardless of camera mirror
    const eLx = p1x <= p2x ? p1x : p2x;
    const eLy = p1x <= p2x ? p1y : p2y;
    const eRx = p1x <= p2x ? p2x : p1x;
    const eRy = p1x <= p2x ? p2y : p1y;

    const vx = eRx - eLx;
    const vy = eRy - eLy;
    const eyeDistPx = Math.max(12, Math.hypot(vx, vy));
    const ux = vx / eyeDistPx;
    const uy = vy / eyeDistPx;
    const dx = -uy;
    const dy = ux;

    const midX = (eLx + eRx) * 0.5;
    const midY = (eLy + eRy) * 0.5;
    const quadSize = eyeDistPx / 0.32;

    const corners: Array<[number, number]> = [
      [-0.5, 0.5],  // bottom-left
      [0.5, 0.5],   // bottom-right
      [-0.5, -0.5], // top-left
      [0.5, -0.5],  // top-right
    ];
    for (let i = 0; i < 4; i++) {
      const [su, sv] = corners[i];
      const dv = sv - 0.06;
      const px = midX + (su * ux + dv * dx) * quadSize;
      const py = midY + (su * uy + dv * dy) * quadSize;
      this.maskPosArr[i * 2] = ((px / srcW) * 2.0 - 1.0) * ndcScaleX;
      this.maskPosArr[i * 2 + 1] = (1.0 - (py / srcH) * 2.0) * ndcScaleY;
    }

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.camProg);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.maskPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.maskPosArr, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(this.camLocs.aPos);
    gl.vertexAttribPointer(this.camLocs.aPos, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.maskUvBuf);
    gl.enableVertexAttribArray(this.camLocs.aUv);
    gl.vertexAttribPointer(this.camLocs.aUv, 2, gl.FLOAT, false, 0, 0);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.maskAtlasTex);
    gl.uniform4fv(this.camLocs.uUvRect, maskEntry.uvRect);
    gl.uniform1i(this.camLocs.uCamTex, 2);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    gl.disableVertexAttribArray(this.camLocs.aPos);
    gl.disableVertexAttribArray(this.camLocs.aUv);
    gl.activeTexture(gl.TEXTURE0);
  }

  private drawBackgroundFrame(
    source: TexImageSource,
    srcW: number,
    srcH: number,
    viewW: number,
    viewH: number,
    mirrored: boolean,
  ): { ndcScaleX: number; ndcScaleY: number } {
    const gl = this.gl;
    const videoAspect = srcW / srcH;
    const viewAspect = viewW / viewH;
    let ndcScaleX = 1.0;
    let ndcScaleY = 1.0;
    if (Math.abs(videoAspect - viewAspect) > 0.02) {
      if (videoAspect > viewAspect) {
        ndcScaleY = viewAspect / videoAspect;
      } else {
        ndcScaleX = videoAspect / viewAspect;
      }
    }

    const leftU = mirrored ? 1 : 0;
    const rightU = mirrored ? 0 : 1;

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.camTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);

    gl.disable(gl.BLEND);
    gl.useProgram(this.camProg);

    this.quadPosArr[0] = -ndcScaleX; this.quadPosArr[1] = -ndcScaleY;
    this.quadPosArr[2] = ndcScaleX;  this.quadPosArr[3] = -ndcScaleY;
    this.quadPosArr[4] = -ndcScaleX; this.quadPosArr[5] = ndcScaleY;
    this.quadPosArr[6] = ndcScaleX;  this.quadPosArr[7] = ndcScaleY;

    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.quadPosArr, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(this.camLocs.aPos);
    gl.vertexAttribPointer(this.camLocs.aPos, 2, gl.FLOAT, false, 0, 0);

    this.quadUvArr[0] = leftU;  this.quadUvArr[1] = 1;
    this.quadUvArr[2] = rightU; this.quadUvArr[3] = 1;
    this.quadUvArr[4] = leftU;  this.quadUvArr[5] = 0;
    this.quadUvArr[6] = rightU; this.quadUvArr[7] = 0;

    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadUvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.quadUvArr, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(this.camLocs.aUv);
    gl.vertexAttribPointer(this.camLocs.aUv, 2, gl.FLOAT, false, 0, 0);

    gl.uniform4fv(this.camLocs.uUvRect, this.fullUvRect);
    gl.uniform1i(this.camLocs.uCamTex, 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.disableVertexAttribArray(this.camLocs.aPos);
    gl.disableVertexAttribArray(this.camLocs.aUv);

    return { ndcScaleX, ndcScaleY };
  }

  private drawWarpedFacePass(
    source: TexImageSource,
    personKey: string,
    faceGl: CachedFaceAtlasEntry,
    landmarks: Array<{ x: number; y: number; z?: number }>,
    jawOpen: number,
    opacity: number,
    mirrored: boolean,
    ndcScaleX: number,
    ndcScaleY: number,
  ) {
    const gl = this.gl;
    const now = performance.now();
    const lastSample = this.lastGainSampleByPerson.get(personKey) ?? 0;
    const smoothedGain = this.smoothedGainByPerson.get(personKey) ?? [1, 1, 1];

    if (now - lastSample > 160 && (source instanceof HTMLVideoElement || source instanceof HTMLCanvasElement)) {
      this.lastGainSampleByPerson.set(personKey, now);
      const liveRgb = this.sampleSkinRgb(source, landmarks);
      const liveLum = 0.299 * liveRgb[0] + 0.587 * liveRgb[1] + 0.114 * liveRgb[2];
      const srcLum = 0.299 * faceGl.avgRgb[0] + 0.587 * faceGl.avgRgb[1] + 0.114 * faceGl.avgRgb[2];
      const lumRatio = Math.min(1.32, Math.max(0.72, liveLum / Math.max(0.10, srcLum)));
      for (let c = 0; c < 3; c++) {
        const rawRatio = liveRgb[c] / Math.max(0.10, faceGl.avgRgb[c]);
        // Anchor channel chroma tightly around luminance ratio to prevent bright orange/peach shifts
        const ratio = Math.min(lumRatio * 1.14, Math.max(lumRatio * 0.86, rawRatio));
        const blended = 1.0 + (ratio - 1.0) * 0.65;
        smoothedGain[c] = smoothedGain[c] * 0.68 + blended * 0.32;
      }
      this.smoothedGainByPerson.set(personKey, smoothedGain);
    }

    const toNdcX = (nx: number) => ((mirrored ? 1.0 - nx : nx) * 2.0 - 1.0) * ndcScaleX;
    const toNdcY = (ny: number) => (1.0 - ny * 2.0) * ndcScaleY;

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const eyeSpan =
      landmarks[33] && landmarks[263]
        ? Math.hypot(landmarks[263].x - landmarks[33].x, landmarks[263].y - landmarks[33].y)
        : 0.1;
    const lipGap =
      landmarks[13] && landmarks[14]
        ? Math.hypot(landmarks[14].x - landmarks[13].x, landmarks[14].y - landmarks[13].y)
        : 0;

    if (jawOpen > 0.10 && lipGap > eyeSpan * 0.035) {
      let cx = 0;
      let cy = 0;
      for (const idx of INNER_LIP_RING) {
        cx += toNdcX(landmarks[idx].x);
        cy += toNdcY(landmarks[idx].y);
      }
      cx /= INNER_LIP_RING.length;
      cy /= INNER_LIP_RING.length;

      this.fanPosArr[0] = cx;
      this.fanPosArr[1] = cy;
      this.fanEdgeArr[0] = 0.0;
      for (let i = 0; i <= INNER_LIP_RING.length; i++) {
        const lm = landmarks[INNER_LIP_RING[i % INNER_LIP_RING.length]];
        this.fanPosArr[(i + 1) * 2] = toNdcX(lm.x);
        this.fanPosArr[(i + 1) * 2 + 1] = toNdcY(lm.y);
        this.fanEdgeArr[i + 1] = 1.0;
      }

      gl.useProgram(this.mouthProg);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.mouthPosBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.fanPosArr, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(this.mouthLocs.aPos);
      gl.vertexAttribPointer(this.mouthLocs.aPos, 2, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.mouthEdgeBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.fanEdgeArr, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(this.mouthLocs.aEdge);
      gl.vertexAttribPointer(this.mouthLocs.aEdge, 1, gl.FLOAT, false, 0, 0);

      gl.uniform1f(this.mouthLocs.uAlpha, Math.min(0.95, opacity * (jawOpen * 4.0)));
      gl.drawArrays(gl.TRIANGLE_FAN, 0, INNER_LIP_RING.length + 2);
      gl.disableVertexAttribArray(this.mouthLocs.aPos);
      gl.disableVertexAttribArray(this.mouthLocs.aEdge);
    }

    if (!this.meshPosArr || this.meshPosArr.length !== landmarks.length * 2) {
      this.meshPosArr = new Float32Array(landmarks.length * 2);
    }
    const positions = this.meshPosArr;
    for (let i = 0; i < landmarks.length; i++) {
      positions[i * 2] = toNdcX(landmarks[i].x);
      positions[i * 2 + 1] = toNdcY(landmarks[i].y);
    }

    gl.useProgram(this.meshProg);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(this.meshLocs.aPos);
    gl.vertexAttribPointer(this.meshLocs.aPos, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, faceGl.uvBuf);
    gl.enableVertexAttribArray(this.meshLocs.aUv);
    gl.vertexAttribPointer(this.meshLocs.aUv, 2, gl.FLOAT, false, 0, 0);

    const baseAlphas = this.defaultVertexAlphas;
    if (baseAlphas && baseAlphas.length >= landmarks.length) {
      if (!this.dynamicAlphas || this.dynamicAlphas.length !== landmarks.length) {
        this.dynamicAlphas = new Float32Array(landmarks.length);
      }
      computeSideOcclusionWeights(
        landmarks as Array<{ x: number; y: number; z: number }>,
        baseAlphas,
        this.dynamicAlphas,
      );
      gl.bindBuffer(gl.ARRAY_BUFFER, this.dynamicAlphaBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.dynamicAlphas, gl.DYNAMIC_DRAW);
    } else {
      gl.bindBuffer(gl.ARRAY_BUFFER, faceGl.alphaBuf);
    }
    gl.enableVertexAttribArray(this.meshLocs.aAlpha);
    gl.vertexAttribPointer(this.meshLocs.aAlpha, 1, gl.FLOAT, false, 0, 0);

    gl.uniform4fv(this.meshLocs.uAtlasUvRect, faceGl.uvRect);
    gl.uniform1i(this.meshLocs.uFaceTex, 1);
    gl.uniform1f(this.meshLocs.uOpacity, opacity);
    gl.uniform3f(
      this.meshLocs.uColorGain,
      smoothedGain[0],
      smoothedGain[1],
      smoothedGain[2],
    );

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshIdxBuf);
    gl.drawElements(gl.TRIANGLES, this.triangleCount, gl.UNSIGNED_SHORT, 0);
    gl.disableVertexAttribArray(this.meshLocs.aPos);
    gl.disableVertexAttribArray(this.meshLocs.aUv);
    gl.disableVertexAttribArray(this.meshLocs.aAlpha);
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    const gl = this.gl;
    for (const entry of this.faceCache.values()) {
      gl.deleteBuffer(entry.uvBuf);
      gl.deleteBuffer(entry.alphaBuf);
    }
    this.faceCache.clear();
    this.maskAtlasCache.clear();
    this.freeAtlasSlots.length = 0;
    this.activeSingleFace = null;

    gl.deleteTexture(this.camTex);
    gl.deleteTexture(this.atlasTex);
    gl.deleteTexture(this.maskAtlasTex);
    gl.deleteBuffer(this.quadPosBuf);
    gl.deleteBuffer(this.quadUvBuf);
    gl.deleteBuffer(this.meshPosBuf);
    gl.deleteBuffer(this.meshIdxBuf);
    gl.deleteBuffer(this.mouthPosBuf);
    gl.deleteBuffer(this.mouthEdgeBuf);
    gl.deleteBuffer(this.dynamicAlphaBuf);
    gl.deleteBuffer(this.maskPosBuf);
    gl.deleteBuffer(this.maskUvBuf);
    gl.deleteProgram(this.camProg);
    gl.deleteProgram(this.mouthProg);
    gl.deleteProgram(this.meshProg);
    gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}
