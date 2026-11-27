import React, { useEffect, useRef, useState } from 'react';
import {
  FaceLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import {
  BookOpen,
  Camera,
  CheckCircle2,
  Crosshair,
  Film,
  FlipHorizontal,
  ImagePlus,
  RefreshCw,
  Settings,
  Sparkles,
  Trash2,
  Video,
  Volume2,
  X,
  XCircle,
} from 'lucide-react';
import { JointCalibratorModal } from './components/JointCalibratorModal';
import { VideoSwapStudio, type CharacterAsset } from './components/VideoSwapStudio';
import { VoiceEffectsModal } from './components/VoiceEffectsModal';
import { DEMO_FACES, type DemoFaceMeta } from './data/demoFaces';
import { buildFaceMeshTopology } from './utils/faceMeshTriangulation';
import {
  createResilientLandmarker,
  detectSingleFaceResilient,
  loadMediaPipeVision,
  type FaceBounds,
} from './utils/faceDetectHelper';
import { FaceWarpGlRenderer } from './utils/faceWarpGl';
import {
  defaultPinsForImage,
  registerCanonicalFaceTemplate,
  synthesizeLandmarksFromManualPins,
  type ManualFacePins,
} from './utils/manualFaceLandmarks';
import { MASK_OVERLAY_PRESETS, type MaskOverlayId } from './utils/maskOverlay2d';
import { LandmarkOneEuroSmoother } from './utils/oneEuroFilter';
import {
  deleteCustomFaceRecord,
  loadAllCustomFaces,
  loadAppPrefs,
  loadCustomAudioRecord,
  saveAppPrefs,
  saveCustomAudioRecord,
  saveCustomFaceRecord,
} from './utils/storageDb';
import {
  createProcessedVoiceSession,
  VOICE_PRESETS,
  type VoicePresetId,
} from './utils/voiceChanger';

type ResolutionPreset = '480p' | '720p' | '1080p';

interface SettingsState {
  facingMode: 'user' | 'environment';
  smoothing: number;
  opacity: number;
  resolution: ResolutionPreset;
  mirrored: boolean;
}

interface PendingPinTarget {
  existingId?: string;
  imageUrl: string;
  imageBlob: Blob;
  imageEl: HTMLImageElement;
  initialPins?: ManualFacePins;
  titleHint?: string;
}

declare global {
  interface Window {
    AndroidBridge?: {
      saveVideoBase64: (base64Data: string, fileName: string, mimeType: string) => boolean;
      requestCameraAndAudioPermissions?: () => void;
    };
  }
}

const RESOLUTION_MAP: Record<ResolutionPreset, { longSide: number; shortSide: number }> = {
  '480p': { longSide: 640, shortSide: 480 },
  '720p': { longSide: 960, shortSide: 720 },
  '1080p': { longSide: 1280, shortSide: 960 },
};

function formatTime(ms: number): string {
  const sec = Math.floor(ms / 1000);
  const m = String(Math.floor(sec / 60)).padStart(2, '0');
  const s = String(sec % 60).padStart(2, '0');
  return `${m}:${s}`;
}

function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = reader.result as string;
      const commaIdx = result.indexOf(',');
      resolve(commaIdx >= 0 ? result.slice(commaIdx + 1) : result);
    };
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const detectCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const videoInputRef = useRef<HTMLInputElement | null>(null);

  const rendererRef = useRef<FaceWarpGlRenderer | null>(null);
  const videoLandmarkerRef = useRef<FaceLandmarker | null>(null);
  const imageLandmarkerRef = useRef<FaceLandmarker | null>(null);
  const smootherRef = useRef(new LandmarkOneEuroSmoother());
  const streamRef = useRef<MediaStream | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const voiceCleanupRef = useRef<(() => void) | null>(null);

  const [faces, setFaces] = useState<DemoFaceMeta[]>(DEMO_FACES);
  const loadedFacesRef = useRef<Map<string, CharacterAsset>>(new Map());
  const customBlobsRef = useRef<Map<string, { blob: Blob; pins?: ManualFacePins }>>(new Map());
  const [selectedFaceId, setSelectedFaceId] = useState<string | null>(DEMO_FACES[0].id);
  const [maskOverlayId, setMaskOverlayId] = useState<MaskOverlayId>('none');
  const [showMasksStrip, setShowMasksStrip] = useState(false);

  const [voicePreset, setVoicePreset] = useState<VoicePresetId>('original');
  const [customAudioName, setCustomAudioName] = useState<string | null>(null);
  const [customAudioBlob, setCustomAudioBlob] = useState<Blob | null>(null);
  const [dubCustomAudio, setDubCustomAudio] = useState(true);
  const [showVoiceModal, setShowVoiceModal] = useState(false);
  const [pendingPinTarget, setPendingPinTarget] = useState<PendingPinTarget | null>(null);

  const [settings, setSettings] = useState<SettingsState>({
    facingMode: 'user',
    smoothing: 0.65,
    opacity: 0.90,
    resolution: '720p',
    mirrored: true,
  });

  const [isTracking, setIsTracking] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recordingMs, setRecordingMs] = useState(0);
  const [showSettings, setShowSettings] = useState(false);
  const [showGuide, setShowGuide] = useState(false);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [statusInfo, setStatusInfo] = useState<string | null>(null);
  const [modelReady, setModelReady] = useState(false);
  const [cameraRetryTick, setCameraRetryTick] = useState(0);
  const [uploadedVideoUrl, setUploadedVideoUrl] = useState<string | null>(null);

  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const selectedFaceIdRef = useRef(selectedFaceId);
  selectedFaceIdRef.current = selectedFaceId;
  const uploadedVideoUrlRef = useRef(uploadedVideoUrl);
  uploadedVideoUrlRef.current = uploadedVideoUrl;
  const maskOverlayIdRef = useRef(maskOverlayId);
  maskOverlayIdRef.current = maskOverlayId;

  useEffect(() => {
    let active = true;
    async function initMediaPipeAndPersistence() {
      // Load persisted custom audio & preferences immediately
      const [savedAudio, savedPrefs, savedCustomFaces] = await Promise.all([
        loadCustomAudioRecord(),
        loadAppPrefs(),
        loadAllCustomFaces(),
      ]);
      if (!active) return;

      if (savedAudio) {
        setCustomAudioName(savedAudio.name);
        setCustomAudioBlob(savedAudio.audioBlob);
      }
      if (savedPrefs) {
        setMaskOverlayId(savedPrefs.maskOverlayId);
        setVoicePreset(savedPrefs.voicePresetId);
        setDubCustomAudio(savedPrefs.customAudioDubEnabled);
      }

      if (savedCustomFaces.length > 0) {
        const restoredMetas: DemoFaceMeta[] = [];
        for (const rec of savedCustomFaces) {
          try {
            const url = URL.createObjectURL(rec.imageBlob);
            const img = await loadImage(url);
            const meta: DemoFaceMeta = {
              id: rec.id,
              nameEn: rec.nameEn,
              nameBn: rec.nameBn,
              styleEn: rec.isManualPinned ? 'Pinned' : 'Gallery',
              styleBn: rec.isManualPinned ? 'পিন করা' : 'গ্যালারি',
              src: url,
              isUploaded: true,
              isManualPinned: rec.isManualPinned,
            };
            loadedFacesRef.current.set(rec.id, {
              ...meta,
              image: img,
              landmarks: rec.landmarks,
            });
            customBlobsRef.current.set(rec.id, {
              blob: rec.imageBlob,
              pins: rec.manualPins,
            });
            restoredMetas.push(meta);
          } catch {
            // Skip corrupted stored entry
          }
        }
        if (active && restoredMetas.length > 0) {
          setFaces([...DEMO_FACES, ...restoredMetas]);
        }
      }

      try {
        const vision = await loadMediaPipeVision();
        const videoLm = await createResilientLandmarker(vision, 'VIDEO', 1);
        const imgLm = await createResilientLandmarker(vision, 'IMAGE', 1);

        if (!active) {
          videoLm.close();
          imgLm.close();
          return;
        }
        videoLandmarkerRef.current = videoLm;
        imageLandmarkerRef.current = imgLm;

        const topology = buildFaceMeshTopology(FaceLandmarker.FACE_LANDMARKS_TESSELATION);
        rendererRef.current?.setTriangulation(topology.triangles, topology.vertexAlphas);

        for (const meta of DEMO_FACES) {
          try {
            const img = await loadImage(meta.src);
            const res = imgLm.detect(img);
            const lms =
              res.faceLandmarks.length > 0
                ? res.faceLandmarks[0]
                : meta.id === 'phantom_mask'
                  ? synthesizeLandmarksFromManualPins(defaultPinsForImage())
                  : null;
            if (lms) {
              if (meta.id === 'studio_dev' || meta.id === 'cyber_aria') {
                registerCanonicalFaceTemplate(lms);
              }
              loadedFacesRef.current.set(meta.id, {
                ...meta,
                image: img,
                landmarks: lms,
              });
              if (selectedFaceIdRef.current === meta.id) {
                rendererRef.current?.setCharacterFace(img, lms, meta.id);
              }
            }
          } catch {
            // Skip individual preload failures
          }
        }
        const preloadEntries = Array.from(loadedFacesRef.current.values()).map((asset) => ({
          faceKey: asset.id,
          image: asset.image,
          srcLandmarks: asset.landmarks,
        }));
        rendererRef.current?.preloadCharacterAssets(preloadEntries);
        setModelReady(true);
      } catch (err) {
        console.error('MediaPipe init failed:', err);
        setStatusError(
          'Failed to load MediaPipe model • মিডিয়াপাইপ মডেল লোড করা যায়নি',
        );
      }
    }
    initMediaPipeAndPersistence();

    return () => {
      active = false;
      videoLandmarkerRef.current?.close();
      imageLandmarkerRef.current?.close();
    };
  }, []);

  // Persist user preferences cleanly
  useEffect(() => {
    saveAppPrefs({
      maskOverlayId,
      voicePresetId: voicePreset,
      customAudioDubEnabled: dubCustomAudio,
    });
  }, [maskOverlayId, voicePreset, dubCustomAudio]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = 720;
    canvas.height = 960;
    const renderer = new FaceWarpGlRenderer(canvas);
    rendererRef.current = renderer;
    detectCanvasRef.current = document.createElement('canvas');
    return () => {
      renderer.dispose();
      if (rendererRef.current === renderer) {
        rendererRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (uploadedVideoUrl) {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      return;
    }

    let cancelled = false;
    async function startCamera() {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      const res = RESOLUTION_MAP[settings.resolution];
      const isPortrait = window.innerHeight >= window.innerWidth;
      const idealWidth = isPortrait ? res.shortSide : res.longSide;
      const idealHeight = isPortrait ? res.longSide : res.shortSide;
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: settings.facingMode,
            width: { ideal: idealWidth },
            height: { ideal: idealHeight },
            aspectRatio: { ideal: isPortrait ? 3 / 4 : 4 / 3 },
            frameRate: { ideal: 30, max: 60 },
          },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        setStatusError(null);
      } catch {
        setStatusError(
          'Camera access denied • ক্যামেরার অনুমতি প্রয়োজন',
        );
      }
    }
    startCamera();
    return () => {
      cancelled = true;
    };
  }, [settings.facingMode, settings.resolution, cameraRetryTick, uploadedVideoUrl]);

  useEffect(() => {
    let rafId = 0;
    let lastVideoTime = -1;
    let lastMonotonicMs = performance.now();
    let trackingActive = false;
    let lastBounds: FaceBounds | null = null;
    let holdLandmarks: Array<{ x: number; y: number; z: number }> | null = null;
    let holdExtrapolated: Array<{ x: number; y: number; z: number }> = [];
    let holdJawOpen = 0;
    let holdSeenAtMs = 0;
    let velX = 0;
    let velY = 0;
    let prevCx: number | null = null;
    let prevCy: number | null = null;
    let prevPosTimeMs = 0;

    const tick = () => {
      if (uploadedVideoUrlRef.current) {
        rafId = requestAnimationFrame(tick);
        return;
      }

      const video = videoRef.current;
      const canvas = canvasRef.current;
      const detectCanvas = detectCanvasRef.current;
      const renderer = rendererRef.current;
      const lm = videoLandmarkerRef.current;

      if (
        video &&
        canvas &&
        detectCanvas &&
        renderer &&
        video.readyState >= 2 &&
        video.videoWidth > 0 &&
        video.videoHeight > 0 &&
        video.currentTime !== lastVideoTime
      ) {
        lastVideoTime = video.currentTime;

        const maxSide = RESOLUTION_MAP[settingsRef.current.resolution].longSide;
        const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
        const targetW = Math.max(160, Math.round(video.videoWidth * scale));
        const targetH = Math.max(160, Math.round(video.videoHeight * scale));

        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }

        const stagedFrame = renderer.stageSourceFrame(video, targetW, targetH);
        const nowMs = Math.max(performance.now(), lastMonotonicMs + 1);
        lastMonotonicMs = nowMs;

        let frameLandmarks: Array<{ x: number; y: number; z: number }> | null = null;
        let frameJawOpen = 0;
        let frameOpacity = settingsRef.current.opacity;

        if (lm) {
          const det = detectSingleFaceResilient(
            lm,
            imageLandmarkerRef.current,
            stagedFrame,
            detectCanvas,
            lastBounds,
            nowMs,
          );
          lastBounds = det.bounds;

          if (det.landmarks) {
            if (!trackingActive) {
              trackingActive = true;
              setIsTracking(true);
            }
            frameLandmarks = smootherRef.current.smooth(
              det.landmarks,
              nowMs,
              settingsRef.current.smoothing,
            );
            const shapes = det.blendshapes?.categories;
            frameJawOpen = shapes?.find((c) => c.categoryName === 'jawOpen')?.score ?? 0;

            // Update smoothed centroid velocity (px-norm / ms) for momentum lock during running/fast motion
            if (det.bounds) {
              if (prevCx !== null && prevCy !== null && nowMs > prevPosTimeMs) {
                const dt = Math.max(8, nowMs - prevPosTimeMs);
                const ivx = (det.bounds.cx - prevCx) / dt;
                const ivy = (det.bounds.cy - prevCy) / dt;
                velX = velX * 0.45 + ivx * 0.55;
                velY = velY * 0.45 + ivy * 0.55;
              }
              prevCx = det.bounds.cx;
              prevCy = det.bounds.cy;
              prevPosTimeMs = nowMs;
            }

            holdLandmarks = frameLandmarks.map((pt) => ({ x: pt.x, y: pt.y, z: pt.z }));
            holdJawOpen = frameJawOpen;
            holdSeenAtMs = nowMs;
          } else if (holdLandmarks && nowMs - holdSeenAtMs <= 280) {
            // Velocity-extrapolated momentum lock keeps mask glued to moving/running face
            const dt = nowMs - holdSeenAtMs;
            const fade = 1.0 - dt / 280;
            const damping = Math.exp(-dt * 0.005);
            const shiftX = Math.max(-0.18, Math.min(0.18, velX * dt * damping));
            const shiftY = Math.max(-0.18, Math.min(0.18, velY * dt * damping));
            if (holdExtrapolated.length !== holdLandmarks.length) {
              holdExtrapolated = holdLandmarks.map((pt) => ({ x: pt.x, y: pt.y, z: pt.z }));
            }
            for (let i = 0; i < holdLandmarks.length; i++) {
              holdExtrapolated[i].x = Math.min(0.995, Math.max(0.005, holdLandmarks[i].x + shiftX));
              holdExtrapolated[i].y = Math.min(0.995, Math.max(0.005, holdLandmarks[i].y + shiftY));
              holdExtrapolated[i].z = holdLandmarks[i].z;
            }
            frameLandmarks = holdExtrapolated;
            frameJawOpen = holdJawOpen;
            frameOpacity *= fade;
          } else {
            holdLandmarks = null;
            prevCx = null;
            prevCy = null;
            velX = 0;
            velY = 0;
            if (trackingActive) {
              trackingActive = false;
              setIsTracking(false);
            }
            smootherRef.current.reset();
          }
        }

        renderer.renderFrame(
          stagedFrame,
          canvas.width,
          canvas.height,
          settingsRef.current.mirrored,
          frameLandmarks,
          frameJawOpen,
          frameOpacity,
          maskOverlayIdRef.current,
        );
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  useEffect(() => {
    if (!isRecording) {
      setRecordingMs(0);
      return;
    }
    const start = Date.now();
    const timer = window.setInterval(() => {
      setRecordingMs(Date.now() - start);
    }, 200);
    return () => window.clearInterval(timer);
  }, [isRecording]);

  function handleSelectFace(id: string | null) {
    setSelectedFaceId(id);
    if (!id) {
      rendererRef.current?.clearCharacterFace();
      return;
    }
    const loaded = loadedFacesRef.current.get(id);
    if (loaded) {
      rendererRef.current?.setCharacterFace(loaded.image, loaded.landmarks, id);
    }
  }

  async function commitCustomFace(
    id: string,
    imageUrl: string,
    imageBlob: Blob,
    img: HTMLImageElement,
    landmarks: NormalizedLandmark[],
    isManualPinned: boolean,
    manualPins?: ManualFacePins,
  ) {
    const meta: DemoFaceMeta = {
      id,
      nameEn: isManualPinned ? 'Pinned Face' : 'Custom Face',
      nameBn: isManualPinned ? 'পিন করা মুখ' : 'কাস্টম মুখ',
      styleEn: isManualPinned ? 'Pinned' : 'Gallery',
      styleBn: isManualPinned ? 'পিন করা' : 'গ্যালারি',
      src: imageUrl,
      isUploaded: true,
      isManualPinned,
    };

    loadedFacesRef.current.set(id, {
      ...meta,
      image: img,
      landmarks,
    });
    customBlobsRef.current.set(id, { blob: imageBlob, pins: manualPins });
    rendererRef.current?.invalidateFaceCache(id);

    setFaces((prev) => {
      const idx = prev.findIndex((f) => f.id === id);
      if (idx >= 0) {
        const next = [...prev];
        next[idx] = meta;
        return next;
      }
      return [...prev, meta];
    });

    if (!uploadedVideoUrl) {
      setSelectedFaceId(id);
      rendererRef.current?.setCharacterFace(img, landmarks, id);
    }

    await saveCustomFaceRecord({
      id,
      nameEn: meta.nameEn,
      nameBn: meta.nameBn,
      imageBlob,
      landmarks: landmarks.map((l) => ({ x: l.x, y: l.y, z: l.z, visibility: l.visibility ?? 1 })),
      manualPins,
      isManualPinned,
      createdAt: Date.now(),
    });
  }

  async function handleUploadFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    const imgLm = imageLandmarkerRef.current;
    if (!imgLm) {
      setStatusError('Face model still loading • মডেল লোড হচ্ছে, একটু অপেক্ষা করুন');
      return;
    }

    const url = URL.createObjectURL(file);
    try {
      const img = await loadImage(url);
      const res = imgLm.detect(img);
      if (res.faceLandmarks.length === 0) {
        // Auto-open Manual Joint Calibrator when MediaPipe cannot detect masks, skulls, or drawings
        setPendingPinTarget({
          imageUrl: url,
          imageBlob: file,
          imageEl: img,
          titleHint:
            'Auto-detect missed this mask/face — tap or drag Eyes, Nose & Mouth • স্বয়ংক্রিয় মুখ পাওয়া যায়নি, চোখ-নাক-মুখ পিন করুন',
        });
        setStatusError(null);
        return;
      }

      const id = `upload_${Date.now()}`;
      await commitCustomFace(id, url, file, img, res.faceLandmarks[0], false);
      setStatusError(null);
      setStatusInfo('Custom face saved • কাস্টম মুখ সেভ হয়েছে');
    } catch {
      URL.revokeObjectURL(url);
      setStatusError('Could not read selected image • ছবিটি পড়া যায়নি');
    }
  }

  async function handleConfirmManualPins(pins: ManualFacePins) {
    const target = pendingPinTarget;
    if (!target) return;
    setPendingPinTarget(null);
    const landmarks = synthesizeLandmarksFromManualPins(pins);
    const id = target.existingId ?? `upload_${Date.now()}`;
    await commitCustomFace(id, target.imageUrl, target.imageBlob, target.imageEl, landmarks, true, pins);
    setStatusError(null);
    setStatusInfo('Pinned face calibrated & saved • পিন করা মুখ সেভ হয়েছে');
  }

  function handleOpenPinEditorForFace(face: DemoFaceMeta) {
    const asset = loadedFacesRef.current.get(face.id);
    const stored = customBlobsRef.current.get(face.id);
    if (!asset || !stored) return;
    setPendingPinTarget({
      existingId: face.id,
      imageUrl: face.src,
      imageBlob: stored.blob,
      imageEl: asset.image,
      initialPins: stored.pins,
    });
  }

  async function handleDeleteCustomFace(faceId: string) {
    await deleteCustomFaceRecord(faceId);
    loadedFacesRef.current.delete(faceId);
    customBlobsRef.current.delete(faceId);
    rendererRef.current?.invalidateFaceCache(faceId);
    setFaces((prev) => prev.filter((f) => f.id !== faceId));
    if (selectedFaceId === faceId) {
      handleSelectFace(DEMO_FACES[0].id);
    }
  }

  async function handleUploadCustomAudio(file: File) {
    setCustomAudioName(file.name);
    setCustomAudioBlob(file);
    setVoicePreset('custom');
    setDubCustomAudio(true);
    await saveCustomAudioRecord({
      id: 'active_custom_audio',
      name: file.name,
      mimeType: file.type || 'audio/mpeg',
      audioBlob: file,
      updatedAt: Date.now(),
    });
    setStatusInfo(`Audio ready: ${file.name} • অডিও যুক্ত হয়েছে`);
  }

  function handleUploadRecordedVideo(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    if (uploadedVideoUrl) {
      URL.revokeObjectURL(uploadedVideoUrl);
    }
    const url = URL.createObjectURL(file);
    setStatusError(null);
    setStatusInfo(null);
    setUploadedVideoUrl(url);
  }

  async function handleToggleRecord() {
    if (isRecording) {
      mediaRecorderRef.current?.stop();
      setIsRecording(false);
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas) return;
    const canvasStream = canvas.captureStream(30);

    let micStream: MediaStream | null = null;
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      micStream = null;
    }

    let finalAudioTracks: MediaStreamTrack[] = micStream?.getAudioTracks() ?? [];
    const needsVoiceDsp =
      voicePreset !== 'original' || (dubCustomAudio && customAudioBlob !== null);

    if (needsVoiceDsp) {
      try {
        const session = await createProcessedVoiceSession(
          micStream,
          voicePreset,
          customAudioBlob,
          dubCustomAudio,
          false,
        );
        voiceCleanupRef.current = session.cleanup;
        const processed = session.audioStream.getAudioTracks();
        if (processed.length > 0) {
          finalAudioTracks = processed;
        }
      } catch {
        // Fallback to raw mic tracks
      }
    }

    const combined = new MediaStream([...canvasStream.getVideoTracks(), ...finalAudioTracks]);

    recordedChunksRef.current = [];
    const mimeType = MediaRecorder.isTypeSupported('video/mp4')
      ? 'video/mp4'
      : MediaRecorder.isTypeSupported('video/webm;codecs=vp9,opus')
        ? 'video/webm;codecs=vp9,opus'
        : 'video/webm';

    const ext = mimeType.includes('mp4') ? 'mp4' : 'webm';
    const fileName = `FaceSwapCam_${Date.now()}.${ext}`;
    const recorder = new MediaRecorder(combined, {
      mimeType,
      videoBitsPerSecond: 3_500_000,
    });

    recorder.ondataavailable = (ev) => {
      if (ev.data.size > 0) recordedChunksRef.current.push(ev.data);
    };

    recorder.onstop = async () => {
      voiceCleanupRef.current?.();
      voiceCleanupRef.current = null;
      micStream?.getTracks().forEach((t) => t.stop());
      const blob = new Blob(recordedChunksRef.current, { type: mimeType });

      if (window.AndroidBridge?.saveVideoBase64) {
        try {
          const b64 = await blobToBase64(blob);
          const saved = window.AndroidBridge.saveVideoBase64(b64, fileName, mimeType);
          if (saved) {
            setStatusInfo('Video saved to Movies/FaceSwapCam • ভিডিও গ্যালারিতে সেভ হয়েছে');
            return;
          }
        } catch {
          // Fall through to browser download
        }
      }

      const file = new File([blob], fileName, { type: mimeType });
      if (navigator.canShare && navigator.canShare({ files: [file] })) {
        navigator.share({ files: [file], title: 'FaceSwap Cam' }).catch(() => {});
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = fileName;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      setStatusInfo('Video saved • ভিডিও সেভ হয়েছে');
    };

    mediaRecorderRef.current = recorder;
    recorder.start(250);
    setStatusInfo(null);
    setIsRecording(true);
  }

  const activeVoicePreset = VOICE_PRESETS.find((v) => v.id === voicePreset) ?? VOICE_PRESETS[0];

  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', background: '#05070B', overflow: 'hidden' }}>
      <video
        ref={videoRef}
        playsInline
        muted
        style={{
          position: 'fixed',
          top: -9999,
          left: -9999,
          width: 1,
          height: 1,
          opacity: 0,
          pointerEvents: 'none',
        }}
      />
      <canvas
        ref={canvasRef}
        style={{
          position: 'absolute',
          inset: 0,
          width: '100%',
          height: '100%',
          objectFit: 'contain',
          display: 'block',
        }}
      />

      <input
        ref={videoInputRef}
        type="file"
        accept="video/*"
        style={{ display: 'none' }}
        onChange={handleUploadRecordedVideo}
      />

      {/* Top Glass Header */}
      <header
        style={{
          position: 'absolute',
          top: 0,
          left: 0,
          right: 0,
          padding: 'calc(env(safe-area-inset-top, 12px) + 8px) 14px 12px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          background: 'linear-gradient(to bottom, rgba(9,11,16,0.88), rgba(9,11,16,0))',
          zIndex: 20,
        }}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: '5px', minWidth: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', whiteSpace: 'nowrap' }}>
            <Sparkles size={16} color="#00E5C3" style={{ flexShrink: 0 }} />
            <span className="font-display" style={{ fontWeight: 700, fontSize: '15px' }}>
              FaceSwap Cam
            </span>
            <span style={{ fontSize: '11px', color: '#9CA3B8' }}>• ফেসসোয়াপ</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', flexWrap: 'wrap' }}>
            <span
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '6px',
                padding: '3px 10px',
                borderRadius: '999px',
                fontSize: '11px',
                background: 'rgba(20, 24, 36, 0.82)',
                border: `1px solid ${isTracking ? 'rgba(0,229,195,0.45)' : 'rgba(255,255,255,0.12)'}`,
                color: isTracking ? '#00E5C3' : '#9CA3B8',
                whiteSpace: 'nowrap',
              }}
            >
              <span
                style={{
                  width: 7,
                  height: 7,
                  borderRadius: '50%',
                  background: isTracking ? '#00E5C3' : '#64748B',
                }}
              />
              {isTracking ? 'Tracking • ট্র্যাকিং' : modelReady ? 'Find face • মুখ খুঁজছে' : 'Loading • লোড হচ্ছে'}
            </span>
            {isRecording && (
              <span
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px',
                  padding: '3px 10px',
                  borderRadius: '999px',
                  fontSize: '11px',
                  fontWeight: 700,
                  background: 'rgba(255,59,92,0.2)',
                  border: '1px solid #FF3B5C',
                  color: '#FF3B5C',
                }}
              >
                REC {formatTime(recordingMs)}
              </span>
            )}
          </div>
        </div>

        <div style={{ display: 'flex', gap: '8px', flexShrink: 0 }}>
          <IconBtn
            label="Flip • ফ্লিপ"
            onClick={() =>
              setSettings((s) => ({
                ...s,
                facingMode: s.facingMode === 'user' ? 'environment' : 'user',
                mirrored: s.facingMode !== 'user',
              }))
            }
          >
            <RefreshCw size={18} />
          </IconBtn>
          <IconBtn label="Guide • গাইড" onClick={() => setShowGuide(true)}>
            <BookOpen size={18} />
          </IconBtn>
          <IconBtn label="Settings • সেটিংস" onClick={() => setShowSettings(true)}>
            <Settings size={18} />
          </IconBtn>
        </div>
      </header>

      {/* Error / Info Toast */}
      {(statusError || statusInfo) && (
        <div
          style={{
            position: 'absolute',
            top: 'calc(env(safe-area-inset-top, 12px) + 74px)',
            left: 14,
            right: 14,
            zIndex: 45,
            background: statusError ? 'rgba(42, 12, 20, 0.94)' : 'rgba(13, 34, 32, 0.94)',
            border: `1px solid ${statusError ? '#FF3B5C' : '#00E5C3'}`,
            borderRadius: 14,
            padding: '10px 14px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6, flex: 1 }}>
            <span style={{ fontSize: 13, color: statusError ? '#FFE4E8' : '#E6FFF9' }}>
              {statusError ?? statusInfo}
            </span>
            {statusError && statusError.includes('Camera') && (
              <button
                onClick={() => {
                  window.AndroidBridge?.requestCameraAndAudioPermissions?.();
                  setCameraRetryTick((n) => n + 1);
                }}
                style={{
                  alignSelf: 'flex-start',
                  background: '#00E5C3',
                  color: '#090B10',
                  border: 'none',
                  borderRadius: 8,
                  padding: '6px 12px',
                  fontSize: 12,
                  fontWeight: 700,
                  cursor: 'pointer',
                }}
              >
                Allow & Retry • অনুমতি দিন ও পুনরায় চেষ্টা করুন
              </button>
            )}
          </div>
          <button
            onClick={() => {
              setStatusError(null);
              setStatusInfo(null);
            }}
            style={{
              background: 'none',
              border: 'none',
              color: statusError ? '#FF3B5C' : '#00E5C3',
              cursor: 'pointer',
            }}
          >
            <X size={18} />
          </button>
        </div>
      )}

      {/* Bottom 2D Mask Strip + Character Carousel + Record/Voice/Video Deck */}
      <footer
        style={{
          position: 'absolute',
          bottom: 0,
          left: 0,
          right: 0,
          padding: '12px 12px calc(env(safe-area-inset-bottom, 12px) + 18px)',
          background: 'linear-gradient(to top, rgba(9,11,16,0.95), rgba(9,11,16,0))',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          gap: '10px',
          zIndex: 20,
        }}
      >
        {/* Expandable 2D Face-Tracking Mask Filter Strip */}
        {showMasksStrip && (
          <div
            className="no-scrollbar"
            style={{
              width: '100%',
              display: 'flex',
              gap: 8,
              overflowX: 'auto',
              padding: '2px 6px',
            }}
          >
            {MASK_OVERLAY_PRESETS.map((m) => {
              const active = maskOverlayId === m.id;
              return (
                <button
                  key={m.id}
                  onClick={() => setMaskOverlayId(m.id)}
                  style={{
                    padding: '6px 11px',
                    borderRadius: 999,
                    border: active ? '1.5px solid #00E5C3' : '1px solid rgba(255,255,255,0.16)',
                    background: active ? 'rgba(0,229,195,0.18)' : 'rgba(20,24,36,0.88)',
                    color: '#F8FAFC',
                    fontSize: 11,
                    fontWeight: 600,
                    display: 'flex',
                    alignItems: 'center',
                    gap: 5,
                    whiteSpace: 'nowrap',
                    cursor: 'pointer',
                    flexShrink: 0,
                  }}
                >
                  <span>{m.emoji}</span>
                  <span>{m.nameEn} • {m.nameBn}</span>
                </button>
              );
            })}
          </div>
        )}

        {/* Face Carousel */}
        <div
          className="no-scrollbar"
          style={{
            width: '100%',
            display: 'flex',
            gap: '10px',
            overflowX: 'auto',
            padding: '4px 6px',
          }}
        >
          <button
            onClick={() => handleSelectFace(null)}
            style={{
              minWidth: 68,
              height: 84,
              borderRadius: 16,
              background: 'rgba(20,24,36,0.85)',
              border: selectedFaceId === null ? '2px solid #00E5C3' : '1px solid rgba(255,255,255,0.12)',
              color: '#F8FAFC',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 4,
              cursor: 'pointer',
              flexShrink: 0,
            }}
          >
            <Camera size={20} color={selectedFaceId === null ? '#00E5C3' : '#9CA3B8'} />
            <span style={{ fontSize: 10, fontWeight: 600 }}>Original</span>
            <span style={{ fontSize: 9, color: '#9CA3B8' }}>আসল</span>
          </button>

          {faces.map((face) => {
            const active = selectedFaceId === face.id;
            return (
              <div
                key={face.id}
                style={{ position: 'relative', flexShrink: 0 }}
              >
                <button
                  onClick={() => handleSelectFace(face.id)}
                  style={{
                    minWidth: 70,
                    height: 84,
                    borderRadius: 16,
                    padding: 4,
                    background: active ? 'rgba(0,229,195,0.16)' : 'rgba(20,24,36,0.85)',
                    border: active ? '2px solid #00E5C3' : '1px solid rgba(255,255,255,0.12)',
                    color: '#F8FAFC',
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    cursor: 'pointer',
                  }}
                >
                  <img
                    src={face.src}
                    alt={face.nameEn}
                    style={{ width: 46, height: 46, borderRadius: 12, objectFit: 'cover' }}
                  />
                  <span style={{ fontSize: 10, fontWeight: 600, lineHeight: 1.1 }}>{face.nameEn}</span>
                  <span style={{ fontSize: 9, color: '#9CA3B8', lineHeight: 1.1 }}>{face.nameBn}</span>
                </button>
                {face.isUploaded && active && (
                  <div style={{ position: 'absolute', top: -6, right: -4, display: 'flex', gap: 3 }}>
                    <button
                      onClick={() => handleOpenPinEditorForFace(face)}
                      title="Edit Pins • পিন ঠিক করুন"
                      style={{
                        width: 22,
                        height: 22,
                        borderRadius: '50%',
                        border: '1px solid #00E5C3',
                        background: '#0D111A',
                        color: '#00E5C3',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        cursor: 'pointer',
                      }}
                    >
                      <Crosshair size={12} />
                    </button>
                    <button
                      onClick={() => handleDeleteCustomFace(face.id)}
                      title="Remove • মুছুন"
                      style={{
                        width: 22,
                        height: 22,
                        borderRadius: '50%',
                        border: '1px solid #FF3B5C',
                        background: '#0D111A',
                        color: '#FF3B5C',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        cursor: 'pointer',
                      }}
                    >
                      <Trash2 size={11} />
                    </button>
                  </div>
                )}
              </div>
            );
          })}

          <button
            onClick={() => fileInputRef.current?.click()}
            style={{
              minWidth: 72,
              height: 84,
              borderRadius: 16,
              background: 'rgba(20,24,36,0.85)',
              border: '1px dashed rgba(0,229,195,0.55)',
              color: '#00E5C3',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 4,
              cursor: 'pointer',
              flexShrink: 0,
            }}
          >
            <ImagePlus size={20} />
            <span style={{ fontSize: 10, fontWeight: 600 }}>Upload</span>
            <span style={{ fontSize: 9, color: '#9CA3B8' }}>আপলোড</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            style={{ display: 'none' }}
            onChange={handleUploadFile}
          />
        </div>

        {/* Action Deck: Video Studio + 2D Masks + Record Shutter + Voice Changer */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 14 }}>
          <button
            onClick={() => videoInputRef.current?.click()}
            style={{
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: 2,
              padding: '7px 11px',
              borderRadius: 14,
              background: 'rgba(20,24,36,0.84)',
              border: '1px solid rgba(0,229,195,0.35)',
              color: '#F8FAFC',
              cursor: 'pointer',
            }}
          >
            <Film size={17} color="#00E5C3" />
            <span style={{ fontSize: 9, fontWeight: 600 }}>Video • ভিডিও</span>
          </button>

          <button
            onClick={() => setShowMasksStrip((v) => !v)}
            style={{
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: 2,
              padding: '7px 10px',
              borderRadius: 14,
              background: maskOverlayId !== 'none' || showMasksStrip ? 'rgba(0,229,195,0.18)' : 'rgba(20,24,36,0.84)',
              border: `1px solid ${maskOverlayId !== 'none' || showMasksStrip ? '#00E5C3' : 'rgba(255,255,255,0.16)'}`,
              color: '#F8FAFC',
              cursor: 'pointer',
            }}
          >
            <Sparkles size={17} color="#00E5C3" />
            <span style={{ fontSize: 9, fontWeight: 600 }}>Masks • মাস্ক</span>
          </button>

          <button
            onClick={handleToggleRecord}
            aria-label="Record Video"
            style={{
              width: 72,
              height: 72,
              borderRadius: '50%',
              border: '3px solid #F8FAFC',
              background: 'rgba(20,24,36,0.65)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
            }}
          >
            <span
              style={{
                width: isRecording ? 28 : 54,
                height: isRecording ? 28 : 54,
                borderRadius: isRecording ? 8 : '50%',
                background: '#FF3B5C',
                transition: 'all 180ms ease',
              }}
            />
          </button>

          <button
            onClick={() => setShowVoiceModal(true)}
            style={{
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: 2,
              padding: '7px 10px',
              borderRadius: 14,
              background: voicePreset !== 'original' ? 'rgba(0,229,195,0.18)' : 'rgba(20,24,36,0.84)',
              border: `1px solid ${voicePreset !== 'original' ? '#00E5C3' : 'rgba(255,255,255,0.16)'}`,
              color: '#F8FAFC',
              cursor: 'pointer',
            }}
          >
            <Volume2 size={17} color="#00E5C3" />
            <span style={{ fontSize: 9, fontWeight: 600 }}>
              {voicePreset === 'original' ? 'Voice • ভয়েস' : activeVoicePreset.emoji}
            </span>
          </button>
        </div>
      </footer>

      {/* Multi-Face Recorded Video Studio Overlay */}
      {uploadedVideoUrl && (
        <VideoSwapStudio
          videoUrl={uploadedVideoUrl}
          faces={faces}
          loadedFacesMap={loadedFacesRef.current}
          imageLandmarker={imageLandmarkerRef.current}
          opacity={settings.opacity}
          smoothing={settings.smoothing}
          maskOverlayId={maskOverlayId}
          voicePreset={voicePreset}
          customAudioBlob={customAudioBlob}
          dubCustomAudio={dubCustomAudio}
          onSelectMaskOverlay={setMaskOverlayId}
          onOpenVoiceModal={() => setShowVoiceModal(true)}
          onUploadCharacterFace={handleUploadFile}
          onSavedVideo={(msg) => setStatusInfo(msg)}
          onError={(msg) => setStatusError(msg)}
          onClose={() => {
            URL.revokeObjectURL(uploadedVideoUrl);
            setUploadedVideoUrl(null);
          }}
        />
      )}

      {/* Manual Face Joint Pinning Modal */}
      {pendingPinTarget && (
        <JointCalibratorModal
          imageSrc={pendingPinTarget.imageUrl}
          initialPins={pendingPinTarget.initialPins}
          titleHint={pendingPinTarget.titleHint}
          onConfirm={handleConfirmManualPins}
          onCancel={() => {
            if (!pendingPinTarget.existingId) {
              URL.revokeObjectURL(pendingPinTarget.imageUrl);
            }
            setPendingPinTarget(null);
          }}
        />
      )}

      {/* Voice Changer Sheet */}
      {showVoiceModal && (
        <VoiceEffectsModal
          selectedPreset={voicePreset}
          customAudioName={customAudioName}
          customAudioBlob={customAudioBlob}
          dubCustomAudio={dubCustomAudio}
          onSelectPreset={setVoicePreset}
          onToggleDubCustomAudio={setDubCustomAudio}
          onUploadCustomAudio={handleUploadCustomAudio}
          onClose={() => setShowVoiceModal(false)}
        />
      )}

      {/* Settings Modal */}
      {showSettings && (
        <ModalSheet
          title="Settings • সেটিংস"
          onClose={() => setShowSettings(false)}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
            <RowToggle
              icon={<RefreshCw size={18} color="#00E5C3" />}
              label="Camera Lens • ক্যামেরা"
              valueLabel={settings.facingMode === 'user' ? 'Front • সামনে' : 'Rear • পিছনে'}
              onClick={() =>
                setSettings((s) => ({
                  ...s,
                  facingMode: s.facingMode === 'user' ? 'environment' : 'user',
                  mirrored: s.facingMode !== 'user',
                }))
              }
            />

            <RowToggle
              icon={<FlipHorizontal size={18} color="#00E5C3" />}
              label="Mirror Mode • মিরর মোড"
              valueLabel={settings.mirrored ? 'ON • চালু' : 'OFF • বন্ধ'}
              onClick={() => setSettings((s) => ({ ...s, mirrored: !s.mirrored }))}
            />

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 6 }}>
                <span>Smoothing (One Euro) • স্মুথিং মাত্রা</span>
                <span style={{ color: '#00E5C3', fontWeight: 700 }}>
                  {Math.round(settings.smoothing * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={settings.smoothing}
                onChange={(e) => setSettings((s) => ({ ...s, smoothing: Number(e.target.value) }))}
                style={{ width: '100%', accentColor: '#00E5C3' }}
              />
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 6 }}>
                <span>Face Blend / Opacity • ব্লেন্ড ও স্বচ্ছতা</span>
                <span style={{ color: '#00E5C3', fontWeight: 700 }}>
                  {Math.round(settings.opacity * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={0.2}
                max={1}
                step={0.05}
                value={settings.opacity}
                onChange={(e) => setSettings((s) => ({ ...s, opacity: Number(e.target.value) }))}
                style={{ width: '100%', accentColor: '#00E5C3' }}
              />
            </div>

            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, marginBottom: 8 }}>
                <Video size={16} color="#00E5C3" />
                <span>Resolution • রেজোলিউশন</span>
              </div>
              <div style={{ display: 'flex', gap: 8 }}>
                {(['480p', '720p', '1080p'] as ResolutionPreset[]).map((res) => (
                  <button
                    key={res}
                    onClick={() => setSettings((s) => ({ ...s, resolution: res }))}
                    style={{
                      flex: 1,
                      padding: '10px 0',
                      borderRadius: 12,
                      border:
                        settings.resolution === res
                          ? '1px solid #00E5C3'
                          : '1px solid rgba(255,255,255,0.14)',
                      background:
                        settings.resolution === res ? 'rgba(0,229,195,0.18)' : 'rgba(255,255,255,0.04)',
                      color: settings.resolution === res ? '#00E5C3' : '#F8FAFC',
                      fontWeight: 600,
                      cursor: 'pointer',
                    }}
                  >
                    {res}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </ModalSheet>
      )}

      {/* Guide Modal */}
      {showGuide && (
        <ModalSheet title="Face Guide • ফেস গাইড" onClose={() => setShowGuide(false)}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div
              style={{
                padding: 14,
                borderRadius: 14,
                background: 'rgba(0,229,195,0.08)',
                border: '1px solid rgba(0,229,195,0.3)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#00E5C3', fontWeight: 700, marginBottom: 8 }}>
                <CheckCircle2 size={18} />
                <span>Works Best • সেরা ফলাফলের জন্য</span>
              </div>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, lineHeight: 1.65, color: '#E2E8F0' }}>
                <li>Front-facing portrait looking straight ahead • সরাসরি সামনের দিকে তাকানো ছবি</li>
                <li>For masks/ghost/cartoons, pin Eyes, Nose & Mouth • মাস্ক বা ভূতের ছবিতে চোখ-নাক-মুখ পিন করুন</li>
                <li>Use 2D Masks & Voice Changer anytime • যেকোনো সময় ২ডি মাস্ক ও ভয়েস চেঞ্জার ব্যবহার করুন</li>
              </ul>
            </div>

            <div
              style={{
                padding: 14,
                borderRadius: 14,
                background: 'rgba(255,59,92,0.08)',
                border: '1px solid rgba(255,59,92,0.3)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#FF3B5C', fontWeight: 700, marginBottom: 8 }}>
                <XCircle size={18} />
                <span>Avoid • যা এড়িয়ে চলবেন</span>
              </div>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, lineHeight: 1.65, color: '#E2E8F0' }}>
                <li>Blurry low-res images • অতিরিক্ত ঝাপসা ছবি</li>
                <li>Harsh backlighting hiding your face • মুখের পেছনে অতিরিক্ত আলো</li>
              </ul>
            </div>
          </div>
        </ModalSheet>
      )}
    </div>
  );
}

function IconBtn({
  label,
  onClick,
  children,
}: {
  label: string;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      onClick={onClick}
      aria-label={label}
      title={label}
      style={{
        minWidth: 42,
        minHeight: 42,
        borderRadius: 14,
        background: 'rgba(20, 24, 36, 0.82)',
        border: '1px solid rgba(255,255,255,0.14)',
        color: '#F8FAFC',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        cursor: 'pointer',
      }}
    >
      {children}
    </button>
  );
}

function ModalSheet({
  title,
  onClose,
  children,
}: {
  title: string;
  onClose: () => void;
  children: React.ReactNode;
}) {
  return (
    <div
      style={{
        position: 'absolute',
        inset: 0,
        zIndex: 40,
        background: 'rgba(0,0,0,0.65)',
        display: 'flex',
        alignItems: 'flex-end',
        justifyContent: 'center',
      }}
      onClick={onClose}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          width: '100%',
          maxWidth: 540,
          maxHeight: '85vh',
          overflowY: 'auto',
          background: '#131722',
          borderTopLeftRadius: 24,
          borderTopRightRadius: 24,
          borderTop: '1px solid rgba(255,255,255,0.12)',
          padding: '20px 20px 32px',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 18 }}>
          <h2 className="font-display" style={{ margin: 0, fontSize: 18, fontWeight: 700 }}>
            {title}
          </h2>
          <button
            onClick={onClose}
            style={{
              background: 'rgba(255,255,255,0.08)',
              border: 'none',
              color: '#F8FAFC',
              borderRadius: 10,
              padding: 8,
              cursor: 'pointer',
            }}
          >
            <X size={18} />
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}

function RowToggle({
  icon,
  label,
  valueLabel,
  onClick,
}: {
  icon: React.ReactNode;
  label: string;
  valueLabel: string;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      style={{
        width: '100%',
        padding: '12px 14px',
        borderRadius: 14,
        background: 'rgba(255,255,255,0.04)',
        border: '1px solid rgba(255,255,255,0.1)',
        color: '#F8FAFC',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        cursor: 'pointer',
      }}
    >
      <span style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 13 }}>{icon}{label}</span>
      <span style={{ color: '#00E5C3', fontWeight: 700, fontSize: 12 }}>{valueLabel}</span>
    </button>
  );
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}
