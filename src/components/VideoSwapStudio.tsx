import React, { useEffect, useRef, useState } from 'react';
import {
  FaceLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import {
  ArrowLeft,
  Camera,
  Check,
  Download,
  ImagePlus,
  Loader2,
  Pause,
  Play,
  Sparkles,
  Users,
  Volume2,
} from 'lucide-react';
import type { DemoFaceMeta } from '../data/demoFaces';
import { createResilientLandmarker, loadMediaPipeVision } from '../utils/faceDetectHelper';
import { buildFaceMeshTopology } from '../utils/faceMeshTriangulation';
import { FaceWarpGlRenderer, type FaceSwapDrawTarget } from '../utils/faceWarpGl';
import { MASK_OVERLAY_PRESETS, type MaskOverlayId } from '../utils/maskOverlay2d';
import { LandmarkOneEuroSmoother } from '../utils/oneEuroFilter';
import {
  ProfileHeadTracker,
  resolveVideoFacesWithTrajectory,
  scanVideoForPeople,
  type DetectedVideoPerson,
  type VideoTrajectoryKeyframe,
} from '../utils/videoFaceTracker';
import {
  createProcessedVoiceSession,
  VOICE_PRESETS,
  type VoicePresetId,
} from '../utils/voiceChanger';

export interface CharacterAsset extends DemoFaceMeta {
  image: HTMLImageElement;
  landmarks: NormalizedLandmark[];
}

interface VideoSwapStudioProps {
  videoUrl: string;
  faces: DemoFaceMeta[];
  loadedFacesMap: Map<string, CharacterAsset>;
  imageLandmarker: FaceLandmarker | null;
  opacity: number;
  smoothing: number;
  maskOverlayId: MaskOverlayId;
  voicePreset: VoicePresetId;
  customAudioBlob: Blob | null;
  dubCustomAudio: boolean;
  onSelectMaskOverlay: (id: MaskOverlayId) => void;
  onOpenVoiceModal: () => void;
  onUploadCharacterFace: (e: React.ChangeEvent<HTMLInputElement>) => void;
  onSavedVideo: (msg: string) => void;
  onError: (msg: string) => void;
  onClose: () => void;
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

export const VideoSwapStudio: React.FC<VideoSwapStudioProps> = ({
  videoUrl,
  faces,
  loadedFacesMap,
  opacity,
  smoothing,
  maskOverlayId,
  voicePreset,
  customAudioBlob,
  dubCustomAudio,
  onSelectMaskOverlay,
  onOpenVoiceModal,
  onUploadCharacterFace,
  onSavedVideo,
  onError,
  onClose,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const detectCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const uploadCharRef = useRef<HTMLInputElement | null>(null);
  const rendererRef = useRef<FaceWarpGlRenderer | null>(null);
  const videoLmRef = useRef<FaceLandmarker | null>(null);
  const imageLmRef = useRef<FaceLandmarker | null>(null);

  const smoothersRef = useRef<Map<string, LandmarkOneEuroSmoother>>(new Map());
  const anchorsRef = useRef<Map<string, { x: number; y: number }>>(new Map());
  const liveSnapshotsRef = useRef<Map<string, VideoTrajectoryKeyframe>>(new Map());
  const headTrackerRef = useRef<ProfileHeadTracker>(new ProfileHeadTracker());
  const peopleRef = useRef<DetectedVideoPerson[]>([]);
  const loadedFacesMapRef = useRef(loadedFacesMap);
  loadedFacesMapRef.current = loadedFacesMap;

  const scrubberRef = useRef<HTMLInputElement | null>(null);
  const timeLabelRef = useRef<HTMLSpanElement | null>(null);
  const prevVideoTimeMsRef = useRef<number>(-1000);
  const forceSeekResetRef = useRef<boolean>(true);
  const lastMonotonicRef = useRef<number>(0);

  const [people, setPeople] = useState<DetectedVideoPerson[]>([]);
  const [selectedPersonId, setSelectedPersonId] = useState<string | null>(null);
  const [isScanning, setIsScanning] = useState(true);
  const [scanProgress, setScanProgress] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTimeSec, setCurrentTimeSec] = useState(0);
  const [durationSec, setDurationSec] = useState(0);
  const [isExporting, setIsExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState(0);
  const [showMasksRow, setShowMasksRow] = useState(false);

  peopleRef.current = people;

  const opacityRef = useRef(opacity);
  opacityRef.current = opacity;
  const smoothingRef = useRef(smoothing);
  smoothingRef.current = smoothing;
  const maskOverlayRef = useRef(maskOverlayId);
  maskOverlayRef.current = maskOverlayId;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const targetCanvas = canvas;
    const renderer = new FaceWarpGlRenderer(targetCanvas);
    const topology = buildFaceMeshTopology(FaceLandmarker.FACE_LANDMARKS_TESSELATION);
    renderer.setTriangulation(topology.triangles, topology.vertexAlphas);
    rendererRef.current = renderer;

    let cancelled = false;
    async function setupAndScan() {
      const video = videoRef.current;
      if (!video) return;

      setIsScanning(true);
      try {
        await new Promise<void>((resolve, reject) => {
          const onReady = () => {
            cleanup();
            resolve();
          };
          const onErr = () => {
            cleanup();
            reject(new Error('Could not load video'));
          };
          const cleanup = () => {
            video.removeEventListener('loadeddata', onReady);
            video.removeEventListener('error', onErr);
          };
          if (video.readyState >= 2) {
            resolve();
            return;
          }
          video.addEventListener('loadeddata', onReady);
          video.addEventListener('error', onErr);
        });

        if (cancelled) return;
        setDurationSec(video.duration || 0);

        // Lightweight HD cap (720p) keeps WebGL rendering & export super fast and lag-free
        const maxSide = 720;
        const scale = Math.min(1, maxSide / Math.max(1, video.videoWidth, video.videoHeight));
        const renderW = Math.max(160, Math.round(video.videoWidth * scale));
        const renderH = Math.max(160, Math.round(video.videoHeight * scale));
        targetCanvas.width = renderW;
        targetCanvas.height = renderH;
        detectCanvasRef.current = document.createElement('canvas');

        const vision = await loadMediaPipeVision();
        const [vLm, iLm] = await Promise.all([
          createResilientLandmarker(vision, 'VIDEO', 5),
          createResilientLandmarker(vision, 'IMAGE', 5),
        ]);
        if (cancelled) {
          vLm.close();
          iLm.close();
          return;
        }
        videoLmRef.current = vLm;
        imageLmRef.current = iLm;

        const detected = await scanVideoForPeople(video, iLm, setScanProgress);
        if (cancelled) return;

        setPeople(detected);
        if (detected.length > 0) {
          setSelectedPersonId(detected[0].id);
        } else {
          onError('No faces detected in this video • এই ভিডিওতে কোনো মুখ পাওয়া যায়নি');
        }
      } catch {
        if (!cancelled) {
          onError('Could not process selected video • ভিডিওটি প্রসেস করা যায়নি');
        }
      } finally {
        if (!cancelled) {
          setIsScanning(false);
        }
      }
    }

    setupAndScan();

    return () => {
      cancelled = true;
      videoLmRef.current?.close();
      imageLmRef.current?.close();
      renderer.dispose();
      if (rendererRef.current === renderer) {
        rendererRef.current = null;
      }
    };
  }, [videoUrl]);

  useEffect(() => {
    const renderer = rendererRef.current;
    if (!renderer || loadedFacesMap.size === 0) return;
    const entries = Array.from(loadedFacesMap.values()).map((asset) => ({
      faceKey: asset.id,
      image: asset.image,
      srcLandmarks: asset.landmarks,
    }));
    renderer.preloadCharacterAssets(entries);
  }, [loadedFacesMap, isScanning]);

  const renderCurrentVideoFrame = (monotonicMs: number) => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const detectCanvas = detectCanvasRef.current;
    const renderer = rendererRef.current;
    const vLm = videoLmRef.current;
    const iLm = imageLmRef.current;
    if (!video || !canvas || !detectCanvas || !renderer || video.readyState < 2) return;

    const stagedFrame = renderer.stageSourceFrame(video, canvas.width, canvas.height);

    const targets: FaceSwapDrawTarget[] = [];
    const maskLandmarksList: Array<Array<{ x: number; y: number; z?: number }>> = [];
    const videoTimeMs = Math.round((video.currentTime || 0) * 1000);
    const isSeekOrDiscontinuity =
      forceSeekResetRef.current || Math.abs(videoTimeMs - prevVideoTimeMsRef.current) > 350;
    forceSeekResetRef.current = false;
    prevVideoTimeMsRef.current = videoTimeMs;

    if ((vLm || iLm) && peopleRef.current.length > 0) {
      const resolved = resolveVideoFacesWithTrajectory(
        vLm,
        iLm,
        stagedFrame,
        detectCanvas,
        peopleRef.current,
        anchorsRef.current,
        smoothersRef.current,
        liveSnapshotsRef.current,
        headTrackerRef.current,
        videoTimeMs,
        monotonicMs,
        smoothingRef.current,
        isSeekOrDiscontinuity,
      );

      for (const m of resolved) {
        maskLandmarksList.push(m.smoothedLandmarks);
        if (!m.assignedFaceId) continue;
        const asset = loadedFacesMapRef.current.get(m.assignedFaceId);
        if (!asset) continue;
        targets.push({
          personKey: m.personId,
          faceKey: asset.id,
          faceImage: asset.image,
          srcLandmarks: asset.landmarks,
          liveLandmarks: m.smoothedLandmarks,
          jawOpen: m.jawOpen,
          opacityScale: m.opacityScale,
        });
      }
    }

    renderer.renderMultiFaceFrame(
      stagedFrame,
      canvas.width,
      canvas.height,
      false,
      targets,
      opacityRef.current,
      maskOverlayRef.current,
      maskLandmarksList,
    );
  };

  useEffect(() => {
    if (isScanning) return;
    let rafId = 0;
    let vfcId = 0;
    let cancelled = false;
    let lastVideoTime = -1;
    let lastReactSyncMs = 0;

    const videoWithCb = videoRef.current as (HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: () => void) => number;
      cancelVideoFrameCallback?: (handle: number) => void;
    }) | null;

    const processFrame = () => {
      const video = videoRef.current;
      if (video && video.readyState >= 2) {
        const ct = video.currentTime;
        if (ct !== lastVideoTime) {
          lastVideoTime = ct;
          if (scrubberRef.current) {
            scrubberRef.current.value = String(ct);
          }
          if (timeLabelRef.current) {
            timeLabelRef.current.textContent = `${ct.toFixed(1)}s`;
          }
          const perfNow = performance.now();
          if (perfNow - lastReactSyncMs > 500 || video.paused) {
            lastReactSyncMs = perfNow;
            setCurrentTimeSec(ct);
          }
          const now = Math.max(perfNow, lastMonotonicRef.current + 1);
          lastMonotonicRef.current = now;
          renderCurrentVideoFrame(now);
        }
        if (!video.paused && video.ended) {
          setCurrentTimeSec(video.currentTime);
          setIsPlaying(false);
        }
      }
    };

    if (videoWithCb?.requestVideoFrameCallback) {
      const onVideoFrame = () => {
        if (cancelled) return;
        processFrame();
        vfcId = videoWithCb.requestVideoFrameCallback!(onVideoFrame);
      };
      vfcId = videoWithCb.requestVideoFrameCallback(onVideoFrame);
    } else {
      const loop = () => {
        if (cancelled) return;
        processFrame();
        rafId = requestAnimationFrame(loop);
      };
      rafId = requestAnimationFrame(loop);
    }

    const initialTimer = window.setTimeout(() => {
      if (cancelled) return;
      forceSeekResetRef.current = true;
      const now = Math.max(performance.now(), lastMonotonicRef.current + 1);
      lastMonotonicRef.current = now;
      renderCurrentVideoFrame(now);
    }, 50);

    return () => {
      cancelled = true;
      window.clearTimeout(initialTimer);
      if (rafId) cancelAnimationFrame(rafId);
      if (vfcId && videoWithCb?.cancelVideoFrameCallback) {
        videoWithCb.cancelVideoFrameCallback(vfcId);
      }
    };
  }, [isScanning]);

  // Immediately re-render current paused frame when face assignments, opacity, or mask change
  useEffect(() => {
    if (isScanning) return;
    const video = videoRef.current;
    if (!video || !video.paused) return;
    forceSeekResetRef.current = true;
    const now = Math.max(performance.now(), lastMonotonicRef.current + 1);
    lastMonotonicRef.current = now;
    renderCurrentVideoFrame(now);
  }, [isScanning, people, opacity, maskOverlayId, loadedFacesMap]);

  const handleAssignFace = (faceId: string | null) => {
    if (!selectedPersonId) return;
    setPeople((prev) =>
      prev.map((p) => (p.id === selectedPersonId ? { ...p, assignedFaceId: faceId } : p)),
    );
  };

  const togglePlay = async () => {
    const video = videoRef.current;
    if (!video || isScanning || isExporting) return;
    if (video.paused || video.ended) {
      if (video.ended) {
        video.currentTime = 0;
        smoothersRef.current.clear();
        anchorsRef.current.clear();
        liveSnapshotsRef.current.clear();
        headTrackerRef.current.clear();
        forceSeekResetRef.current = true;
      }
      await video.play();
      setIsPlaying(true);
    } else {
      video.pause();
      setCurrentTimeSec(video.currentTime);
      setIsPlaying(false);
    }
  };

  const handleSeek = (val: number) => {
    const video = videoRef.current;
    if (!video || isExporting) return;
    smoothersRef.current.clear();
    anchorsRef.current.clear();
    liveSnapshotsRef.current.clear();
    headTrackerRef.current.clear();
    forceSeekResetRef.current = true;
    video.currentTime = val;
    if (scrubberRef.current) scrubberRef.current.value = String(val);
    if (timeLabelRef.current) timeLabelRef.current.textContent = `${val.toFixed(1)}s`;
    setCurrentTimeSec(val);
    if (video.paused) {
      const renderOnce = () => {
        const now = Math.max(performance.now(), lastMonotonicRef.current + 1);
        lastMonotonicRef.current = now;
        renderCurrentVideoFrame(now);
      };
      video.addEventListener('seeked', renderOnce, { once: true });
    }
  };

  const handleExportVideo = async () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || isScanning || isExporting) return;

    setIsExporting(true);
    setExportProgress(0);
    setIsPlaying(false);
    video.pause();
    video.currentTime = 0;
    smoothersRef.current.clear();
    anchorsRef.current.clear();
    liveSnapshotsRef.current.clear();
    headTrackerRef.current.clear();
    forceSeekResetRef.current = true;

    await new Promise<void>((r) => {
      const onSeeked = () => {
        video.removeEventListener('seeked', onSeeked);
        r();
      };
      if (video.currentTime < 0.05) {
        r();
      } else {
        video.addEventListener('seeked', onSeeked, { once: true });
      }
    });

    const canvasStream = canvas.captureStream(30);
    const tracks = [...canvasStream.getVideoTracks()];

    const videoAny = video as HTMLVideoElement & {
      captureStream?: () => MediaStream;
      mozCaptureStream?: () => MediaStream;
    };
    let voiceCleanup: (() => void) | null = null;
    try {
      const origStream = videoAny.captureStream?.() ?? videoAny.mozCaptureStream?.() ?? null;
      const needsVoiceDsp =
        voicePreset !== 'original' || (dubCustomAudio && customAudioBlob !== null);

      if (needsVoiceDsp) {
        const session = await createProcessedVoiceSession(
          origStream,
          voicePreset,
          customAudioBlob,
          dubCustomAudio,
          false,
        );
        voiceCleanup = session.cleanup;
        const processedAudio = session.audioStream.getAudioTracks();
        if (processedAudio.length > 0) {
          tracks.push(processedAudio[0]);
        }
      } else {
        const audioTracks = origStream?.getAudioTracks() ?? [];
        if (audioTracks.length > 0) {
          tracks.push(audioTracks[0]);
        }
      }
    } catch {
      // Proceed cleanly with video stream if browser restricts audio capture
    }

    const combined = new MediaStream(tracks);
    const mimeType = MediaRecorder.isTypeSupported('video/mp4')
      ? 'video/mp4'
      : MediaRecorder.isTypeSupported('video/webm;codecs=vp9,opus')
        ? 'video/webm;codecs=vp9,opus'
        : 'video/webm';

    const ext = mimeType.includes('mp4') ? 'mp4' : 'webm';
    const fileName = `FaceSwapVideo_${Date.now()}.${ext}`;
    const chunks: Blob[] = [];
    const recorder = new MediaRecorder(combined, {
      mimeType,
      videoBitsPerSecond: 3_500_000,
    });
    recorder.ondataavailable = (ev) => {
      if (ev.data.size > 0) chunks.push(ev.data);
    };

    const progressTimer = window.setInterval(() => {
      if (video.duration > 0) {
        setExportProgress(Math.min(99, Math.round((video.currentTime / video.duration) * 100)));
      }
    }, 120);

    recorder.onstop = async () => {
      window.clearInterval(progressTimer);
      voiceCleanup?.();
      setExportProgress(100);
      const blob = new Blob(chunks, { type: mimeType });

      if (window.AndroidBridge?.saveVideoBase64) {
        try {
          const b64 = await blobToBase64(blob);
          const ok = window.AndroidBridge.saveVideoBase64(b64, fileName, mimeType);
          if (ok) {
            onSavedVideo('Swapped video saved to Movies/FaceSwapCam • ভিডিও গ্যালারিতে সেভ হয়েছে');
            setIsExporting(false);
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
      const dlUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = dlUrl;
      a.download = fileName;
      a.click();
      setTimeout(() => URL.revokeObjectURL(urlOrBlob(dlUrl)), 5000);
      onSavedVideo('Swapped video saved • ভিডিও সেভ হয়েছে');
      setIsExporting(false);
    };

    recorder.start(250);
    video.loop = false;

    const onEnded = () => {
      video.removeEventListener('ended', onEnded);
      setTimeout(() => {
        if (recorder.state !== 'inactive') recorder.stop();
      }, 150);
    };
    video.addEventListener('ended', onEnded, { once: true });

    try {
      await video.play();
    } catch {
      window.clearInterval(progressTimer);
      voiceCleanup?.();
      if (recorder.state !== 'inactive') recorder.stop();
      setIsExporting(false);
      onError('Could not play video for export • ভিডিও এক্সপোর্ট করা যায়নি');
    }
  };

  const selectedPerson = people.find((p) => p.id === selectedPersonId) ?? null;
  const activeVoicePreset = VOICE_PRESETS.find((v) => v.id === voicePreset) ?? VOICE_PRESETS[0];

  return (
    <div
      style={{
        position: 'absolute',
        inset: 0,
        zIndex: 35,
        background: '#090B10',
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      <video
        ref={videoRef}
        src={videoUrl}
        playsInline
        crossOrigin="anonymous"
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

      {/* Top Studio Header */}
      <header
        style={{
          padding: 'calc(env(safe-area-inset-top, 12px) + 8px) 14px 10px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          borderBottom: '1px solid rgba(255,255,255,0.08)',
          background: 'rgba(13, 17, 26, 0.94)',
        }}
      >
        <button
          onClick={onClose}
          disabled={isExporting}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            padding: '8px 12px',
            borderRadius: 12,
            background: 'rgba(255,255,255,0.06)',
            border: '1px solid rgba(255,255,255,0.12)',
            color: '#F8FAFC',
            fontSize: 12,
            fontWeight: 600,
            cursor: 'pointer',
          }}
        >
          <ArrowLeft size={16} />
          <span>Camera • ক্যামেরা</span>
        </button>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <Users size={16} color="#00E5C3" />
          <span style={{ fontSize: 13, fontWeight: 700 }}>Video Studio • ভিডিও স্টুডিও</span>
        </div>

        <button
          onClick={handleExportVideo}
          disabled={isScanning || isExporting || people.length === 0}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            padding: '8px 12px',
            borderRadius: 12,
            background: isExporting || isScanning ? 'rgba(0,229,195,0.2)' : '#00E5C3',
            color: isExporting || isScanning ? '#00E5C3' : '#090B10',
            border: 'none',
            fontSize: 12,
            fontWeight: 700,
            cursor: 'pointer',
          }}
        >
          <Download size={15} />
          <span>{isExporting ? `${exportProgress}%` : 'Save • সেভ'}</span>
        </button>
      </header>

      {/* Main Canvas Stage (Full Natural Aspect, Zero Zoom) */}
      <div style={{ position: 'relative', flex: 1, minHeight: 0, display: 'flex', alignItems: 'center', justifyContent: 'center', background: '#05070B' }}>
        <canvas
          ref={canvasRef}
          style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
        />

        {(isScanning || isExporting) && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              background: 'rgba(9,11,16,0.78)',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 10,
            }}
          >
            <Loader2 size={32} color="#00E5C3" className="animate-spin" />
            <div style={{ fontSize: 14, fontWeight: 700, color: '#F8FAFC' }}>
              {isScanning
                ? `Scanning faces (${scanProgress}%) • মুখ খোঁজা হচ্ছে (${scanProgress}%)`
                : `Saving swapped video (${exportProgress}%) • ভিডিও সেভ হচ্ছে (${exportProgress}%)`}
            </div>
          </div>
        )}
      </div>

      {/* Controls + Detected Faces + 2D Masks + Voice + Face Assignment Deck */}
      <div
        style={{
          background: '#111521',
          borderTop: '1px solid rgba(255,255,255,0.1)',
          padding: '10px 12px calc(env(safe-area-inset-bottom, 12px) + 12px)',
          display: 'flex',
          flexDirection: 'column',
          gap: 8,
        }}
      >
        {/* Scrubber + Quick Mask / Voice pills */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button
            onClick={togglePlay}
            disabled={isScanning || isExporting}
            style={{
              width: 38,
              height: 38,
              borderRadius: 12,
              border: '1px solid rgba(255,255,255,0.14)',
              background: 'rgba(255,255,255,0.06)',
              color: '#00E5C3',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
              flexShrink: 0,
            }}
          >
            {isPlaying ? <Pause size={17} /> : <Play size={17} />}
          </button>
          <input
            ref={scrubberRef}
            type="range"
            min={0}
            max={Math.max(0.1, durationSec)}
            step={0.05}
            defaultValue={currentTimeSec}
            onChange={(e) => handleSeek(Number(e.target.value))}
            style={{ flex: 1, accentColor: '#00E5C3' }}
          />
          <span
            ref={timeLabelRef}
            style={{ fontSize: 11, color: '#9CA3B8', minWidth: 38, textAlign: 'right' }}
          >
            {currentTimeSec.toFixed(1)}s
          </span>
          <button
            onClick={() => setShowMasksRow((v) => !v)}
            style={{
              padding: '6px 9px',
              borderRadius: 10,
              border: `1px solid ${maskOverlayId !== 'none' || showMasksRow ? '#00E5C3' : 'rgba(255,255,255,0.14)'}`,
              background: maskOverlayId !== 'none' || showMasksRow ? 'rgba(0,229,195,0.16)' : 'rgba(255,255,255,0.05)',
              color: '#F8FAFC',
              display: 'flex',
              alignItems: 'center',
              gap: 4,
              fontSize: 10,
              fontWeight: 700,
              cursor: 'pointer',
              flexShrink: 0,
            }}
          >
            <Sparkles size={13} color="#00E5C3" />
            <span>Mask</span>
          </button>
          <button
            onClick={onOpenVoiceModal}
            style={{
              padding: '6px 9px',
              borderRadius: 10,
              border: `1px solid ${voicePreset !== 'original' ? '#00E5C3' : 'rgba(255,255,255,0.14)'}`,
              background: voicePreset !== 'original' ? 'rgba(0,229,195,0.16)' : 'rgba(255,255,255,0.05)',
              color: '#F8FAFC',
              display: 'flex',
              alignItems: 'center',
              gap: 4,
              fontSize: 10,
              fontWeight: 700,
              cursor: 'pointer',
              flexShrink: 0,
            }}
          >
            <Volume2 size={13} color="#00E5C3" />
            <span>{activeVoicePreset.emoji}</span>
          </button>
        </div>

        {/* Optional Static 2D Mask Filter Strip */}
        {showMasksRow && (
          <div className="no-scrollbar" style={{ display: 'flex', gap: 6, overflowX: 'auto', paddingBottom: 2 }}>
            {MASK_OVERLAY_PRESETS.map((m) => {
              const active = maskOverlayId === m.id;
              return (
                <button
                  key={m.id}
                  onClick={() => onSelectMaskOverlay(m.id)}
                  style={{
                    padding: '5px 10px',
                    borderRadius: 999,
                    border: active ? '1.5px solid #00E5C3' : '1px solid rgba(255,255,255,0.14)',
                    background: active ? 'rgba(0,229,195,0.16)' : 'rgba(255,255,255,0.04)',
                    color: '#F8FAFC',
                    fontSize: 10,
                    fontWeight: 600,
                    display: 'flex',
                    alignItems: 'center',
                    gap: 4,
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

        {/* Detected Faces Row */}
        {people.length > 0 && (
          <div>
            <div style={{ fontSize: 11, color: '#9CA3B8', marginBottom: 4 }}>
              1. Tap a face in video • ভিডিওর মুখ বেছে নিন ({people.length} found):
            </div>
            <div className="no-scrollbar" style={{ display: 'flex', gap: 8, overflowX: 'auto' }}>
              {people.map((person) => {
                const isSelected = person.id === selectedPersonId;
                const assignedMeta = person.assignedFaceId
                  ? faces.find((f) => f.id === person.assignedFaceId)
                  : null;
                return (
                  <button
                    key={person.id}
                    onClick={() => setSelectedPersonId(person.id)}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 8,
                      padding: '5px 10px',
                      borderRadius: 14,
                      border: isSelected ? '2px solid #00E5C3' : '1px solid rgba(255,255,255,0.12)',
                      background: isSelected ? 'rgba(0,229,195,0.14)' : 'rgba(255,255,255,0.04)',
                      color: '#F8FAFC',
                      cursor: 'pointer',
                      flexShrink: 0,
                    }}
                  >
                    {person.thumbnailUrl && (
                      <img
                        src={person.thumbnailUrl}
                        alt={person.labelEn}
                        style={{ width: 34, height: 34, borderRadius: 10, objectFit: 'cover' }}
                      />
                    )}
                    <div style={{ textAlign: 'left' }}>
                      <div style={{ fontSize: 11, fontWeight: 700 }}>{person.labelEn}</div>
                      <div style={{ fontSize: 10, color: '#9CA3B8' }}>{person.labelBn}</div>
                      <div style={{ fontSize: 10, color: '#00E5C3', fontWeight: 600 }}>
                        {assignedMeta ? `→ ${assignedMeta.nameEn}` : 'Original • আসল'}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Swap Target Face Carousel */}
        {selectedPerson && (
          <div>
            <div style={{ fontSize: 11, color: '#9CA3B8', marginBottom: 4 }}>
              2. Replace {selectedPerson.labelEn} ({selectedPerson.labelBn}) with • নতুন মুখ দিন:
            </div>
            <div className="no-scrollbar" style={{ display: 'flex', gap: 8, overflowX: 'auto' }}>
              <button
                onClick={() => handleAssignFace(null)}
                style={{
                  minWidth: 62,
                  height: 70,
                  borderRadius: 14,
                  background: 'rgba(20,24,36,0.9)',
                  border: selectedPerson.assignedFaceId === null ? '2px solid #00E5C3' : '1px solid rgba(255,255,255,0.12)',
                  color: '#F8FAFC',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: 3,
                  cursor: 'pointer',
                  flexShrink: 0,
                }}
              >
                <Camera size={18} color={selectedPerson.assignedFaceId === null ? '#00E5C3' : '#9CA3B8'} />
                <span style={{ fontSize: 10, fontWeight: 600 }}>Original</span>
                <span style={{ fontSize: 9, color: '#9CA3B8' }}>আসল</span>
              </button>

              {faces.map((face) => {
                const active = selectedPerson.assignedFaceId === face.id;
                return (
                  <button
                    key={face.id}
                    onClick={() => handleAssignFace(face.id)}
                    style={{
                      position: 'relative',
                      minWidth: 64,
                      height: 70,
                      borderRadius: 14,
                      padding: 4,
                      background: active ? 'rgba(0,229,195,0.16)' : 'rgba(20,24,36,0.9)',
                      border: active ? '2px solid #00E5C3' : '1px solid rgba(255,255,255,0.12)',
                      color: '#F8FAFC',
                      display: 'flex',
                      flexDirection: 'column',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      cursor: 'pointer',
                      flexShrink: 0,
                    }}
                  >
                    <img
                      src={face.src}
                      alt={face.nameEn}
                      style={{ width: 38, height: 38, borderRadius: 10, objectFit: 'cover' }}
                    />
                    <span style={{ fontSize: 9, fontWeight: 600 }}>{face.nameEn}</span>
                    <span style={{ fontSize: 8, color: '#9CA3B8' }}>{face.nameBn}</span>
                    {active && (
                      <span
                        style={{
                          position: 'absolute',
                          top: 3,
                          right: 3,
                          background: '#00E5C3',
                          color: '#090B10',
                          borderRadius: '50%',
                          width: 16,
                          height: 16,
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                        }}
                      >
                        <Check size={11} />
                      </span>
                    )}
                  </button>
                );
              })}

              <button
                onClick={() => uploadCharRef.current?.click()}
                style={{
                  minWidth: 66,
                  height: 70,
                  borderRadius: 14,
                  background: 'rgba(20,24,36,0.9)',
                  border: '1px dashed rgba(0,229,195,0.55)',
                  color: '#00E5C3',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: 3,
                  cursor: 'pointer',
                  flexShrink: 0,
                }}
              >
                <ImagePlus size={18} />
                <span style={{ fontSize: 10, fontWeight: 600 }}>Upload</span>
                <span style={{ fontSize: 9, color: '#9CA3B8' }}>আপলোড</span>
              </button>
              <input
                ref={uploadCharRef}
                type="file"
                accept="image/*"
                style={{ display: 'none' }}
                onChange={onUploadCharacterFace}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

function urlOrBlob(url: string) {
  return url;
}
