import React, { useRef, useState } from 'react';
import { Check, Crosshair, RotateCcw, X } from 'lucide-react';
import {
  defaultPinsForImage,
  type ManualFacePins,
} from '../utils/manualFaceLandmarks';

type JointKey = keyof ManualFacePins;

const JOINT_ORDER: Array<{
  key: JointKey;
  labelEn: string;
  labelBn: string;
  color: string;
}> = [
  { key: 'leftEye', labelEn: 'Left Eye', labelBn: 'বাম চোখ', color: '#00E5C3' },
  { key: 'rightEye', labelEn: 'Right Eye', labelBn: 'ডান চোখ', color: '#38BDF8' },
  { key: 'nose', labelEn: 'Nose', labelBn: 'নাক', color: '#F5B700' },
  { key: 'mouth', labelEn: 'Mouth', labelBn: 'মুখ', color: '#FF3B5C' },
];

interface JointCalibratorModalProps {
  imageSrc: string;
  initialPins?: ManualFacePins;
  titleHint?: string;
  onConfirm: (pins: ManualFacePins) => void;
  onCancel: () => void;
}

export const JointCalibratorModal: React.FC<JointCalibratorModalProps> = ({
  imageSrc,
  initialPins,
  titleHint,
  onConfirm,
  onCancel,
}) => {
  const [pins, setPins] = useState<ManualFacePins>(initialPins ?? defaultPinsForImage());
  const [activeJoint, setActiveJoint] = useState<JointKey>('leftEye');
  const [draggingKey, setDraggingKey] = useState<JointKey | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);

  const updatePointFromClient = (key: JointKey, clientX: number, clientY: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = Math.min(0.96, Math.max(0.04, (clientX - rect.left) / rect.width));
    const ny = Math.min(0.96, Math.max(0.04, (clientY - rect.top) / rect.height));
    setPins((prev) => ({
      ...prev,
      [key]: { x: nx, y: ny },
    }));
  };

  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (draggingKey) return;
    updatePointFromClient(activeJoint, e.clientX, e.clientY);
    const idx = JOINT_ORDER.findIndex((j) => j.key === activeJoint);
    if (idx >= 0 && idx < JOINT_ORDER.length - 1) {
      setActiveJoint(JOINT_ORDER[idx + 1].key);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingKey) return;
    e.preventDefault();
    updatePointFromClient(draggingKey, e.clientX, e.clientY);
  };

  const handlePointerUp = () => {
    setDraggingKey(null);
  };

  return (
    <div
      style={{
        position: 'absolute',
        inset: 0,
        zIndex: 60,
        background: 'rgba(5, 7, 11, 0.94)',
        display: 'flex',
        flexDirection: 'column',
        padding: 'calc(env(safe-area-inset-top, 12px) + 8px) 14px calc(env(safe-area-inset-bottom, 12px) + 14px)',
        gap: 12,
      }}
    >
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 15, fontWeight: 700, color: '#F8FAFC' }}>
            <Crosshair size={17} color="#00E5C3" />
            <span>Pin Face Joints • চোখ, নাক ও মুখ সিলেক্ট করুন</span>
          </div>
          <div style={{ fontSize: 11, color: '#9CA3B8', marginTop: 2 }}>
            {titleHint ??
              'Tap or drag each pin onto the eyes, nose & mouth • প্রতিটি পিন টেনে বা ট্যাপ করে ঠিক জায়গায় বসান'}
          </div>
        </div>
        <button
          onClick={onCancel}
          aria-label="Close"
          style={{
            background: 'rgba(255,255,255,0.08)',
            border: '1px solid rgba(255,255,255,0.14)',
            color: '#F8FAFC',
            borderRadius: 10,
            padding: 8,
            cursor: 'pointer',
          }}
        >
          <X size={18} />
        </button>
      </div>

      {/* Joint selector pills */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: 6 }}>
        {JOINT_ORDER.map((j) => {
          const active = activeJoint === j.key;
          return (
            <button
              key={j.key}
              onClick={() => setActiveJoint(j.key)}
              style={{
                padding: '7px 4px',
                borderRadius: 12,
                border: active ? `2px solid ${j.color}` : '1px solid rgba(255,255,255,0.12)',
                background: active ? 'rgba(255,255,255,0.10)' : 'rgba(20,24,36,0.8)',
                color: '#F8FAFC',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                gap: 2,
                cursor: 'pointer',
              }}
            >
              <span
                style={{
                  width: 9,
                  height: 9,
                  borderRadius: '50%',
                  background: j.color,
                }}
              />
              <span style={{ fontSize: 10, fontWeight: 700 }}>{j.labelEn}</span>
              <span style={{ fontSize: 9, color: '#9CA3B8' }}>{j.labelBn}</span>
            </button>
          );
        })}
      </div>

      {/* Interactive Image + Pins Stage */}
      <div
        style={{
          flex: 1,
          minHeight: 0,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          overflow: 'hidden',
        }}
      >
        <div
          ref={stageRef}
          onPointerDown={handleStagePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          style={{
            position: 'relative',
            maxWidth: '100%',
            maxHeight: '100%',
            aspectRatio: '1 / 1',
            touchAction: 'none',
            borderRadius: 18,
            overflow: 'hidden',
            border: '1px solid rgba(255,255,255,0.18)',
            background: '#0D111A',
            userSelect: 'none',
          }}
        >
          <img
            src={imageSrc}
            alt="Face calibration"
            draggable={false}
            style={{
              width: '100%',
              height: '100%',
              objectFit: 'fill',
              display: 'block',
              pointerEvents: 'none',
            }}
          />

          {/* Guide lines connecting eyes -> nose -> mouth */}
          <svg
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            style={{
              position: 'absolute',
              inset: 0,
              width: '100%',
              height: '100%',
              pointerEvents: 'none',
            }}
          >
            <line
              x1={pins.leftEye.x * 100}
              y1={pins.leftEye.y * 100}
              x2={pins.rightEye.x * 100}
              y2={pins.rightEye.y * 100}
              stroke="rgba(0, 229, 195, 0.75)"
              strokeWidth="0.6"
              strokeDasharray="1.5 1"
            />
            <line
              x1={(pins.leftEye.x + pins.rightEye.x) * 50}
              y1={(pins.leftEye.y + pins.rightEye.y) * 50}
              x2={pins.nose.x * 100}
              y2={pins.nose.y * 100}
              stroke="rgba(245, 183, 0, 0.75)"
              strokeWidth="0.6"
            />
            <line
              x1={pins.nose.x * 100}
              y1={pins.nose.y * 100}
              x2={pins.mouth.x * 100}
              y2={pins.mouth.y * 100}
              stroke="rgba(255, 59, 92, 0.75)"
              strokeWidth="0.6"
            />
          </svg>

          {JOINT_ORDER.map((j) => {
            const pt = pins[j.key];
            const isSelected = activeJoint === j.key || draggingKey === j.key;
            return (
              <div
                key={j.key}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
                  setActiveJoint(j.key);
                  setDraggingKey(j.key);
                }}
                style={{
                  position: 'absolute',
                  left: `${pt.x * 100}%`,
                  top: `${pt.y * 100}%`,
                  transform: 'translate(-50%, -50%)',
                  width: isSelected ? 36 : 30,
                  height: isSelected ? 36 : 30,
                  borderRadius: '50%',
                  background: 'rgba(9, 11, 16, 0.78)',
                  border: `3px solid ${j.color}`,
                  boxShadow: `0 0 12px ${j.color}`,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  cursor: 'grab',
                }}
              >
                <span
                  style={{
                    width: 8,
                    height: 8,
                    borderRadius: '50%',
                    background: j.color,
                  }}
                />
              </div>
            );
          })}
        </div>
      </div>

      {/* Actions */}
      <div style={{ display: 'flex', gap: 10 }}>
        <button
          onClick={() => setPins(defaultPinsForImage())}
          style={{
            padding: '12px 14px',
            borderRadius: 14,
            background: 'rgba(255,255,255,0.06)',
            border: '1px solid rgba(255,255,255,0.14)',
            color: '#F8FAFC',
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            fontSize: 12,
            fontWeight: 600,
            cursor: 'pointer',
          }}
        >
          <RotateCcw size={15} />
          <span>Reset • রিসেট</span>
        </button>

        <button
          onClick={() => onConfirm(pins)}
          style={{
            flex: 1,
            padding: '12px 16px',
            borderRadius: 14,
            background: '#00E5C3',
            border: 'none',
            color: '#090B10',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 8,
            fontSize: 13,
            fontWeight: 700,
            cursor: 'pointer',
          }}
        >
          <Check size={17} />
          <span>Apply Pins • সেভ ও ব্যবহার করুন</span>
        </button>
      </div>
    </div>
  );
};
