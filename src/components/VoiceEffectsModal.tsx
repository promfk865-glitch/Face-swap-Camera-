import React, { useRef, useState } from 'react';
import { Mic, Music, Play, Square, Upload, Volume2, X } from 'lucide-react';
import {
  VOICE_PRESETS,
  createProcessedVoiceSession,
  type VoicePresetId,
} from '../utils/voiceChanger';

interface VoiceEffectsModalProps {
  selectedPreset: VoicePresetId;
  customAudioName: string | null;
  customAudioBlob: Blob | null;
  dubCustomAudio: boolean;
  onSelectPreset: (id: VoicePresetId) => void;
  onToggleDubCustomAudio: (enabled: boolean) => void;
  onUploadCustomAudio: (file: File) => void;
  onClose: () => void;
}

export const VoiceEffectsModal: React.FC<VoiceEffectsModalProps> = ({
  selectedPreset,
  customAudioName,
  customAudioBlob,
  dubCustomAudio,
  onSelectPreset,
  onToggleDubCustomAudio,
  onUploadCustomAudio,
  onClose,
}) => {
  const audioInputRef = useRef<HTMLInputElement | null>(null);
  const [isTesting, setIsTesting] = useState(false);
  const testStopRef = useRef<(() => void) | null>(null);

  const stopTest = () => {
    testStopRef.current?.();
    testStopRef.current = null;
    setIsTesting(false);
  };

  const handleToggleTest = async () => {
    if (isTesting) {
      stopTest();
      return;
    }
    setIsTesting(true);
    let micStream: MediaStream | null = null;
    try {
      if (!(selectedPreset === 'custom' && customAudioBlob)) {
        micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      }
      const session = await createProcessedVoiceSession(
        micStream,
        selectedPreset,
        customAudioBlob,
        dubCustomAudio,
        true,
      );
      const timer = window.setTimeout(() => stopTest(), 4000);
      testStopRef.current = () => {
        window.clearTimeout(timer);
        session.cleanup();
        micStream?.getTracks().forEach((t) => t.stop());
      };
    } catch {
      micStream?.getTracks().forEach((t) => t.stop());
      setIsTesting(false);
    }
  };

  return (
    <div
      style={{
        position: 'absolute',
        inset: 0,
        zIndex: 55,
        background: 'rgba(0,0,0,0.68)',
        display: 'flex',
        alignItems: 'flex-end',
        justifyContent: 'center',
      }}
      onClick={() => {
        stopTest();
        onClose();
      }}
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
          borderTop: '1px solid rgba(255,255,255,0.14)',
          padding: '18px 18px calc(env(safe-area-inset-bottom, 12px) + 24px)',
          display: 'flex',
          flexDirection: 'column',
          gap: 14,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Volume2 size={18} color="#00E5C3" />
            <div>
              <div style={{ fontSize: 16, fontWeight: 700, color: '#F8FAFC' }}>
                Voice Changer • ভয়েস চেঞ্জার
              </div>
              <div style={{ fontSize: 11, color: '#9CA3B8' }}>
                Applies to Live Recording & Video Studio Export
              </div>
            </div>
          </div>
          <button
            onClick={() => {
              stopTest();
              onClose();
            }}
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

        {/* 7 Presets Grid */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 8 }}>
          {VOICE_PRESETS.map((p) => {
            const active = selectedPreset === p.id;
            return (
              <button
                key={p.id}
                onClick={() => onSelectPreset(p.id)}
                style={{
                  padding: '10px 6px',
                  borderRadius: 14,
                  border: active ? '2px solid #00E5C3' : '1px solid rgba(255,255,255,0.12)',
                  background: active ? 'rgba(0,229,195,0.16)' : 'rgba(255,255,255,0.04)',
                  color: '#F8FAFC',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: 3,
                  cursor: 'pointer',
                }}
              >
                <span style={{ fontSize: 20 }}>{p.emoji}</span>
                <span style={{ fontSize: 11, fontWeight: 700 }}>{p.nameEn}</span>
                <span style={{ fontSize: 10, color: '#9CA3B8' }}>{p.nameBn}</span>
              </button>
            );
          })}
        </div>

        {/* Upload Custom Voice / Audio Track */}
        <div
          style={{
            padding: 12,
            borderRadius: 16,
            background: 'rgba(255,255,255,0.04)',
            border: '1px solid rgba(0,229,195,0.28)',
            display: 'flex',
            flexDirection: 'column',
            gap: 10,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
              <Music size={16} color="#00E5C3" style={{ flexShrink: 0 }} />
              <div style={{ minWidth: 0 }}>
                <div style={{ fontSize: 12, fontWeight: 700, color: '#F8FAFC' }}>
                  Custom Audio / Dub • কাস্টম অডিও
                </div>
                <div
                  style={{
                    fontSize: 11,
                    color: customAudioName ? '#00E5C3' : '#9CA3B8',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                  }}
                >
                  {customAudioName ?? 'No file selected • কোনো অডিও নির্বাচন হয়নি'}
                </div>
              </div>
            </div>

            <button
              onClick={() => audioInputRef.current?.click()}
              style={{
                padding: '8px 12px',
                borderRadius: 10,
                background: 'rgba(0,229,195,0.16)',
                border: '1px solid #00E5C3',
                color: '#00E5C3',
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                fontSize: 11,
                fontWeight: 700,
                cursor: 'pointer',
                flexShrink: 0,
              }}
            >
              <Upload size={14} />
              <span>Upload • আপলোড</span>
            </button>
            <input
              ref={audioInputRef}
              type="file"
              accept="audio/*"
              style={{ display: 'none' }}
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = '';
                if (f) onUploadCustomAudio(f);
              }}
            />
          </div>

          {customAudioBlob && (
            <button
              onClick={() => onToggleDubCustomAudio(!dubCustomAudio)}
              style={{
                width: '100%',
                padding: '9px 12px',
                borderRadius: 10,
                background: dubCustomAudio ? 'rgba(0,229,195,0.18)' : 'rgba(255,255,255,0.06)',
                border: dubCustomAudio ? '1px solid #00E5C3' : '1px solid rgba(255,255,255,0.12)',
                color: '#F8FAFC',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                fontSize: 11,
                cursor: 'pointer',
              }}
            >
              <span>Replace video/mic audio with uploaded clip • আপলোড অডিও বসান</span>
              <strong style={{ color: dubCustomAudio ? '#00E5C3' : '#9CA3B8' }}>
                {dubCustomAudio ? 'ON • চালু' : 'MIX • মিক্স'}
              </strong>
            </button>
          )}
        </div>

        {/* Live Voice Preview Test */}
        <button
          onClick={handleToggleTest}
          style={{
            width: '100%',
            padding: '11px 14px',
            borderRadius: 14,
            background: isTesting ? 'rgba(255,59,92,0.2)' : 'rgba(255,255,255,0.06)',
            border: `1px solid ${isTesting ? '#FF3B5C' : 'rgba(255,255,255,0.14)'}`,
            color: isTesting ? '#FF3B5C' : '#F8FAFC',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 8,
            fontSize: 12,
            fontWeight: 700,
            cursor: 'pointer',
          }}
        >
          {isTesting ? <Square size={15} /> : selectedPreset === 'custom' ? <Play size={15} /> : <Mic size={15} />}
          <span>
            {isTesting
              ? 'Stop Preview • থামান'
              : 'Test Voice Effect (4s) • ভয়েস পরীক্ষা করুন'}
          </span>
        </button>
      </div>
    </div>
  );
};
