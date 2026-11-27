export type VoicePresetId =
  | 'original'
  | 'monster'
  | 'chipmunk'
  | 'robot'
  | 'ghost'
  | 'radio'
  | 'custom';

export interface VoicePreset {
  id: VoicePresetId;
  nameEn: string;
  nameBn: string;
  emoji: string;
}

export const VOICE_PRESETS: VoicePreset[] = [
  { id: 'original', nameEn: 'Original', nameBn: 'আসল কণ্ঠ', emoji: '🎙️' },
  { id: 'monster', nameEn: 'Deep Bass', nameBn: 'গম্ভীর', emoji: '👹' },
  { id: 'chipmunk', nameEn: 'Chipmunk', nameBn: 'চিকন কণ্ঠ', emoji: '🐿️' },
  { id: 'robot', nameEn: 'Robot', nameBn: 'রোবট', emoji: '🤖' },
  { id: 'ghost', nameEn: 'Ghost Echo', nameBn: 'ভূতের ইকো', emoji: '👻' },
  { id: 'radio', nameEn: 'Studio Radio', nameBn: 'স্টুডিও', emoji: '📻' },
  { id: 'custom', nameEn: 'Custom Audio', nameBn: 'কাস্টম অডিও', emoji: '🎵' },
];

export interface VoicePipelineSession {
  audioStream: MediaStream;
  cleanup: () => void;
}

function makeDistortionCurve(amount: number): Float32Array<ArrayBuffer> {
  const samples = 1024;
  const buf = new ArrayBuffer(samples * 4);
  const curve = new Float32Array(buf);
  const deg = Math.PI / 180;
  for (let i = 0; i < samples; i++) {
    const x = (i * 2) / samples - 1;
    curve[i] = ((3 + amount) * x * 20 * deg) / (Math.PI + amount * Math.abs(x));
  }
  return curve;
}

/**
 * Dual-tap time-domain pitch shifter built from native Web Audio DelayNode + WaveShaper sawtooth LFO
 * so pitch-shifting works across Chromium, Safari, and Android WebView without AudioWorklet CORS headaches.
 */
function buildPitchShiftStage(
  ctx: AudioContext,
  input: AudioNode,
  output: AudioNode,
  pitchFactor: number,
  cleanupNodes: Array<() => void>,
) {
  const windowSec = 0.065;
  const freqHz = (1 - pitchFactor) / windowSec;

  const delayA = ctx.createDelay(0.5);
  const delayB = ctx.createDelay(0.5);
  const gainA = ctx.createGain();
  const gainB = ctx.createGain();
  gainA.gain.value = 0;
  gainB.gain.value = 0;

  // Triangle crossfade buffer (A and B 180deg out of phase)
  const bufLen = Math.max(128, Math.round(ctx.sampleRate * 0.25));
  const sawA = ctx.createBuffer(1, bufLen, ctx.sampleRate);
  const sawB = ctx.createBuffer(1, bufLen, ctx.sampleRate);
  const envA = ctx.createBuffer(1, bufLen, ctx.sampleRate);
  const envB = ctx.createBuffer(1, bufLen, ctx.sampleRate);
  const sA = sawA.getChannelData(0);
  const sB = sawB.getChannelData(0);
  const eA = envA.getChannelData(0);
  const eB = envB.getChannelData(0);

  for (let i = 0; i < bufLen; i++) {
    const pA = i / bufLen;
    const pB = (pA + 0.5) % 1;
    const rampA = freqHz >= 0 ? pA : 1 - pA;
    const rampB = freqHz >= 0 ? pB : 1 - pB;
    sA[i] = 0.004 + rampA * windowSec;
    sB[i] = 0.004 + rampB * windowSec;
    eA[i] = Math.sin(pA * Math.PI);
    eB[i] = Math.sin(pB * Math.PI);
  }

  const lfoRate = Math.max(0.25, Math.abs(freqHz));
  const loopDur = 1 / lfoRate;

  const mkLoop = (buf: AudioBuffer) => {
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    src.playbackRate.value = buf.duration / loopDur;
    src.start();
    cleanupNodes.push(() => {
      try {
        src.stop();
      } catch {
        // already stopped
      }
    });
    return src;
  };

  mkLoop(sawA).connect(delayA.delayTime);
  mkLoop(sawB).connect(delayB.delayTime);
  mkLoop(envA).connect(gainA.gain);
  mkLoop(envB).connect(gainB.gain);

  input.connect(delayA);
  input.connect(delayB);
  delayA.connect(gainA);
  delayB.connect(gainB);
  gainA.connect(output);
  gainB.connect(output);
}

/**
 * Routes an input MediaStream through Web Audio DSP matching the selected preset (plus optional custom audio dub)
 * and outputs a processed MediaStream ready for MediaRecorder.
 */
export async function createProcessedVoiceSession(
  inputStream: MediaStream | null,
  preset: VoicePresetId,
  customAudioBlob: Blob | null,
  dubCustomAudio: boolean,
  monitorToSpeakers = false,
): Promise<VoicePipelineSession> {
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  if (ctx.state === 'suspended') {
    await ctx.resume().catch(() => {});
  }
  const dest = ctx.createMediaStreamDestination();
  const stopCallbacks: Array<() => void> = [];

  const masterOut = ctx.createGain();
  masterOut.gain.value = 1.0;
  masterOut.connect(dest);
  if (monitorToSpeakers) {
    masterOut.connect(ctx.destination);
  }

  // Optional custom audio dub / mix track
  if ((preset === 'custom' || dubCustomAudio) && customAudioBlob) {
    try {
      const ab = await customAudioBlob.arrayBuffer();
      const audioBuf = await ctx.decodeAudioData(ab);
      const customSrc = ctx.createBufferSource();
      customSrc.buffer = audioBuf;
      customSrc.loop = true;
      const customGain = ctx.createGain();
      customGain.gain.value = preset === 'custom' && dubCustomAudio ? 0.92 : 0.72;
      customSrc.connect(customGain);
      customGain.connect(masterOut);
      customSrc.start();
      stopCallbacks.push(() => {
        try {
          customSrc.stop();
        } catch {
          // ignore
        }
      });
    } catch {
      // Ignore unreadable custom audio clip gracefully
    }
  }

  const hasInputAudio = (inputStream?.getAudioTracks().length ?? 0) > 0;
  if (inputStream && hasInputAudio && !(preset === 'custom' && dubCustomAudio)) {
    const src = ctx.createMediaStreamSource(inputStream);

    if (preset === 'original') {
      src.connect(masterOut);
    } else if (preset === 'monster') {
      const pitchOut = ctx.createGain();
      buildPitchShiftStage(ctx, src, pitchOut, 0.74, stopCallbacks);
      const lowShelf = ctx.createBiquadFilter();
      lowShelf.type = 'lowshelf';
      lowShelf.frequency.value = 240;
      lowShelf.gain.value = 7;
      pitchOut.connect(lowShelf);
      lowShelf.connect(masterOut);
    } else if (preset === 'chipmunk') {
      const pitchOut = ctx.createGain();
      buildPitchShiftStage(ctx, src, pitchOut, 1.42, stopCallbacks);
      const highShelf = ctx.createBiquadFilter();
      highShelf.type = 'highshelf';
      highShelf.frequency.value = 2200;
      highShelf.gain.value = 5;
      pitchOut.connect(highShelf);
      highShelf.connect(masterOut);
    } else if (preset === 'robot') {
      const band = ctx.createBiquadFilter();
      band.type = 'bandpass';
      band.frequency.value = 1150;
      band.Q.value = 1.2;

      const modGain = ctx.createGain();
      modGain.gain.value = 0.25;
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.value = 56;
      const oscDepth = ctx.createGain();
      oscDepth.gain.value = 0.75;
      osc.connect(oscDepth);
      oscDepth.connect(modGain.gain);
      osc.start();
      stopCallbacks.push(() => {
        try {
          osc.stop();
        } catch {
          // ignore
        }
      });

      src.connect(band);
      band.connect(modGain);
      modGain.connect(masterOut);
    } else if (preset === 'ghost') {
      const pitchOut = ctx.createGain();
      buildPitchShiftStage(ctx, src, pitchOut, 0.86, stopCallbacks);

      const delay = ctx.createDelay(0.6);
      delay.delayTime.value = 0.19;
      const fb = ctx.createGain();
      fb.gain.value = 0.44;
      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.value = 1800;

      pitchOut.connect(masterOut);
      pitchOut.connect(delay);
      delay.connect(lp);
      lp.connect(fb);
      fb.connect(delay);
      lp.connect(masterOut);
    } else if (preset === 'radio') {
      const hp = ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.value = 260;
      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.value = 3400;
      const shaper = ctx.createWaveShaper();
      shaper.curve = makeDistortionCurve(18);
      const comp = ctx.createDynamicsCompressor();
      comp.threshold.value = -24;
      comp.ratio.value = 8;

      src.connect(hp);
      hp.connect(lp);
      lp.connect(shaper);
      shaper.connect(comp);
      comp.connect(masterOut);
    } else {
      // 'custom' without full replacement blends slightly warmed voice alongside custom track
      const pitchOut = ctx.createGain();
      buildPitchShiftStage(ctx, src, pitchOut, 0.92, stopCallbacks);
      pitchOut.connect(masterOut);
    }
  }

  return {
    audioStream: dest.stream,
    cleanup: () => {
      stopCallbacks.forEach((fn) => fn());
      ctx.close().catch(() => {});
    },
  };
}
