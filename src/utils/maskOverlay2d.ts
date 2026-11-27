export type MaskOverlayId =
  | 'none'
  | 'sunglasses'
  | 'crown'
  | 'visor'
  | 'cat_ears'
  | 'phantom_mask';

export interface MaskOverlayPreset {
  id: MaskOverlayId;
  nameEn: string;
  nameBn: string;
  emoji: string;
}

export const MASK_OVERLAY_PRESETS: MaskOverlayPreset[] = [
  { id: 'none', nameEn: 'No Mask', nameBn: 'মাস্ক নেই', emoji: '🚫' },
  { id: 'sunglasses', nameEn: 'Shades', nameBn: 'সানগ্লাস', emoji: '🕶️' },
  { id: 'crown', nameEn: 'Crown', nameBn: 'মুকুট', emoji: '👑' },
  { id: 'visor', nameEn: 'Visor', nameBn: 'ভাইজর', emoji: '🥽' },
  { id: 'cat_ears', nameEn: 'Cat Ears', nameBn: 'বিড়াল কান', emoji: '🐱' },
  { id: 'phantom_mask', nameEn: 'Masquerade', nameBn: 'ফ্যান্টম মাস্ক', emoji: '🎭' },
];

export interface StaticMaskTextureAsset {
  id: MaskOverlayId;
  canvas: HTMLCanvasElement;
  // Normalized anchor coordinates inside the 512x512 mask image corresponding to user's left & right eye
  anchorLeftEye: { x: number; y: number };
  anchorRightEye: { x: number; y: number };
}

const maskAssetCache = new Map<MaskOverlayId, StaticMaskTextureAsset>();

/**
 * Generates crisp static 512x512 2D mask artwork once and caches it for zero-cost GPU quad rendering.
 * Eye anchors sit consistently at (0.34, 0.56) and (0.66, 0.56) so headwear & glasses align automatically.
 */
export function getStaticMaskAsset(id: MaskOverlayId): StaticMaskTextureAsset | null {
  if (id === 'none' || typeof document === 'undefined') return null;
  const cached = maskAssetCache.get(id);
  if (cached) return cached;

  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const lx = size * 0.34;
  const rx = size * 0.66;
  const ey = size * 0.56;
  const eyeDist = rx - lx;

  ctx.clearRect(0, 0, size, size);

  if (id === 'sunglasses') {
    const lensW = eyeDist * 0.78;
    const lensH = eyeDist * 0.52;

    // Frame shadow
    ctx.shadowColor = 'rgba(0,0,0,0.45)';
    ctx.shadowBlur = 12;
    ctx.shadowOffsetY = 6;

    // Temples (arms)
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 10;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(lx - lensW * 0.62, ey - lensH * 0.15);
    ctx.lineTo(lx - lensW * 0.92, ey - lensH * 0.25);
    ctx.moveTo(rx + lensW * 0.62, ey - lensH * 0.15);
    ctx.lineTo(rx + lensW * 0.92, ey - lensH * 0.25);
    ctx.stroke();

    // Nose bridge
    ctx.beginPath();
    ctx.moveTo(lx + lensW * 0.42, ey - lensH * 0.12);
    ctx.quadraticCurveTo(size * 0.5, ey - lensH * 0.32, rx - lensW * 0.42, ey - lensH * 0.12);
    ctx.stroke();

    // Lenses
    for (const cx of [lx, rx]) {
      const grad = ctx.createLinearGradient(cx - lensW * 0.5, ey - lensH * 0.5, cx + lensW * 0.5, ey + lensH * 0.5);
      grad.addColorStop(0, '#0E172A');
      grad.addColorStop(0.55, '#072A32');
      grad.addColorStop(1, '#050A14');

      roundRect(ctx, cx - lensW * 0.52, ey - lensH * 0.44, lensW * 1.04, lensH * 0.88, 22);
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.shadowColor = 'transparent';
      ctx.lineWidth = 5;
      ctx.strokeStyle = '#00E5C3';
      ctx.stroke();

      // Glint highlight
      ctx.save();
      ctx.beginPath();
      roundRect(ctx, cx - lensW * 0.52, ey - lensH * 0.44, lensW * 1.04, lensH * 0.88, 22);
      ctx.clip();
      ctx.fillStyle = 'rgba(255,255,255,0.18)';
      ctx.beginPath();
      ctx.moveTo(cx - lensW * 0.35, ey - lensH * 0.45);
      ctx.lineTo(cx - lensW * 0.05, ey - lensH * 0.45);
      ctx.lineTo(cx - lensW * 0.30, ey + lensH * 0.48);
      ctx.lineTo(cx - lensW * 0.55, ey + lensH * 0.48);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
  } else if (id === 'crown') {
    const baseY = ey - eyeDist * 0.85;
    const cw = eyeDist * 1.65;
    const ch = eyeDist * 0.92;
    const cx = size * 0.5;

    const grad = ctx.createLinearGradient(cx, baseY - ch, cx, baseY);
    grad.addColorStop(0, '#FFF3A1');
    grad.addColorStop(0.45, '#F5B700');
    grad.addColorStop(1, '#B46900');

    ctx.shadowColor = 'rgba(0,0,0,0.45)';
    ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.moveTo(cx - cw * 0.48, baseY);
    ctx.lineTo(cx - cw * 0.56, baseY - ch * 0.72);
    ctx.lineTo(cx - cw * 0.28, baseY - ch * 0.36);
    ctx.lineTo(cx, baseY - ch);
    ctx.lineTo(cx + cw * 0.28, baseY - ch * 0.36);
    ctx.lineTo(cx + cw * 0.56, baseY - ch * 0.72);
    ctx.lineTo(cx + cw * 0.48, baseY);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.shadowColor = 'transparent';
    ctx.lineWidth = 5;
    ctx.strokeStyle = '#FFF7CC';
    ctx.stroke();

    // Base band
    roundRect(ctx, cx - cw * 0.5, baseY - 14, cw, 24, 10);
    ctx.fillStyle = '#D97706';
    ctx.fill();
    ctx.strokeStyle = '#FDE68A';
    ctx.lineWidth = 3;
    ctx.stroke();

    // Jewels
    const gems = [
      { x: cx, y: baseY - ch * 0.45, color: '#00E5C3', r: 12 },
      { x: cx - cw * 0.28, y: baseY - 2, color: '#FF3B5C', r: 9 },
      { x: cx + cw * 0.28, y: baseY - 2, color: '#FF3B5C', r: 9 },
      { x: cx, y: baseY - 2, color: '#38BDF8', r: 10 },
    ];
    for (const g of gems) {
      ctx.beginPath();
      ctx.arc(g.x, g.y, g.r, 0, Math.PI * 2);
      ctx.fillStyle = g.color;
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = '#FFFFFF';
      ctx.stroke();
    }
  } else if (id === 'visor') {
    const cx = size * 0.5;
    const vw = eyeDist * 2.02;
    const vh = eyeDist * 0.62;

    const grad = ctx.createLinearGradient(cx - vw * 0.5, ey, cx + vw * 0.5, ey);
    grad.addColorStop(0, 'rgba(0, 229, 195, 0.88)');
    grad.addColorStop(0.5, 'rgba(56, 189, 248, 0.72)');
    grad.addColorStop(1, 'rgba(255, 59, 92, 0.86)');

    ctx.shadowColor = '#00E5C3';
    ctx.shadowBlur = 18;
    ctx.beginPath();
    ctx.moveTo(cx - vw * 0.5, ey - vh * 0.35);
    ctx.quadraticCurveTo(cx, ey - vh * 0.55, cx + vw * 0.5, ey - vh * 0.35);
    ctx.lineTo(cx + vw * 0.46, ey + vh * 0.32);
    ctx.lineTo(cx + vw * 0.14, ey + vh * 0.44);
    ctx.lineTo(cx, ey + vh * 0.22);
    ctx.lineTo(cx - vw * 0.14, ey + vh * 0.44);
    ctx.lineTo(cx - vw * 0.46, ey + vh * 0.32);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.shadowColor = 'transparent';
    ctx.lineWidth = 5;
    ctx.strokeStyle = '#E0F2FE';
    ctx.stroke();

    // HUD scanlines
    ctx.strokeStyle = 'rgba(255,255,255,0.28)';
    ctx.lineWidth = 2;
    for (let y = ey - vh * 0.22; y <= ey + vh * 0.22; y += 10) {
      ctx.beginPath();
      ctx.moveTo(cx - vw * 0.38, y);
      ctx.lineTo(cx + vw * 0.38, y);
      ctx.stroke();
    }
  } else if (id === 'cat_ears') {
    const earBaseY = ey - eyeDist * 0.85;
    const earH = eyeDist * 0.78;
    const earW = eyeDist * 0.58;

    for (const side of [-1, 1]) {
      const ex = size * 0.5 + side * eyeDist * 0.62;
      ctx.beginPath();
      ctx.moveTo(ex - side * earW * 0.46, earBaseY + 18);
      ctx.lineTo(ex + side * earW * 0.18, earBaseY - earH);
      ctx.lineTo(ex + side * earW * 0.56, earBaseY + 6);
      ctx.closePath();
      ctx.fillStyle = '#141824';
      ctx.fill();
      ctx.lineWidth = 5;
      ctx.strokeStyle = '#FF5C8A';
      ctx.stroke();

      // Inner pink ear
      ctx.beginPath();
      ctx.moveTo(ex - side * earW * 0.24, earBaseY + 6);
      ctx.lineTo(ex + side * earW * 0.15, earBaseY - earH * 0.62);
      ctx.lineTo(ex + side * earW * 0.36, earBaseY);
      ctx.closePath();
      ctx.fillStyle = '#FF709D';
      ctx.fill();
    }

    // Cute nose & whiskers
    const noseY = ey + eyeDist * 0.42;
    ctx.beginPath();
    ctx.moveTo(size * 0.5 - 14, noseY - 6);
    ctx.lineTo(size * 0.5 + 14, noseY - 6);
    ctx.lineTo(size * 0.5, noseY + 12);
    ctx.closePath();
    ctx.fillStyle = '#FF5C8A';
    ctx.fill();

    ctx.strokeStyle = 'rgba(255,255,255,0.85)';
    ctx.lineWidth = 4;
    ctx.lineCap = 'round';
    for (const side of [-1, 1]) {
      for (const dy of [-10, 4, 18]) {
        ctx.beginPath();
        ctx.moveTo(size * 0.5 + side * 44, noseY + dy * 0.4);
        ctx.lineTo(size * 0.5 + side * 124, noseY + dy);
        ctx.stroke();
      }
    }
  } else if (id === 'phantom_mask') {
    const cx = size * 0.5;
    const mw = eyeDist * 2.15;
    const mh = eyeDist * 1.15;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(cx - mw * 0.48, ey - mh * 0.12);
    ctx.bezierCurveTo(cx - mw * 0.45, ey - mh * 0.62, cx - mw * 0.12, ey - mh * 0.52, cx, ey - mh * 0.34);
    ctx.bezierCurveTo(cx + mw * 0.12, ey - mh * 0.52, cx + mw * 0.45, ey - mh * 0.62, cx + mw * 0.48, ey - mh * 0.12);
    ctx.bezierCurveTo(cx + mw * 0.46, ey + mh * 0.34, cx + mw * 0.18, ey + mh * 0.36, cx, ey + mh * 0.24);
    ctx.bezierCurveTo(cx - mw * 0.18, ey + mh * 0.36, cx - mw * 0.46, ey + mh * 0.34, cx - mw * 0.48, ey - mh * 0.12);
    ctx.closePath();

    // Eye cutouts using evenodd fill rule
    for (const ex of [lx, rx]) {
      ctx.moveTo(ex + 38, ey);
      ctx.ellipse(ex, ey, 38, 22, 0, 0, Math.PI * 2);
    }

    const grad = ctx.createLinearGradient(cx - mw * 0.5, ey - mh * 0.4, cx + mw * 0.5, ey + mh * 0.3);
    grad.addColorStop(0, '#E2E8F0');
    grad.addColorStop(0.5, '#F8FAFC');
    grad.addColorStop(1, '#94A3B8');
    ctx.fillStyle = grad;
    ctx.fill('evenodd');

    ctx.lineWidth = 4;
    ctx.strokeStyle = '#00E5C3';
    ctx.stroke();
    ctx.restore();
  }

  const asset: StaticMaskTextureAsset = {
    id,
    canvas,
    anchorLeftEye: { x: 0.34, y: 0.56 },
    anchorRightEye: { x: 0.66, y: 0.56 },
  };
  maskAssetCache.set(id, asset);
  return asset;
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}
