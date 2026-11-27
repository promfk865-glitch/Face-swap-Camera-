class LowPassFilter {
  private y = 0;
  private s = 0;
  private initialized = false;
  private alpha: number;

  constructor(alpha: number) {
    this.alpha = alpha;
  }

  filter(value: number, alpha: number): number {
    this.alpha = alpha;
    if (!this.initialized) {
      this.s = value;
      this.initialized = true;
    } else {
      this.s = this.alpha * value + (1 - this.alpha) * this.s;
    }
    this.y = value;
    return this.s;
  }

  lastRaw(): number {
    return this.y;
  }

  reset() {
    this.initialized = false;
  }
}

export class OneEuroFilter {
  private freq: number;
  private minCutoff: number;
  private beta: number;
  private dCutoff: number;
  private xFilter: LowPassFilter;
  private dxFilter: LowPassFilter;
  private lastTime: number | null = null;

  constructor(freq = 30, minCutoff = 1.0, beta = 0.05, dCutoff = 1.0) {
    this.freq = freq;
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xFilter = new LowPassFilter(this.alpha(minCutoff));
    this.dxFilter = new LowPassFilter(this.alpha(dCutoff));
  }

  setParams(minCutoff: number, beta: number) {
    this.minCutoff = minCutoff;
    this.beta = beta;
  }

  private alpha(cutoff: number): number {
    const te = 1.0 / this.freq;
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / te);
  }

  filter(value: number, timestampSec: number): number {
    const hasPrev = this.lastTime !== null;
    if (this.lastTime !== null && timestampSec > this.lastTime) {
      this.freq = Math.min(120, Math.max(1, 1.0 / (timestampSec - this.lastTime)));
    }
    this.lastTime = timestampSec;

    const prev = this.xFilter.lastRaw();
    const dx = hasPrev ? (value - prev) * this.freq : 0;
    const edx = this.dxFilter.filter(dx, this.alpha(this.dCutoff));
    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    return this.xFilter.filter(value, this.alpha(cutoff));
  }

  reset() {
    this.lastTime = null;
    this.xFilter.reset();
    this.dxFilter.reset();
  }
}

export class LandmarkOneEuroSmoother {
  private filters: Array<[OneEuroFilter, OneEuroFilter, OneEuroFilter]> = [];
  private reusableOut: Array<{ x: number; y: number; z: number }> = [];

  smooth(
    landmarks: Array<{ x: number; y: number; z: number }>,
    timestampMs: number,
    smoothingStrength: number,
  ): Array<{ x: number; y: number; z: number }> {
    const t = timestampMs / 1000.0;
    // High-velocity beta keeps face locked tight during running / fast head turns while jitter-free at rest
    const minCutoff = 3.8 - smoothingStrength * 2.4; // 3.8 down to 1.4 Hz
    const beta = 1.65 - smoothingStrength * 0.85;    // 1.65 down to 0.80

    if (this.filters.length !== landmarks.length) {
      this.filters = landmarks.map(() => [
        new OneEuroFilter(30, minCutoff, beta, 1.0),
        new OneEuroFilter(30, minCutoff, beta, 1.0),
        new OneEuroFilter(30, minCutoff, beta, 1.0),
      ]);
      this.reusableOut = landmarks.map(() => ({ x: 0, y: 0, z: 0 }));
    }

    for (let idx = 0; idx < landmarks.length; idx++) {
      const lm = landmarks[idx];
      const [fx, fy, fz] = this.filters[idx];
      fx.setParams(minCutoff, beta);
      fy.setParams(minCutoff, beta);
      fz.setParams(minCutoff, beta);
      const out = this.reusableOut[idx];
      out.x = fx.filter(lm.x, t);
      out.y = fy.filter(lm.y, t);
      out.z = fz.filter(lm.z, t);
    }
    return this.reusableOut;
  }

  reset() {
    this.filters.forEach(([fx, fy, fz]) => {
      fx.reset();
      fy.reset();
      fz.reset();
    });
  }
}
