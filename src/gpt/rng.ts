/**
 * Deterministic PRNG (Mulberry32) + Box-Muller Gaussian sampler.
 * Used for reproducible weight initialization, mini-batch sampling, and decoding.
 */
export class SeededRNG {
  private state: number;
  private spare: number | null = null;

  constructor(seed = 1337) {
    this.state = seed >>> 0;
  }

  /** Uniform float in [0, 1) */
  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(this.state ^ (this.state >>> 15), 1 | this.state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Uniform integer in [0, maxExclusive) */
  nextInt(maxExclusive: number): number {
    return Math.floor(this.next() * maxExclusive);
  }

  /** Standard normal N(0, 1) using Box-Muller transform */
  nextGaussian(): number {
    if (this.spare !== null) {
      const value = this.spare;
      this.spare = null;
      return value;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = this.next();
    while (v === 0) v = this.next();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    this.spare = mag * Math.sin(2.0 * Math.PI * v);
    return mag * Math.cos(2.0 * Math.PI * v);
  }
}

export function formatTokenDisplay(token: string): string {
  if (token === "\n") return "↵";
  if (token === "\t") return "⇥";
  if (token === "\r") return "␍";
  if (token === " ") return "·";
  return token.replaceAll("\n", "↵").replaceAll("\t", "⇥").replaceAll(" ", "·");
}
