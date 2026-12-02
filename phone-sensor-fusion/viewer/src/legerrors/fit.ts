// The distribution fitted to the legs' errors: a Gaussian core and Laplace outliers, both
// centred on 0,
//   p(x) = π N(x; 0, σ²) + (1 − π) Laplace(x; 0, b),
// fitted by maximum likelihood with EM. Each step, every value's chance of being from the core
// (r) given the current fit, then the closed-form refit: π the mean of r, σ² the r-weighted mean
// of x², b the (1 − r)-weighted mean of |x|. From a few starts, keeping the likeliest.

export interface CoreOutliers {
  /** share of values in the core */
  pi: number;
  /** the core's standard deviation */
  sigma: number;
  /** the outliers' Laplace scale (their mean |x|) */
  b: number;
  /** the fitted density */
  pdf: (x: number) => number;
  /** the fitted share of values at or below x */
  cdf: (x: number) => number;
}

const normal = (x: number, s: number) => Math.exp(-0.5 * (x / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
const laplace = (x: number, b: number) => Math.exp(-Math.abs(x) / b) / (2 * b);

/** erf, by Abramowitz and Stegun 7.1.26 (absolute error under 1.5e-7). */
function erf(x: number) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-x * x);
  return x < 0 ? -y : y;
}
const normalCdf = (x: number, s: number) => 0.5 * (1 + erf(x / (s * Math.SQRT2)));
const laplaceCdf = (x: number, b: number) => (x < 0 ? 0.5 * Math.exp(x / b) : 1 - 0.5 * Math.exp(-x / b));

export function fitCoreOutliers(xs: number[]): CoreOutliers | null {
  const abs = xs.map(Math.abs).sort((a, b) => a - b);
  const n = abs.length;
  const med = n ? abs[n >> 1] : 0;
  const mean = abs.reduce((a, v) => a + v, 0) / (n || 1);
  if (!(mean > 0)) return null;
  // no width collapses onto one value
  const floor = 1e-3 * (med > 0 ? med : mean);

  const run = (pi: number, sigma: number, b: number) => {
    let ll = -Infinity;
    for (let it = 0; it < 1000; it++) {
      let sr = 0, sx2 = 0, sq = 0, sqa = 0, next = 0;
      for (const x of xs) {
        const c = pi * normal(x, sigma), o = (1 - pi) * laplace(x, b);
        const t = c + o;
        next += Math.log(t);
        const r = t > 0 ? c / t : 0;
        sr += r; sx2 += r * x * x; sq += 1 - r; sqa += (1 - r) * Math.abs(x);
      }
      pi = sr / n;
      if (sr > 0) sigma = Math.max(floor, Math.sqrt(sx2 / sr));
      if (sq > 0) b = Math.max(floor, sqa / sq);
      if (Math.abs(next - ll) < 1e-10) { ll = next; break; }
      ll = next;
    }
    return {pi, sigma, b, ll};
  };

  // the core's width from the median |x| (as a Gaussian's would be); the outliers' a few sizes wider
  const s0 = Math.max(floor, 1.4826 * med);
  let best: ReturnType<typeof run> | null = null;
  for (const [pi, b] of [[0.9, Math.max(mean, 3 * s0)], [0.9, 10 * s0], [0.7, 3 * s0], [0.95, 20 * s0]]) {
    const f = run(pi, s0, b);
    if (!best || f.ll > best.ll) best = f;
  }
  const {pi, sigma, b} = best!;
  return {
    pi, sigma, b,
    pdf: (x) => pi * normal(x, sigma) + (1 - pi) * laplace(x, b),
    cdf: (x) => pi * normalCdf(x, sigma) + (1 - pi) * laplaceCdf(x, b),
  };
}
