// Number formats shared by tables and (later) plots.

export const isNum = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);

/** Signed relative error: "+4.2 %", "−0.8 %". */
export const pctSigned = (x: number) => `${x >= 0 ? "+" : "−"}${Math.abs(100 * x).toFixed(1)} %`;

export const pct = (x: number) => `${(100 * x).toFixed(1)} %`;

/** Seconds: "48 s", "6.1 min". */
export const duration = (s: number) => (Math.abs(s) >= 120 ? `${(s / 60).toFixed(1)} min` : `${s.toFixed(0)} s`);
export const sec = (s: number) => (Number.isInteger(s) ? `${s} s` : `${s.toFixed(1)} s`);

export const secSigned = (s: number) => `${s >= 0 ? "+" : "−"}${Math.abs(s).toFixed(1)} s`;
export const km = (m: number) => `${(m / 1000).toFixed(2)} km`;

export const count = (x: number) => (Number.isInteger(x) ? String(x) : x.toFixed(2));

export function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
