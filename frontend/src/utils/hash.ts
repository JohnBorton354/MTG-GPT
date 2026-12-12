/** Deterministic pseudo-random unit value from a string, for stable "simulated" placeholders. */
export function hashToUnit(input: string): number {
  let h = 0;
  for (let i = 0; i < input.length; i++) {
    h = (h * 31 + input.charCodeAt(i)) | 0;
  }
  return (Math.abs(h) % 1000) / 1000;
}
