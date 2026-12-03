/**
 * 5-stop engineering stress colormap (#1E3A8A -> #06B6D4 -> #22C55E -> #F59E0B -> #DC2626)
 * mapped across [0, maxMpa] (default 320 MPa with Yield Strength at 276 MPa).
 */

const STRESS_STOPS: Array<[number, number, number, number]> = [
  [0.0, 0x1e / 255, 0x3a / 255, 0x8a / 255],
  [0.25, 0x06 / 255, 0xb6 / 255, 0xd4 / 255],
  [0.52, 0x22 / 255, 0xc5 / 255, 0x5e / 255],
  [0.78, 0xf5 / 255, 0x9e / 255, 0x0b / 255],
  [1.0, 0xdc / 255, 0x26 / 255, 0x26 / 255],
];

const UNCERTAINTY_STOPS: Array<[number, number, number, number]> = [
  [0.0, 0x1d / 255, 0x28 / 255, 0x3a / 255],
  [0.35, 0x3b / 255, 0x82 / 255, 0xf6 / 255],
  [0.7, 0xf5 / 255, 0x9e / 255, 0x0b / 255],
  [1.0, 0xef / 255, 0x44 / 255, 0x44 / 255],
];

function sampleStops(
  t: number,
  stops: Array<[number, number, number, number]>
): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, r0, g0, b0] = stops[i];
    const [t1, r1, g1, b1] = stops[i + 1];
    if (clamped >= t0 && clamped <= t1) {
      const f = (clamped - t0) / Math.max(t1 - t0, 1e-6);
      return [r0 + (r1 - r0) * f, g0 + (g1 - g0) * f, b0 + (b1 - b0) * f];
    }
  }
  const last = stops[stops.length - 1];
  return [last[1], last[2], last[3]];
}

export function stressToRGB(mpa: number, maxMpa = 320): [number, number, number] {
  return sampleStops(mpa / maxMpa, STRESS_STOPS);
}

export function uncertaintyToRGB(mpa: number, maxMpa = 45): [number, number, number] {
  return sampleStops(mpa / maxMpa, UNCERTAINTY_STOPS);
}
