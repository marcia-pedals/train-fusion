import {describe, expect, it} from "vitest";
import {
  buildStopMarkers,
  convertSpeed,
  firstDoorChimeUnixS,
  layoutStopLabels,
  niceSpeedAxis,
  niceTimeTicks,
  sliceTrajectoryFrom,
  speedUnitLabel,
} from "./SpeedPlot";

describe("SpeedPlot helpers", () => {
  it("converts speed to mph and km/h", () => {
    expect(convertSpeed(10, "kmh")).toBeCloseTo(36, 5);
    expect(convertSpeed(10, "mph")).toBeCloseTo(22.3694, 3);
    expect(speedUnitLabel("mph")).toBe("mph");
    expect(speedUnitLabel("kmh")).toBe("km/h");
  });

  it("finds the earliest detected door chime across stops", () => {
    expect(
      firstDoorChimeUnixS([
        {station: null, first_stationary_unix_s: 900, last_stationary_unix_s: 920},
        {station: "San Francisco 4th & King Street", doors_closed_unix_s: 1055},
        {station: "Palo Alto", doors_opened_unix_s: 2005, doors_closed_unix_s: 2045},
      ]),
    ).toBe(1055);

    expect(
      firstDoorChimeUnixS([
        {station: "San Francisco 4th & King Street", doors_opened_unix_s: 1005, doors_closed_unix_s: 1055},
      ]),
    ).toBe(1005);

    expect(
      firstDoorChimeUnixS([{station: null, first_stationary_unix_s: 900}]),
    ).toBeNull();
  });

  it("slices trajectory from tMin and interpolates the starting sample", () => {
    const trajectory = {
      started_unix_s: 1000,
      step_s: 10,
      speed_mps: [0, 10, 20, 10, 0],
      position_m: null,
    };

    // tMin between sample 1 (t=1010, v=10 m/s) and sample 2 (t=1020, v=20 m/s) -> 15 m/s = 54 km/h
    const sliced = sliceTrajectoryFrom(trajectory, "kmh", 1015);
    expect(sliced.map((p) => p.t)).toEqual([1015, 1020, 1030, 1040]);
    expect(sliced[0].speed).toBeCloseTo(54, 5);
    expect(sliced[1].speed).toBeCloseTo(72, 5);
    expect(sliced[3].speed).toBeCloseTo(0, 5);

    // tMin before trajectory start keeps all samples
    const all = sliceTrajectoryFrom(trajectory, "kmh", 950);
    expect(all).toHaveLength(5);
    expect(all[0].t).toBe(1000);
  });

  it("builds door-opening and door-closing lines per stop, with stationary fallback", () => {
    const markers = buildStopMarkers(
      [
        {
          station: "San Francisco 4th & King Street",
          first_stationary_unix_s: 1000,
          last_stationary_unix_s: 1060,
          doors_opened_unix_s: 1005,
          doors_closed_unix_s: 1055,
        },
        {
          station: null,
          first_stationary_unix_s: 1400,
          last_stationary_unix_s: 1420,
        },
        {
          station: "Palo Alto",
          first_stationary_unix_s: 2000,
          doors_opened_unix_s: 2005,
        },
      ],
      0.95,
      2040,
    );

    expect(markers).toHaveLength(3);
    expect(markers[0]).toMatchObject({
      label: "San Francisco",
      notAStation: false,
      doorsOpenedUnixS: 1005,
      doorsClosedUnixS: 1055,
      fallbackUnixS: null,
      labelAnchorUnixS: 1030,
      bandStartUnixS: 1005,
      bandEndUnixS: 1055,
    });
    expect(markers[1]).toMatchObject({
      label: "Not a station",
      notAStation: true,
      doorsOpenedUnixS: null,
      doorsClosedUnixS: null,
      fallbackUnixS: 1410,
      labelAnchorUnixS: 1410,
    });
    expect(markers[2]).toMatchObject({
      label: "Palo Alto",
      doorsOpenedUnixS: 2005,
      doorsClosedUnixS: null,
      fallbackUnixS: null,
      labelAnchorUnixS: 2005,
    });
  });

  it("picks nice y-axis speed ticks", () => {
    const caltrain = niceSpeedAxis(79, "mph");
    expect(caltrain.ticks[0]).toBe(0);
    expect(caltrain.yMax).toBeGreaterThanOrEqual(80);
    expect(caltrain.ticks.length).toBeLessThanOrEqual(7);

    const slow = niceSpeedAxis(5, "mph");
    expect(slow.yMax).toBeGreaterThanOrEqual(20);

    // extreme or non-finite values stay bounded instead of hanging
    const huge = niceSpeedAxis(1e9, "mph");
    expect(huge.ticks.length).toBeGreaterThanOrEqual(2);
    expect(huge.ticks.length).toBeLessThanOrEqual(16);
    expect(huge.yMax).toBeGreaterThanOrEqual(1e9);

    const bad = niceSpeedAxis(Number.POSITIVE_INFINITY, "mph");
    expect(bad.ticks).toEqual([0, 5, 10, 15, 20]);
  });

  it("picks wall-clock aligned x-axis time ticks", () => {
    const {ticks, showSeconds} = niceTimeTicks(1000000, 1001800, 6);
    expect(showSeconds).toBe(false);
    expect(ticks.length).toBeGreaterThanOrEqual(2);
    expect(ticks.length).toBeLessThanOrEqual(8);
    for (const t of ticks) {
      expect(t).toBeGreaterThanOrEqual(1000000);
      expect(t).toBeLessThanOrEqual(1001800);
    }

    const short = niceTimeTicks(1000000, 1000090, 6);
    expect(short.showSeconds).toBe(true);

    // extreme time spans stay bounded instead of hanging
    const hugeSpan = niceTimeTicks(0, 1e11, 6);
    expect(hugeSpan.ticks.length).toBeGreaterThanOrEqual(2);
    expect(hugeSpan.ticks.length).toBeLessThanOrEqual(10);
    expect(hugeSpan.showSeconds).toBe(false);

    const invalid = niceTimeTicks(Number.NaN, 1000, 6);
    expect(invalid.ticks).toEqual([]);
  });

  it("separates colliding stop labels within [minX, maxX]", () => {
    const xs = [100, 104, 108, 300];
    const laid = layoutStopLabels(xs, 50, 400, 16);
    expect(laid).toHaveLength(4);
    for (let i = 1; i < laid.length; i++) {
      expect(laid[i] - laid[i - 1]).toBeGreaterThanOrEqual(15.99);
    }
    expect(laid[0]).toBeGreaterThanOrEqual(50);
    expect(laid[laid.length - 1]).toBeLessThanOrEqual(400);

    // crowded near right edge gets pushed left cleanly
    const rightCrowded = layoutStopLabels([390, 395, 400], 50, 400, 16);
    expect(rightCrowded[2]).toBeLessThanOrEqual(400);
    expect(rightCrowded[2] - rightCrowded[1]).toBeGreaterThanOrEqual(15.99);
    expect(rightCrowded[1] - rightCrowded[0]).toBeGreaterThanOrEqual(15.99);
  });
});
