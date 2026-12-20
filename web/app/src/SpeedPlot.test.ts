import {describe, expect, it} from "vitest";
import {
  buildStopMarkers,
  convertSpeed,
  layoutStopLabels,
  niceSpeedAxis,
  niceTimeTicks,
} from "./SpeedPlot";

describe("SpeedPlot helpers", () => {
  it("converts speed to mph and km/h", () => {
    expect(convertSpeed(10, "km/h")).toBeCloseTo(36, 5);
    expect(convertSpeed(10, "mph")).toBeCloseTo(22.3694, 3);
  });

  it("builds stop markers centered on each stop span with iOS labels", () => {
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
      atUnixS: 1030,
      bandStartUnixS: 1000,
      bandEndUnixS: 1060,
    });
    expect(markers[1]).toMatchObject({
      label: "Not a station",
      notAStation: true,
      atUnixS: 1410,
    });
    expect(markers[2]).toMatchObject({
      label: "Palo Alto",
      atUnixS: 2020,
      bandStartUnixS: 2000,
      bandEndUnixS: 2040,
    });
  });

  it("picks nice y-axis speed ticks", () => {
    const caltrain = niceSpeedAxis(79, "mph");
    expect(caltrain.ticks[0]).toBe(0);
    expect(caltrain.yMax).toBeGreaterThanOrEqual(80);
    expect(caltrain.ticks.length).toBeLessThanOrEqual(7);

    const slow = niceSpeedAxis(5, "mph");
    expect(slow.yMax).toBeGreaterThanOrEqual(20);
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
