import {describe, expect, it} from "vitest";
import type {
  AdminMeasurementRecord,
  AdminUploadRecord,
  MeasurementRecord,
  UploadRecord,
} from "./api";
import {
  buildRideDetail,
  buildTripRows,
  computeRoute,
  formatDate,
  formatDirection,
  formatDuration,
  formatDwell,
  formatOwner,
  formatTime,
  formatTrain,
  mergeAdminRides,
  mergeRides,
  parseRecordingIdUnixS,
  parseRoute,
  rideDetailTitle,
  rideHref,
  rideTitle,
  stationShortName,
} from "./rides";

function makeMeasurement(overrides: Partial<MeasurementRecord> = {}): MeasurementRecord {
  const id = overrides.id ?? "20000102T150000Z";
  return {
    id,
    ride_id: overrides.ride_id ?? `${id}-0123456789abcdef`,
    started_unix_s: 946825200,
    ended_unix_s: 946827005,
    app_version: "0.2 (1)",
    train: {trip_number: 101, car_number: 300, car_position: "upper"},
    direction: "southbound",
    station_confidence: 0.98,
    route: "San Francisco → San Jose",
    linked: true,
    shared_at_unix_s: 946827100,
    deletion_requested: false,
    ...overrides,
  };
}

function makeUpload(overrides: Partial<UploadRecord> = {}): UploadRecord {
  const recording_id = overrides.recording_id ?? "20000102T150000Z";
  return {
    upload_id: "20000102T150000Z-deadbeef",
    recording_id,
    ride_id: overrides.ride_id ?? `${recording_id}-0123456789abcdef`,
    status: "complete",
    linked: true,
    created_unix_s: 946827120,
    deletion_requested: false,
    ...overrides,
  };
}

describe("mergeRides", () => {
  it("merges measurements and uploads by ride id, newest first", () => {
    const rides = mergeRides(
      [
        makeMeasurement({id: "20000101T100000Z", started_unix_s: 946720800}),
        makeMeasurement({id: "20000102T150000Z", started_unix_s: 946825200}),
      ],
      [
        makeUpload({recording_id: "20000102T150000Z", status: "complete"}),
        makeUpload({upload_id: "20000103T080000Z-11111111", recording_id: "20000103T080000Z", status: "complete"}),
      ],
    );

    expect(rides.map((r) => r.id)).toEqual([
      "20000103T080000Z",
      "20000102T150000Z",
      "20000101T100000Z",
    ]);
    expect(rides[0].hasMeasurements).toBe(false);
    expect(rides[0].recordingStatus).toBe("complete");
    expect(rides[1].hasMeasurements).toBe(true);
    expect(rides[1].recordingStatus).toBe("complete");
    expect(rides[2].hasMeasurements).toBe(true);
    expect(rides[2].recordingStatus).toBeNull();
  });

  it("drops items marked for deletion", () => {
    const rides = mergeRides(
      [makeMeasurement({id: "20000101T100000Z", deletion_requested: true})],
      [
        makeUpload({recording_id: "20000101T100000Z", deletion_requested: true}),
        makeUpload({upload_id: "20000102T150000Z-aaaaaaaa", recording_id: "20000102T150000Z", status: "pending"}),
      ],
    );

    expect(rides.map((r) => r.id)).toEqual(["20000102T150000Z"]);
    expect(rides[0].recordingStatus).toBe("pending");
  });

  it("handles summary measurements with route and without stops or app_version", () => {
    const summary: MeasurementRecord = {
      id: "20000102T150000Z",
      ride_id: "opaque-ride-1",
      started_unix_s: 946825200,
      ended_unix_s: 946827005,
      train: {trip_number: 101, car_number: 300, car_position: "upper"},
      direction: "southbound",
      station_confidence: 0.98,
      route: "San Francisco → San Jose",
      linked: true,
      shared_at_unix_s: 946827100,
      deletion_requested: false,
    };
    const [ride] = mergeRides([summary], []);
    expect(ride.rideId).toBe("opaque-ride-1");
    expect(rideTitle(ride)).toBe("San Francisco → San Jose");
    expect(ride.route).toBe("San Francisco → San Jose");
  });

  it("prefers complete upload over an earlier pending attempt", () => {
    const rides = mergeRides([], [
      makeUpload({upload_id: "20000102T150000Z-11111111", status: "pending"}),
      makeUpload({upload_id: "20000102T150000Z-22222222", status: "complete"}),
    ]);
    expect(rides).toHaveLength(1);
    expect(rides[0].recordingStatus).toBe("complete");
  });
});

describe("mergeAdminRides", () => {
  it("keeps simultaneous rides from different devices separate by opaque ride_id and preserves owner ids", () => {
    const m1: AdminMeasurementRecord = {
      ...makeMeasurement({id: "20000102T150000Z", ride_id: "20000102T150000Z-aaaaaaaaaaaaaaaa"}),
      uid: "u1",
      email: "u1@example.com",
      device_id: "aaaaaaaaaaaaaaaa",
    };
    const m2: AdminMeasurementRecord = {
      ...makeMeasurement({id: "20000102T150000Z", ride_id: "20000102T150000Z-bbbbbbbbbbbbbbbb"}),
      uid: null,
      email: null,
      device_id: "bbbbbbbbbbbbbbbb",
    };
    const u1: AdminUploadRecord = {
      ...makeUpload({recording_id: "20000102T150000Z", ride_id: "20000102T150000Z-aaaaaaaaaaaaaaaa"}),
      uid: "u1",
      email: "u1@example.com",
      device_id: "aaaaaaaaaaaaaaaa",
    };

    const rides = mergeAdminRides([m1, m2], [u1]);
    expect(rides).toHaveLength(2);
    const byDevice = new Map(rides.map((r) => [r.deviceId, r]));
    expect(byDevice.get("aaaaaaaaaaaaaaaa")?.recordingStatus).toBe("complete");
    expect(formatOwner(byDevice.get("aaaaaaaaaaaaaaaa")!)).toEqual({
      id: "u1",
      detail: "u1@example.com",
    });
    expect(formatOwner(byDevice.get("bbbbbbbbbbbbbbbb")!)).toEqual({
      id: "device:bbbbbbbbbbbb",
      detail: null,
    });
  });
});

describe("formatting", () => {
  it("formats route titles, low-confidence labels, and fallbacks", () => {
    const [confident] = mergeRides([makeMeasurement()], []);
    expect(rideTitle(confident)).toBe("San Francisco → San Jose");

    const [unsure] = mergeRides([makeMeasurement({station_confidence: 0.7})], []);
    expect(rideTitle(unsure)).toBe("San Francisco → San Jose (unsure)");

    const [dirOnly] = mergeRides([makeMeasurement({route: null, direction: "northbound"})], []);
    expect(rideTitle(dirOnly)).toBe("Northbound ride");

    const [unknown] = mergeRides([makeMeasurement({route: null, direction: null})], []);
    expect(rideTitle(unknown)).toBe("Unknown ride");

    const [uploadOnly] = mergeRides([], [makeUpload()]);
    expect(rideTitle(uploadOnly)).toBe("Uploaded recording");

    expect(rideDetailTitle(confident)).toBe(
      `${formatDate(confident.startedUnixS, confident.id)} · ${formatTime(confident.startedUnixS)} · San Francisco → San Jose`,
    );
  });

  it("formats durations, train info, direction, and recording ids", () => {
    expect(formatDuration(1000, 1000 + 1805)).toBe("30:05");
    expect(formatDuration(1000, 1000 + 3665)).toBe("1:01:05");
    expect(formatDuration(1000, null)).toBeNull();

    expect(formatTrain({trip_number: 123, car_number: 312, car_position: "upper"})).toBe("Trip 123 · Car 312 · upper");
    expect(formatTrain({trip_number: 123, car_number: null, car_position: "unspecified"})).toBe("Trip 123");
    expect(formatTrain({trip_number: null, car_number: null, car_position: "unspecified"})).toBeNull();

    expect(formatDirection("southbound")).toBe("SB");
    expect(formatDirection("northbound")).toBe("NB");
    expect(formatDirection(null)).toBe("—");

    expect(parseRecordingIdUnixS("20000102T150000Z")).toBe(946825200);
    expect(parseRecordingIdUnixS("not-an-id")).toBeNull();

    expect(formatTrain({trip_number: 123, car_number: 312, car_position: "upper", car_end: "north"})).toBe(
      "Trip 123 · Car 312 · upper · northern side",
    );
    expect(formatDwell(42)).toBe("0:42");
    expect(formatDwell(125)).toBe("2:05");
    expect(stationShortName("San Francisco 4th & King Street")).toBe("San Francisco");
    expect(stationShortName("Palo Alto")).toBe("Palo Alto");
    expect(
      computeRoute([
        {station: "San Francisco 4th & King Street"},
        {station: "Palo Alto"},
        {station: "San Jose Diridon"},
      ]),
    ).toBe("San Francisco → San Jose");
  });
});

describe("routing", () => {
  it("parses rides, admin, settings, and opaque ride detail routes", () => {
    expect(parseRoute("/")).toEqual({kind: "rides"});
    expect(parseRoute("/admin")).toEqual({kind: "admin"});
    expect(parseRoute("/admin/")).toEqual({kind: "admin"});
    expect(parseRoute("/settings")).toEqual({kind: "settings"});
    expect(parseRoute("/settings/")).toEqual({kind: "settings"});
    expect(parseRoute("/rides/opaque-ride-id")).toEqual({
      kind: "ride",
      rideId: "opaque-ride-id",
    });
  });

  it("builds hrefs from opaque ride ids", () => {
    expect(rideHref("opaque-ride-id")).toBe("/rides/opaque-ride-id");
  });
});

describe("buildRideDetail", () => {
  it("assembles full measurement with stops, trajectory, computed route, and owner info", () => {
    const m: AdminMeasurementRecord = {
      ...makeMeasurement({
        ride_id: "opaque-ride-1",
        route: undefined,
        stops: [
          {
            station: "San Francisco 4th & King Street",
            first_stationary_unix_s: 946825210,
            doors_opened_unix_s: 946825215,
            doors_closed_unix_s: 946825260,
            last_stationary_unix_s: 946825265,
          },
          {
            station: "Palo Alto",
            first_stationary_unix_s: 946826950,
            doors_opened_unix_s: 946826955,
            doors_closed_unix_s: null,
            last_stationary_unix_s: null,
          },
        ],
        trajectory: {
          started_unix_s: 946825200,
          step_s: 10,
          speed_mps: [0, 12, 25, 0],
          position_m: null,
        },
      }),
      uid: "u1",
      email: "u1@example.com",
      device_id: "0123456789abcdef",
    };

    const detail = buildRideDetail("opaque-ride-1", [m], []);
    expect(detail).not.toBeNull();
    expect(detail!.rideId).toBe("opaque-ride-1");
    expect(detail!.route).toBe("San Francisco → Palo Alto");
    expect(detail!.stops).toHaveLength(2);
    expect(detail!.trajectory?.speed_mps).toEqual([0, 12, 25, 0]);
    expect(detail!.hasOwnerInfo).toBe(true);
    expect(detail!.email).toBe("u1@example.com");
    expect(detail!.deviceId).toBe("0123456789abcdef");
  });

  it("sets hasOwnerInfo false for non-admin responses and handles upload-only rides", () => {
    const u = makeUpload({recording_id: "20000102T150000Z", ride_id: "opaque-ride-2", status: "complete"});
    const detail = buildRideDetail("opaque-ride-2", [], [u]);
    expect(detail).not.toBeNull();
    expect(detail!.rideId).toBe("opaque-ride-2");
    expect(detail!.hasMeasurements).toBe(false);
    expect(detail!.hasOwnerInfo).toBe(false);
    expect(detail!.recordingStatus).toBe("complete");

    const deleted = buildRideDetail(
      "opaque-ride-3",
      [makeMeasurement({ride_id: "opaque-ride-3", deletion_requested: true})],
      [makeUpload({ride_id: "opaque-ride-3", deletion_requested: true})],
    );
    expect(deleted).toBeNull();
  });
});

describe("buildTripRows", () => {
  it("computes departure, dwell, guess flags, and labels matching iOS StopsCard", () => {
    const rows = buildTripRows(
      [
        {
          station: "San Francisco 4th & King Street",
          first_stationary_unix_s: 1000,
          doors_opened_unix_s: 1005,
          doors_closed_unix_s: 1045,
          last_stationary_unix_s: 1050,
        },
        {
          // doors not heard closing: departure & dwell are guessed from last_stationary
          station: "South San Francisco",
          first_stationary_unix_s: 1500,
          doors_opened_unix_s: 1505,
          doors_closed_unix_s: null,
          last_stationary_unix_s: 1550,
        },
        {
          // not a station, no doors heard
          station: null,
          first_stationary_unix_s: 1800,
          doors_opened_unix_s: null,
          doors_closed_unix_s: null,
          last_stationary_unix_s: 1825,
        },
        {
          // final stop still standing when ride ended
          station: "Palo Alto",
          first_stationary_unix_s: 2100,
          doors_opened_unix_s: 2104,
          doors_closed_unix_s: null,
          last_stationary_unix_s: null,
        },
      ],
      0.97,
      2134,
    );

    expect(rows).toEqual([
      {
        index: 1,
        label: "San Francisco",
        muted: false,
        notAStation: false,
        departureUnixS: 1045,
        departureGuess: false,
        dwellS: 40,
        dwellGuess: false,
      },
      {
        index: 2,
        label: "South SF",
        muted: false,
        notAStation: false,
        departureUnixS: 1550,
        departureGuess: true,
        dwellS: 45,
        dwellGuess: true,
      },
      {
        index: 3,
        label: "Not a station",
        muted: true,
        notAStation: true,
        departureUnixS: 1825,
        departureGuess: true,
        dwellS: 25,
        dwellGuess: true,
      },
      {
        index: 4,
        label: "Palo Alto",
        muted: false,
        notAStation: false,
        departureUnixS: 2134,
        departureGuess: false,
        dwellS: 30,
        dwellGuess: false,
      },
    ]);
  });

  it("applies confidence thresholds for station names and question marks", () => {
    const stop = {
      station: "California Avenue",
      first_stationary_unix_s: 1000,
      doors_opened_unix_s: null,
      doors_closed_unix_s: 1040,
      last_stationary_unix_s: 1045,
    };

    // <= 0.6: counted stops
    expect(buildTripRows([stop], 0.5, 1100)[0]).toMatchObject({
      label: "Stop 1",
      muted: false,
      dwellS: 40,
      dwellGuess: true,
    });

    // 0.6 < conf <= 0.9: station name with "?"
    expect(buildTripRows([stop], 0.8, 1100)[0]).toMatchObject({
      label: "California Ave?",
      muted: false,
    });

    // no doors heard on named station -> muted
    const silentStop = {
      station: "Millbrae",
      first_stationary_unix_s: 1000,
      doors_opened_unix_s: null,
      doors_closed_unix_s: null,
      last_stationary_unix_s: 1030,
    };
    expect(buildTripRows([silentStop], 0.99, 1100)[0]).toMatchObject({
      label: "Millbrae",
      muted: true,
      departureGuess: true,
      dwellGuess: true,
    });
  });
});
