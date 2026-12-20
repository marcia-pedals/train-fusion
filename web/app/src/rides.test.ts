import {describe, expect, it} from "vitest";
import type {
  AdminMeasurementRecord,
  AdminUploadRecord,
  MeasurementRecord,
  UploadRecord,
} from "./api";
import {
  formatDirection,
  formatDuration,
  formatOwner,
  formatTrain,
  mergeAdminRides,
  mergeRides,
  parseRecordingIdUnixS,
  rideTitle,
  stationShortName,
} from "./rides";

function makeMeasurement(overrides: Partial<MeasurementRecord> = {}): MeasurementRecord {
  return {
    id: "20000102T150000Z",
    started_unix_s: 946825200,
    ended_unix_s: 946827005,
    app_version: "0.2 (1)",
    train: {trip_number: 101, car_number: 300, car_position: "upper"},
    direction: "southbound",
    station_confidence: 0.98,
    stops: [
      {station: "San Francisco 4th & King Street", doors_opened_unix_s: 946825260, doors_closed_unix_s: 946825300},
      {station: "San Jose Diridon", doors_opened_unix_s: 946826950, doors_closed_unix_s: 946826990},
    ],
    linked: true,
    shared_at_unix_s: 946827100,
    deletion_requested: false,
    ...overrides,
  };
}

function makeUpload(overrides: Partial<UploadRecord> = {}): UploadRecord {
  return {
    upload_id: "20000102T150000Z-deadbeef",
    recording_id: "20000102T150000Z",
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

  it("handles summary measurements without app_version or stop timestamps", () => {
    const summary: MeasurementRecord = {
      id: "20000102T150000Z",
      started_unix_s: 946825200,
      ended_unix_s: 946827005,
      train: {trip_number: 101, car_number: 300, car_position: "upper"},
      direction: "southbound",
      station_confidence: 0.98,
      stops: [
        {station: "San Francisco 4th & King Street"},
        {station: "San Jose Diridon"},
      ],
      linked: true,
      shared_at_unix_s: 946827100,
      deletion_requested: false,
    };
    const [ride] = mergeRides([summary], []);
    expect(rideTitle(ride)).toBe("San Francisco → San Jose");
    expect(ride.stops).toHaveLength(2);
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
  it("keeps simultaneous rides from different devices separate and preserves owner ids", () => {
    const m1: AdminMeasurementRecord = {
      ...makeMeasurement({id: "20000102T150000Z"}),
      uid: "u1",
      email: "u1@example.com",
      device_id: "aaaaaaaaaaaaaaaa",
    };
    const m2: AdminMeasurementRecord = {
      ...makeMeasurement({id: "20000102T150000Z"}),
      uid: null,
      email: null,
      device_id: "bbbbbbbbbbbbbbbb",
    };
    const u1: AdminUploadRecord = {
      ...makeUpload({recording_id: "20000102T150000Z"}),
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
  it("builds shortened station titles and flags low confidence", () => {
    const [confident] = mergeRides([makeMeasurement()], []);
    expect(rideTitle(confident)).toBe("San Francisco → San Jose");

    const [unsure] = mergeRides([makeMeasurement({station_confidence: 0.7})], []);
    expect(rideTitle(unsure)).toBe("San Francisco → San Jose (unsure)");

    const [uploadOnly] = mergeRides([], [makeUpload()]);
    expect(rideTitle(uploadOnly)).toBe("Uploaded recording");
  });

  it("shortens long station names", () => {
    expect(stationShortName("South San Francisco")).toBe("South SF");
    expect(stationShortName("California Avenue")).toBe("California Ave");
    expect(stationShortName("Example")).toBe("Example");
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
  });
});
