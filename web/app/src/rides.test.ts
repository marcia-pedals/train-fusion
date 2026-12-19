import {describe, expect, it} from "vitest";
import type {MeasurementRecord, UploadRecord} from "./api";
import {
  filterRides,
  formatDirection,
  formatDuration,
  formatSharing,
  formatTrain,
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

  it("prefers complete upload over an earlier pending attempt", () => {
    const rides = mergeRides([], [
      makeUpload({upload_id: "20000102T150000Z-11111111", status: "pending"}),
      makeUpload({upload_id: "20000102T150000Z-22222222", status: "complete"}),
    ]);
    expect(rides).toHaveLength(1);
    expect(rides[0].recordingStatus).toBe("complete");
  });
});

describe("filterRides", () => {
  it("filters by shared facet, direction, and text query", () => {
    const rides = mergeRides(
      [
        makeMeasurement({id: "20000101T100000Z", direction: "northbound", train: {trip_number: 204, car_number: 410, car_position: "lower"}}),
        makeMeasurement({id: "20000102T150000Z", direction: "southbound", train: {trip_number: 101, car_number: 300, car_position: "upper"}}),
      ],
      [
        makeUpload({recording_id: "20000102T150000Z", status: "complete"}),
        makeUpload({upload_id: "20000103T080000Z-11111111", recording_id: "20000103T080000Z", status: "complete"}),
      ],
    );

    expect(filterRides(rides, {query: "", shared: "measurements", direction: "all"}).map((r) => r.id)).toEqual([
      "20000102T150000Z",
      "20000101T100000Z",
    ]);
    expect(filterRides(rides, {query: "", shared: "recording", direction: "all"}).map((r) => r.id)).toEqual([
      "20000103T080000Z",
      "20000102T150000Z",
    ]);
    expect(filterRides(rides, {query: "", shared: "all", direction: "northbound"}).map((r) => r.id)).toEqual([
      "20000101T100000Z",
    ]);
    expect(filterRides(rides, {query: "car 410", shared: "all", direction: "all"}).map((r) => r.id)).toEqual([
      "20000101T100000Z",
    ]);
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

  it("formats durations, train info, direction, sharing, and recording ids", () => {
    expect(formatDuration(1000, 1000 + 1805)).toBe("30:05");
    expect(formatDuration(1000, 1000 + 3665)).toBe("1:01:05");
    expect(formatDuration(1000, null)).toBeNull();

    expect(formatTrain({trip_number: 123, car_number: 312, car_position: "upper"})).toBe("Trip 123 · Car 312 · upper");
    expect(formatTrain({trip_number: 123, car_number: null, car_position: "unspecified"})).toBe("Trip 123");
    expect(formatTrain({trip_number: null, car_number: null, car_position: "unspecified"})).toBeNull();

    expect(formatDirection("southbound")).toBe("SB");
    expect(formatDirection("northbound")).toBe("NB");
    expect(formatDirection(null)).toBe("—");

    const [both] = mergeRides([makeMeasurement()], [makeUpload()]);
    expect(formatSharing(both)).toBe("Shared: Measurements, Recording");

    expect(parseRecordingIdUnixS("20000102T150000Z")).toBe(946825200);
    expect(parseRecordingIdUnixS("not-an-id")).toBeNull();
  });
});
