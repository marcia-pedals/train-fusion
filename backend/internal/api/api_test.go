package api

import (
	"bytes"
	"context"
	"crypto"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"io"
	"math"
	"math/big"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

const (
	testRec         = "20300101T120000Z"
	testRec2        = "20300101T130000Z"
	testDevice      = "dddddddddddddddddddddddddddddddddddddddd"
	testOtherDevice = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
)

var (
	testDeviceID      = hashSecret(testDevice)[:16]
	testOtherDeviceID = hashSecret(testOtherDevice)[:16]
)

type testEnv struct {
	t        *testing.T
	clock    time.Time
	docs     *MemoryDocs
	blobs    *MemoryBlobs
	identity *MemoryIdentity
	handler  http.Handler
}

func newTestEnv(t *testing.T, settings Settings) *testEnv {
	t.Helper()
	e := &testEnv{
		t:        t,
		clock:    time.Date(2030, 1, 2, 23, 0, 0, 0, time.UTC),
		docs:     NewMemoryDocs(),
		blobs:    NewMemoryBlobs(),
		identity: NewMemoryIdentity(),
	}
	deps := &Deps{
		Settings: settings,
		Docs:     e.docs,
		Blobs:    e.blobs,
		Identity: e.identity,
		Now:      func() time.Time { return e.clock },
	}
	e.handler = NewHandler(deps)
	return e
}

func defaultEnv(t *testing.T) *testEnv {
	s := DefaultSettings()
	s.Project = "test-project"
	s.RecordingsBucket = "test-bucket"
	s.ContactEmail = "contact@example.com"
	return newTestEnv(t, s)
}

func smallEnv(t *testing.T) *testEnv {
	s := DefaultSettings()
	s.Project = "test-project"
	s.RecordingsBucket = "test-bucket"
	s.MaxUploadBytes = 1000
	s.AnonUploadsPerDay = 2
	s.UserUploadsPerDay = 2
	s.SignupsPerDay = 2
	s.AnonMeasurementsPerDay = 2
	s.UserMeasurementsPerDay = 2
	s.AnonPosteriorsPerDay = 2
	s.UserPosteriorsPerDay = 2
	return newTestEnv(t, s)
}

func (e *testEnv) do(method, path string, uid, device string, body any) *httptest.ResponseRecorder {
	var reader io.Reader
	if body != nil {
		switch b := body.(type) {
		case []byte:
			reader = bytes.NewReader(b)
		case string:
			reader = strings.NewReader(b)
		default:
			raw, err := json.Marshal(body)
			if err != nil {
				e.t.Fatalf("marshal: %v", err)
			}
			reader = bytes.NewReader(raw)
		}
	}
	req := httptest.NewRequest(method, path, reader)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if uid != "" {
		req.Header.Set("Authorization", "Bearer token:"+uid+":"+uid+"@example.com")
	}
	if device != "" {
		req.Header.Set("X-Device-Secret", device)
	}
	rr := httptest.NewRecorder()
	e.handler.ServeHTTP(rr, req)
	return rr
}

func (e *testEnv) register(uid string) {
	rr := e.do("POST", "/v1/account", uid, "", nil)
	if rr.Code != 200 && rr.Code != 201 {
		e.t.Fatalf("register %s: %d %s", uid, rr.Code, rr.Body.String())
	}
}

func decodeJSON(t *testing.T, rr *httptest.ResponseRecorder) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(rr.Body.Bytes(), &m); err != nil {
		t.Fatalf("decode json (status %d): %v; body=%s", rr.Code, err, rr.Body.String())
	}
	return m
}

func sampleMeasurement() map[string]any {
	return map[string]any{
		"started_unix_s":     1763230502.12,
		"ended_unix_s":       1763233000.5,
		"app_version":        "0.2 (3)",
		"train":              map[string]any{"trip_number": 123, "car_number": 312, "car_position": "upper", "car_end": "north"},
		"direction":          "southbound",
		"station_confidence": 0.97,
		"stops":              []any{map[string]any{"station": "Example", "doors_opened_unix_s": 1763230600.0, "doors_closed_unix_s": 1763230640.0}},
	}
}

func sampleFiles(audio, meta int64) []map[string]any {
	return []map[string]any{
		{"name": "audio_000.m4a", "size": audio, "content_type": "audio/mp4"},
		{"name": "meta.json", "size": meta, "content_type": "application/json"},
	}
}

func (e *testEnv) startUpload(uid, device, rec string, files []map[string]any) *httptest.ResponseRecorder {
	if files == nil {
		files = sampleFiles(100, 10)
	}
	return e.do("POST", "/v1/uploads", uid, device, map[string]any{"recording_id": rec, "files": files})
}

func (e *testEnv) putMeasurement(uid, device, rec string, body map[string]any) *httptest.ResponseRecorder {
	if body == nil {
		body = sampleMeasurement()
	}
	return e.do("PUT", "/v1/measurements/"+rec, uid, device, body)
}

func TestAuthErrors(t *testing.T) {
	e := defaultEnv(t)
	for _, tc := range [][2]string{{"POST", "/v1/claim"}, {"DELETE", "/v1/account"}, {"POST", "/v1/account"}} {
		rr := e.do(tc[0], tc[1], "", "", nil)
		if rr.Code != 401 || decodeJSON(t, rr)["error"] != "unauthenticated" {
			t.Fatalf("%v: got %d %s", tc, rr.Code, rr.Body.String())
		}
	}
	for _, auth := range []string{"Bearer nonsense", "Basic token:u1", "Bearer "} {
		req := httptest.NewRequest("DELETE", "/v1/account", nil)
		req.Header.Set("Authorization", auth)
		rr := httptest.NewRecorder()
		e.handler.ServeHTTP(rr, req)
		if rr.Code != 401 || decodeJSON(t, rr)["error"] != "unauthenticated" {
			t.Fatalf("auth %q: got %d %s", auth, rr.Code, rr.Body.String())
		}
	}
	// unregistered
	rr := e.do("DELETE", "/v1/account", "u1", "", nil)
	if rr.Code != 403 || decodeJSON(t, rr)["error"] != "not_registered" {
		t.Fatalf("unregistered: %d %s", rr.Code, rr.Body.String())
	}
	// blocked
	e.register("u1")
	_ = e.docs.Update(context.Background(), "users/u1", map[string]any{"blocked": true})
	if rr := e.do("POST", "/v1/account", "u1", "", nil); rr.Code != 403 || decodeJSON(t, rr)["error"] != "blocked" {
		t.Fatalf("blocked: %d %s", rr.Code, rr.Body.String())
	}
	// bad device secret
	for _, secret := range []string{"short", strings.Repeat("x", 129), strings.Repeat("a", 31), strings.Repeat("a", 40) + "!"} {
		rr := e.startUpload("", secret, testRec, nil)
		if rr.Code != 400 || decodeJSON(t, rr)["error"] != "bad_device_secret" {
			t.Fatalf("secret %q: %d %s", secret, rr.Code, rr.Body.String())
		}
	}
	// boundary secrets accepted
	for _, secret := range []string{strings.Repeat("a", 32), strings.Repeat("Az09_-", 21) + "ab"} {
		if rr := e.startUpload("", secret, testRec, nil); rr.Code != 201 {
			t.Fatalf("valid secret: %d %s", rr.Code, rr.Body.String())
		}
	}
}

func TestAccountLifecycleAndLimits(t *testing.T) {
	e := defaultEnv(t)
	rr := e.do("POST", "/v1/account", "u1", "", nil)
	if rr.Code != 201 {
		t.Fatalf("expected 201, got %d", rr.Code)
	}
	m := decodeJSON(t, rr)
	if m["created"] != true || m["role"] != "member" || m["speed_unit"] != "mph" {
		t.Fatalf("unexpected register body: %v", m)
	}

	rr = e.do("PATCH", "/v1/account", "u1", "", map[string]any{"speed_unit": "kmh"})
	if rr.Code != 200 || decodeJSON(t, rr)["speed_unit"] != "kmh" {
		t.Fatalf("patch failed: %d %s", rr.Code, rr.Body.String())
	}
	if rr := e.do("PATCH", "/v1/account", "u1", "", map[string]any{"speed_unit": "knots"}); rr.Code != 400 {
		t.Fatalf("expected 400, got %d", rr.Code)
	}
	if rr := e.do("PATCH", "/v1/account", "u1", "", map[string]any{"extra": 1}); rr.Code != 400 {
		t.Fatalf("expected 400, got %d", rr.Code)
	}

	// verified email is required to register; unverified or missing-email signups are
	// rejected, deleted from Identity Platform, and do not consume the signup quota
	if doc, _ := e.docs.Get(context.Background(), "users/u1"); doc["email"] != "u1@example.com" {
		t.Fatalf("verified email: %v", doc["email"])
	}
	for _, tc := range []struct {
		uid   string
		token string
	}{
		{"u9", "token:u9:victim@example.com:unverified"},
		{"u10", "token:u10"},
	} {
		req := httptest.NewRequest("POST", "/v1/account", nil)
		req.Header.Set("Authorization", "Bearer "+tc.token)
		rr = httptest.NewRecorder()
		e.handler.ServeHTTP(rr, req)
		if rr.Code != 403 || decodeJSON(t, rr)["error"] != "email_not_verified" {
			t.Fatalf("%s expected 403 email_not_verified, got %d %s", tc.uid, rr.Code, rr.Body.String())
		}
		if doc, _ := e.docs.Get(context.Background(), "users/"+tc.uid); doc != nil {
			t.Fatalf("%s should not be created: %v", tc.uid, doc)
		}
	}
	if len(e.identity.Deleted) != 2 || e.identity.Deleted[0] != "u9" || e.identity.Deleted[1] != "u10" {
		t.Fatalf("expected unverified users deleted from identity, got %v", e.identity.Deleted)
	}
	if c, _ := e.docs.Get(context.Background(), "counters/signups-"+dayUTC(e.clock)); c["count"] != int64(1) {
		t.Fatalf("unverified signups should not increment signup counter: %v", c)
	}

	// legacy doc without role or speed_unit defaults to member / mph
	_ = e.docs.Set(context.Background(), "users/u2", map[string]any{"created_at": e.clock, "email": "u2@example.com", "blocked": false})
	rr = e.do("GET", "/v1/account", "u2", "", nil)
	m = decodeJSON(t, rr)
	if m["role"] != "member" || m["speed_unit"] != "mph" {
		t.Fatalf("legacy defaults: %v", m)
	}

	// signup limit & midnight rollover
	se := smallEnv(t)
	se.register("u1")
	se.register("u2")
	rr = se.do("POST", "/v1/account", "u3", "", nil)
	if rr.Code != 429 || decodeJSON(t, rr)["error"] != "signups_full" || rr.Header().Get("Retry-After") != "3600" {
		t.Fatalf("signup limit: %d %s retry=%s", rr.Code, rr.Body.String(), rr.Header().Get("Retry-After"))
	}
	if len(se.identity.Deleted) != 1 || se.identity.Deleted[0] != "u3" {
		t.Fatalf("expected u3 identity deleted, got %v", se.identity.Deleted)
	}
	se.clock = se.clock.Add(2 * time.Hour)
	if rr := se.do("POST", "/v1/account", "u3", "", nil); rr.Code != 201 {
		t.Fatalf("next day signup: %d %s", rr.Code, rr.Body.String())
	}
}

func TestMeasurementsPosteriorSummaryAndLimits(t *testing.T) {
	e := defaultEnv(t)
	e.register("u1")
	body := sampleMeasurement()
	body["model_hash"] = strings.Repeat("a", 64)
	body["stops"] = []any{
		map[string]any{"station": nil, "scheduled_departure_unix_s": nil},
		map[string]any{
			"station":                    "San Francisco 4th & King Street",
			"first_stationary_unix_s":    1763230595.0,
			"last_stationary_unix_s":     1763230645.0,
			"scheduled_departure_unix_s": 1763230620.0,
		},
		map[string]any{"station": "San Jose Diridon"},
	}
	body["trajectory"] = map[string]any{
		"started_unix_s": 1763230502.12,
		"step_s":         10.0,
		"speed_mps":      []float64{0.0, 12.5, 0.0},
		"position_m":     []any{0.0, 85.0, 140.0},
	}
	body["wheel_start_stop_unix_s"] = []any{1763230595.123, 1763230645.456}

	// posterior before measurement -> 404
	if rr := e.do("POST", "/v1/measurements/"+testRec+"/posterior", "u1", testDevice, map[string]any{"size": 100}); rr.Code != 404 {
		t.Fatalf("expected 404, got %d", rr.Code)
	}
	if rr := e.putMeasurement("u1", testDevice, testRec, body); rr.Code != 201 {
		t.Fatalf("put: %d %s", rr.Code, rr.Body.String())
	}
	// scheduled_departure_unix_s round-trips on GET /v1/measurements
	rrList := e.do("GET", "/v1/measurements", "u1", testDevice, nil)
	if rrList.Code != 200 {
		t.Fatalf("list: %d %s", rrList.Code, rrList.Body.String())
	}
	got := decodeJSON(t, rrList)["measurements"].([]any)[0].(map[string]any)
	gotStops := got["stops"].([]any)
	if gotStops[1].(map[string]any)["scheduled_departure_unix_s"] != 1763230620.0 || gotStops[0].(map[string]any)["scheduled_departure_unix_s"] != nil {
		t.Fatalf("unexpected stops: %v", gotStops)
	}
	// so do the marked wheel starts and stops, to the millisecond
	if w := got["wheel_start_stop_unix_s"].([]any); len(w) != 2 || w[0] != 1763230595.123 || w[1] != 1763230645.456 {
		t.Fatalf("unexpected wheel_start_stop_unix_s: %v", w)
	}
	if rr := e.do("POST", "/v1/measurements/"+testRec+"/posterior", "u1", testDevice, map[string]any{"size": 30_000_000}); rr.Code != 413 {
		t.Fatalf("expected 413, got %d", rr.Code)
	}
	rr := e.do("POST", "/v1/measurements/"+testRec+"/posterior", "u1", testDevice, map[string]any{"size": 1234, "content_type": "application/gzip"})
	if rr.Code != 200 {
		t.Fatalf("posterior start: %d %s", rr.Code, rr.Body.String())
	}
	blob := decodeJSON(t, rr)["blob"].(string)
	// asking again for the same size reuses the pending blob, uncounted
	for i := 0; i < 3; i++ {
		rr = e.do("POST", "/v1/measurements/"+testRec+"/posterior", "u1", testDevice, map[string]any{"size": 1234, "content_type": "application/gzip"})
		if rr.Code != 200 || decodeJSON(t, rr)["blob"] != blob {
			t.Fatalf("posterior retry should reuse %s: %d %s", blob, rr.Code, rr.Body.String())
		}
	}
	if rr := e.do("POST", "/v1/measurements/"+testRec+"/posterior/complete", "u1", testDevice, map[string]any{"blob": blob}); rr.Code != 409 {
		t.Fatalf("expected 409, got %d", rr.Code)
	}
	e.blobs.Objects[blob] = 1234
	rr = e.do("POST", "/v1/measurements/"+testRec+"/posterior/complete", "u1", testDevice, map[string]any{"blob": blob})
	if rr.Code != 200 || decodeJSON(t, rr)["posterior_blob"] != "gs://test-bucket/"+blob {
		t.Fatalf("posterior complete: %d %s", rr.Code, rr.Body.String())
	}
	rr = e.do("POST", "/v1/measurements/"+testRec+"/posterior", "u1", testDevice, map[string]any{"size": 3000})
	if rr.Code != 200 {
		t.Fatalf("new posterior blob: %d %s", rr.Code, rr.Body.String())
	}
	pendingBlob := decodeJSON(t, rr)["blob"].(string)
	e.blobs.Objects[pendingBlob] = 3000
	if rr := e.do("POST", "/v1/measurements/deletion-request?ride_id="+testRec, "u1", testDevice, nil); rr.Code != 200 {
		t.Fatalf("delete measurement: %d %s", rr.Code, rr.Body.String())
	}
	if rr := e.do("POST", "/v1/measurements/"+testRec+"/posterior/complete", "u1", testDevice, map[string]any{"blob": pendingBlob}); rr.Code != 409 || decodeJSON(t, rr)["error"] != "deletion_pending" {
		t.Fatalf("complete after deletion request: expected 409 deletion_pending, got %d %s", rr.Code, rr.Body.String())
	}
	// re-share to verify summary below
	if rr := e.do("PUT", "/v1/measurements/"+testRec+"?undo_deletion=true", "u1", testDevice, body); rr.Code != 200 {
		t.Fatalf("undo_deletion: %d %s", rr.Code, rr.Body.String())
	}

	// summary computes route and omits stops/trajectory
	rr = e.do("GET", "/v1/measurements?summary=true", "u1", testDevice, nil)
	ms := decodeJSON(t, rr)["measurements"].([]any)
	summary := ms[0].(map[string]any)
	if summary["route"] != "San Francisco → San Jose" || summary["ride_id"] != testRec+"-"+testDeviceID {
		t.Fatalf("summary: %v", summary)
	}
	if _, hasStops := summary["stops"]; hasStops {
		t.Fatalf("summary should omit stops")
	}

	// trajectories accept up to 10,000 samples (0.5 Hz for > 5.5 h) and reject 10,001
	longBody := sampleMeasurement()
	longBody["trajectory"] = map[string]any{
		"started_unix_s": 1763230502.12,
		"step_s":         2.0,
		"speed_mps":      make([]float64, 10000),
	}
	if rr := e.putMeasurement("u1", testDevice, testRec2, longBody); rr.Code != 201 {
		t.Fatalf("10000-sample trajectory expected 201, got %d %s", rr.Code, rr.Body.String())
	}
	tooLongBody := sampleMeasurement()
	tooLongBody["trajectory"] = map[string]any{
		"started_unix_s": 1763230502.12,
		"step_s":         2.0,
		"speed_mps":      make([]float64, 10001),
	}
	if rr := e.putMeasurement("u1", testDevice, "20300101T140000Z", tooLongBody); rr.Code != 400 {
		t.Fatalf("10001-sample trajectory expected 400, got %d %s", rr.Code, rr.Body.String())
	}

	// marked wheel times: none sent is an empty list; at most 1000
	rrList = e.do("GET", "/v1/measurements", "u1", testDevice, nil)
	for _, m := range decodeJSON(t, rrList)["measurements"].([]any) {
		if m := m.(map[string]any); m["id"] == testRec2 {
			if w, ok := m["wheel_start_stop_unix_s"].([]any); !ok || len(w) != 0 {
				t.Fatalf("expected no wheel times, got %v", m["wheel_start_stop_unix_s"])
			}
		}
	}
	manyWheels := sampleMeasurement()
	manyWheels["wheel_start_stop_unix_s"] = make([]float64, 1001)
	if rr := e.putMeasurement("u1", testDevice, "20300101T140000Z", manyWheels); rr.Code != 400 {
		t.Fatalf("1001 wheel times expected 400, got %d %s", rr.Code, rr.Body.String())
	}

	// measurement and posterior rate limits (global anon + per-account)
	se := smallEnv(t)
	se.register("u1")
	se.register("u2")
	if rr := se.putMeasurement("", testDevice, testRec, nil); rr.Code != 201 {
		t.Fatalf("1st: %d", rr.Code)
	}
	if rr := se.putMeasurement("", testOtherDevice, testRec2, nil); rr.Code != 201 {
		t.Fatalf("2nd: %d", rr.Code)
	}
	if rr := se.putMeasurement("", testDevice, "20300101T140000Z", nil); rr.Code != 429 {
		t.Fatalf("3rd expected 429, got %d", rr.Code)
	}
	// updating existing is not rate-limited
	if rr := se.putMeasurement("", testDevice, testRec, nil); rr.Code != 200 {
		t.Fatalf("update: %d", rr.Code)
	}

	// global anon posterior cap applies across devices and measurements
	rr = se.do("POST", "/v1/measurements/"+testRec+"/posterior", "", testDevice, map[string]any{"size": 100})
	if rr.Code != 200 {
		t.Fatalf("anon posterior 1: %d %s", rr.Code, rr.Body.String())
	}
	anonBlob1 := decodeJSON(t, rr)["blob"].(string)
	// retrying the same pending blob does not consume another slot
	rr = se.do("POST", "/v1/measurements/"+testRec+"/posterior", "", testDevice, map[string]any{"size": 100})
	if rr.Code != 200 || decodeJSON(t, rr)["blob"] != anonBlob1 {
		t.Fatalf("anon posterior retry should reuse: %d %s", rr.Code, rr.Body.String())
	}
	rr = se.do("POST", "/v1/measurements/"+testRec2+"/posterior", "", testOtherDevice, map[string]any{"size": 200})
	if rr.Code != 200 {
		t.Fatalf("anon posterior 2: %d %s", rr.Code, rr.Body.String())
	}
	rr = se.do("POST", "/v1/measurements/"+testRec+"/posterior", "", testDevice, map[string]any{"size": 300})
	if rr.Code != 429 || decodeJSON(t, rr)["error"] != "rate_limited" {
		t.Fatalf("anon posterior 3 expected 429, got %d %s", rr.Code, rr.Body.String())
	}

	// per-account posterior cap applies across measurements for one account, independent of other accounts
	if rr := se.putMeasurement("u1", testDevice, testRec, nil); rr.Code != 200 {
		t.Fatalf("u1 put 1: %d %s", rr.Code, rr.Body.String())
	}
	if rr := se.putMeasurement("u1", testDevice, testRec2, nil); rr.Code != 201 {
		t.Fatalf("u1 put 2: %d %s", rr.Code, rr.Body.String())
	}
	if rr := se.putMeasurement("u2", testOtherDevice, testRec, nil); rr.Code != 201 {
		t.Fatalf("u2 put 1: %d %s", rr.Code, rr.Body.String())
	}
	if rr := se.do("POST", "/v1/measurements/"+testRec+"/posterior", "u1", testDevice, map[string]any{"size": 111}); rr.Code != 200 {
		t.Fatalf("u1 posterior 1: %d %s", rr.Code, rr.Body.String())
	}
	if rr := se.do("POST", "/v1/measurements/"+testRec2+"/posterior", "u1", testDevice, map[string]any{"size": 222}); rr.Code != 200 {
		t.Fatalf("u1 posterior 2: %d %s", rr.Code, rr.Body.String())
	}
	if rr := se.do("POST", "/v1/measurements/"+testRec+"/posterior", "u1", testDevice, map[string]any{"size": 333}); rr.Code != 429 || decodeJSON(t, rr)["error"] != "rate_limited" {
		t.Fatalf("u1 posterior 3 expected 429, got %d %s", rr.Code, rr.Body.String())
	}
	// u2 has its own per-account cap
	if rr := se.do("POST", "/v1/measurements/"+testRec+"/posterior", "u2", testOtherDevice, map[string]any{"size": 444}); rr.Code != 200 {
		t.Fatalf("u2 posterior 1: %d %s", rr.Code, rr.Body.String())
	}
	// next UTC day resets u1's cap
	se.clock = se.clock.Add(2 * time.Hour)
	if rr := se.do("POST", "/v1/measurements/"+testRec+"/posterior", "u1", testDevice, map[string]any{"size": 333}); rr.Code != 200 {
		t.Fatalf("u1 posterior next day: %d %s", rr.Code, rr.Body.String())
	}
}

func TestUploadsClaimRidesAdminAndDeletions(t *testing.T) {
	e := defaultEnv(t)
	e.register("u1")
	e.register("u2")
	e.register("admin1")
	_ = e.docs.Update(context.Background(), "users/admin1", map[string]any{"role": "admin"})

	// anonymous upload + measurement on testDevice, then claim to u1
	rr := e.startUpload("", testDevice, testRec, nil)
	if rr.Code != 201 {
		t.Fatalf("startUpload: %d %s", rr.Code, rr.Body.String())
	}
	uploadID := decodeJSON(t, rr)["upload_id"].(string)
	// reuse pending upload and link when signed in
	if rr := e.startUpload("u1", testDevice, testRec, nil); rr.Code != 200 || decodeJSON(t, rr)["upload_id"] != uploadID {
		t.Fatalf("reuse upload: %d %s", rr.Code, rr.Body.String())
	}
	e.blobs.Objects["raw/"+uploadID+"/audio_000.m4a"] = 100
	e.blobs.Objects["raw/"+uploadID+"/meta.json"] = 10
	if rr := e.do("POST", "/v1/uploads/"+uploadID+"/complete", "u1", "", nil); rr.Code != 200 {
		t.Fatalf("complete: %d %s", rr.Code, rr.Body.String())
	}

	_ = e.putMeasurement("", testDevice, testRec, nil)
	_ = e.putMeasurement("", testOtherDevice, testRec, nil)
	rr = e.do("POST", "/v1/claim", "u1", testDevice, nil)
	if rr.Code != 200 {
		t.Fatalf("claim: %d %s", rr.Code, rr.Body.String())
	}
	if m := decodeJSON(t, rr); m["measurements"] != float64(1) || m["uploads"] != float64(0) {
		t.Fatalf("claim counts: %v", m)
	}

	// unified GET /v1/rides/{ride_id}
	u1RideID := testRec + "-" + testDeviceID
	anonRideID := testRec + "-" + testOtherDeviceID
	if rr := e.do("GET", "/v1/rides/"+u1RideID, "u2", "", nil); rr.Code != 404 {
		t.Fatalf("u2 should get 404, got %d", rr.Code)
	}
	rr = e.do("GET", "/v1/rides/"+u1RideID, "u1", "", nil)
	if rr.Code != 200 {
		t.Fatalf("u1 getRide: %d %s", rr.Code, rr.Body.String())
	}
	if m := decodeJSON(t, rr)["measurements"].([]any)[0].(map[string]any); m["email"] != nil {
		t.Fatalf("non-admin should not receive email: %v", m)
	}
	rr = e.do("GET", "/v1/rides/"+u1RideID, "admin1", "", nil)
	if rr.Code != 200 {
		t.Fatalf("admin getRide: %d %s", rr.Code, rr.Body.String())
	}
	if m := decodeJSON(t, rr)["measurements"].([]any)[0].(map[string]any); m["email"] != "u1@example.com" || m["device_id"] != testDeviceID {
		t.Fatalf("admin ride fields: %v", m)
	}
	rr = e.do("GET", "/v1/rides/"+anonRideID, "admin1", "", nil)
	if rr.Code != 200 {
		t.Fatalf("admin anon getRide: %d %s", rr.Code, rr.Body.String())
	}
	if m := decodeJSON(t, rr)["measurements"].([]any)[0].(map[string]any); m["uid"] != nil || m["device_id"] != testOtherDeviceID {
		t.Fatalf("admin anon fields: %v", m)
	}

	// non-admin /v1/admin/rides -> 403
	if rr := e.do("GET", "/v1/admin/rides", "u1", "", nil); rr.Code != 403 {
		t.Fatalf("expected 403, got %d", rr.Code)
	}

	// account delete marks measurements and uploads, tombstones users/u1, and blocks
	// stale ID tokens from resurrecting the account or burning the signup quota
	signupsBefore, _ := e.docs.Get(context.Background(), "counters/signups-"+dayUTC(e.clock))
	rr = e.do("DELETE", "/v1/account", "u1", "", nil)
	if rr.Code != 200 {
		t.Fatalf("delete account: %d %s", rr.Code, rr.Body.String())
	}
	if m := decodeJSON(t, rr); m["measurements_pending_deletion"] != float64(1) || m["uploads_pending_deletion"] != float64(1) {
		t.Fatalf("delete counts: %v", m)
	}
	if doc, _ := e.docs.Get(context.Background(), "users/u1"); doc == nil || doc["deleted_at"] == nil || doc["email"] != nil {
		t.Fatalf("expected tombstone with email cleared, got %v", doc)
	}
	for _, tc := range [][2]string{
		{"GET", "/v1/account"},
		{"POST", "/v1/account"},
		{"DELETE", "/v1/account"},
	} {
		if rr := e.do(tc[0], tc[1], "u1", "", nil); rr.Code != 401 || decodeJSON(t, rr)["error"] != "unauthenticated" {
			t.Fatalf("stale token %v after delete: expected 401 unauthenticated, got %d %s", tc, rr.Code, rr.Body.String())
		}
	}
	if signupsAfter, _ := e.docs.Get(context.Background(), "counters/signups-"+dayUTC(e.clock)); signupsAfter["count"] != signupsBefore["count"] {
		t.Fatalf("replaying POST /v1/account on deleted account must not increment signup counter: before=%v after=%v", signupsBefore, signupsAfter)
	}
	// undo_deletion re-shares unmarked
	if rr := e.putMeasurement("", testDevice, testRec, nil); rr.Code != 409 {
		t.Fatalf("expected 409, got %d", rr.Code)
	}
	if rr := e.do("PUT", "/v1/measurements/"+testRec+"?undo_deletion=true", "", testDevice, sampleMeasurement()); rr.Code != 200 {
		t.Fatalf("undo_deletion: %d %s", rr.Code, rr.Body.String())
	}
}

func TestPagesAndHTTP404405(t *testing.T) {
	e := defaultEnv(t)
	rr := e.do("GET", "/auth/email-link?oobCode=a%26b<c", "", "", nil)
	if rr.Code != 200 || !strings.Contains(rr.Body.String(), `href="trainfusion://auth/email-link?mode=signIn&amp;oobCode=a%26b%3Cc"`) {
		t.Fatalf("email-link: %d %s", rr.Code, rr.Body.String())
	}
	rr = e.do("GET", "/privacy", "", "", nil)
	if rr.Code != 200 || !strings.Contains(rr.Body.String(), "contact@example.com") {
		t.Fatalf("privacy: %d", rr.Code)
	}
	for name, ct := range iconTypes {
		rr := e.do("GET", "/"+name, "", "", nil)
		if rr.Code != 200 || rr.Header().Get("Content-Type") != ct || rr.Body.Len() < 1000 {
			t.Fatalf("icon %s: %d ct=%s len=%d", name, rr.Code, rr.Header().Get("Content-Type"), rr.Body.Len())
		}
	}
	if rr := e.do("GET", "/health", "", "", nil); rr.Code != 200 || rr.Body.String() != "ok" {
		t.Fatalf("health: %d %q", rr.Code, rr.Body.String())
	}
	if rr := e.do("GET", "/nowhere", "", "", nil); rr.Code != 404 || decodeJSON(t, rr)["error"] != "not_found" {
		t.Fatalf("404: %d %s", rr.Code, rr.Body.String())
	}
	if rr := e.do("PUT", "/v1/account", "", "", nil); rr.Code != 405 || decodeJSON(t, rr)["error"] != "method_not_allowed" {
		t.Fatalf("405: %d %s", rr.Code, rr.Body.String())
	} else if rr.Header().Get("X-Content-Type-Options") != "nosniff" {
		t.Fatalf("405 missing nosniff: %v", rr.Header())
	}

	// security headers on pages and API responses
	rr = e.do("GET", "/auth/email-link?oobCode=abc", "", "", nil)
	if rr.Header().Get("Cache-Control") != "no-store" ||
		rr.Header().Get("X-Frame-Options") != "DENY" ||
		rr.Header().Get("Referrer-Policy") != "no-referrer" ||
		rr.Header().Get("X-Content-Type-Options") != "nosniff" ||
		!strings.Contains(rr.Header().Get("Content-Security-Policy"), "frame-ancestors 'none'") {
		t.Fatalf("email-link security headers: %v", rr.Header())
	}
	rr = e.do("GET", "/v1/account", "", "", nil)
	if rr.Header().Get("Cache-Control") != "no-store" ||
		rr.Header().Get("X-Content-Type-Options") != "nosniff" ||
		rr.Header().Get("Content-Security-Policy") != "default-src 'none'; frame-ancestors 'none'" {
		t.Fatalf("api security headers: %v", rr.Header())
	}
}

func TestUploadSizeOverflowRejected(t *testing.T) {
	e := defaultEnv(t)
	files := []map[string]any{
		{"name": "audio_000.m4a", "size": int64(4_000_000_000), "content_type": "audio/mp4"},
		{"name": "audio_001.m4a", "size": int64(math.MaxInt64), "content_type": "audio/mp4"},
		{"name": "meta.json", "size": int64(10), "content_type": "application/json"},
	}
	rr := e.startUpload("", testDevice, testRec, files)
	if rr.Code != 413 || decodeJSON(t, rr)["error"] != "too_large" {
		t.Fatalf("overflow upload: expected 413 too_large, got %d %s", rr.Code, rr.Body.String())
	}
}

func TestIdentityPlatformJWTVerify(t *testing.T) {
	now := time.Date(2030, 1, 2, 12, 0, 0, 0, time.UTC)
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatalf("rsa key: %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "test"},
		NotBefore:    now.Add(-time.Hour),
		NotAfter:     now.Add(time.Hour),
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatalf("create cert: %v", err)
	}
	certPEM := string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}))

	var fetches atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fetches.Add(1)
		w.Header().Set("Cache-Control", "public, max-age=3600")
		_ = json.NewEncoder(w).Encode(map[string]string{"kid-1": certPEM})
	}))
	defer srv.Close()

	id := &IdentityPlatform{
		Project:             "test-project",
		CertsURL:            srv.URL,
		HTTPClient:          srv.Client(),
		CertRefreshCooldown: 30 * time.Second,
		Now:                 func() time.Time { return now },
	}

	signJWT := func(header, payload map[string]any) string {
		hb, _ := json.Marshal(header)
		pb, _ := json.Marshal(payload)
		signingInput := base64.RawURLEncoding.EncodeToString(hb) + "." + base64.RawURLEncoding.EncodeToString(pb)
		digest := sha256.Sum256([]byte(signingInput))
		sig, err := rsa.SignPKCS1v15(rand.Reader, key, crypto.SHA256, digest[:])
		if err != nil {
			t.Fatalf("sign: %v", err)
		}
		return signingInput + "." + base64.RawURLEncoding.EncodeToString(sig)
	}

	good := signJWT(
		map[string]any{"alg": "RS256", "kid": "kid-1"},
		map[string]any{
			"aud":   "test-project",
			"iss":   "https://securetoken.google.com/test-project",
			"sub":   "user-123",
			"email": "user@example.com",
			"iat":   now.Add(-time.Minute).Unix(),
			"exp":   now.Add(time.Hour).Unix(),
		},
	)
	claims, err := id.Verify(context.Background(), good)
	if err != nil || claims["sub"] != "user-123" || claims["email"] != "user@example.com" {
		t.Fatalf("verify good token: err=%v claims=%v", err, claims)
	}
	if got := fetches.Load(); got != 1 {
		t.Fatalf("expected 1 cert fetch, got %d", got)
	}

	// unknown kids within cooldown must not trigger repeated outbound fetches
	for i := 0; i < 5; i++ {
		badKid := signJWT(
			map[string]any{"alg": "RS256", "kid": "unknown-kid"},
			map[string]any{
				"aud": "test-project",
				"iss": "https://securetoken.google.com/test-project",
				"sub": "user-123",
				"iat": now.Unix(),
				"exp": now.Add(time.Hour).Unix(),
			},
		)
		if _, err := id.Verify(context.Background(), badKid); err == nil {
			t.Fatalf("expected unknown kid to fail")
		}
	}
	if got := fetches.Load(); got != 1 {
		t.Fatalf("expected cooldown to prevent refetches, got %d", got)
	}

	// once cooldown passes, an unknown kid triggers one refresh (and then cools down again)
	now = now.Add(31 * time.Second)
	badKid := signJWT(
		map[string]any{"alg": "RS256", "kid": "unknown-kid-2"},
		map[string]any{
			"aud": "test-project",
			"iss": "https://securetoken.google.com/test-project",
			"sub": "user-123",
			"iat": now.Unix(),
			"exp": now.Add(time.Hour).Unix(),
		},
	)
	if _, err := id.Verify(context.Background(), badKid); err == nil {
		t.Fatalf("expected unknown kid to fail")
	}
	if got := fetches.Load(); got != 2 {
		t.Fatalf("expected 1 refresh after cooldown, got %d", got)
	}

	// expired token rejected
	expired := signJWT(
		map[string]any{"alg": "RS256", "kid": "kid-1"},
		map[string]any{
			"aud": "test-project",
			"iss": "https://securetoken.google.com/test-project",
			"sub": "user-123",
			"iat": now.Add(-2 * time.Hour).Unix(),
			"exp": now.Add(-time.Hour).Unix(),
		},
	)
	if _, err := id.Verify(context.Background(), expired); err == nil {
		t.Fatalf("expected expired token to fail")
	}

	// wrong audience rejected
	wrongAud := signJWT(
		map[string]any{"alg": "RS256", "kid": "kid-1"},
		map[string]any{
			"aud": "other-project",
			"iss": "https://securetoken.google.com/test-project",
			"sub": "user-123",
			"iat": now.Unix(),
			"exp": now.Add(time.Hour).Unix(),
		},
	)
	if _, err := id.Verify(context.Background(), wrongAud); err == nil {
		t.Fatalf("expected wrong audience to fail")
	}
}
