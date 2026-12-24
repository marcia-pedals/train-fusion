package api

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const (
	URLLifetime          = 12 * time.Hour
	maxMeasurementBody   = 256 * 1024
	maxUploadBody        = 64 * 1024
	maxPosteriorMetaBody = 4 * 1024
	maxAccountBody       = 4 * 1024
)

var (
	Roles      = []string{"member", "admin"}
	SpeedUnits = []string{"mph", "kmh"}

	recordingIDRe  = regexp.MustCompile(`^[0-9]{8}T[0-9]{6}Z$`)
	opaqueRideIDRe = regexp.MustCompile(`^([0-9]{8}T[0-9]{6}Z)-([0-9a-f]{16})$`)
	uploadIDRe     = regexp.MustCompile(`^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$`)
	fileNameRe     = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$`)
	contentTypeRe  = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,63}/[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,63}$`)
	deviceSecretRe = regexp.MustCompile(`^[A-Za-z0-9_-]{32,128}$`)

	shortStations = map[string]string{
		"San Francisco 4th & King Street": "San Francisco",
		"South San Francisco":             "South SF",
		"California Avenue":               "California Ave",
		"San Jose Diridon":                "San Jose",
	}

	measurementSummaryFields = []string{
		"ride_id",
		"started_unix_s",
		"ended_unix_s",
		"train",
		"direction",
		"station_confidence",
		"stops",
		"uid",
		"device_hash",
		"shared_at",
		"deletion_requested_at",
	}

	uploadListFields = []string{
		"recording_id",
		"status",
		"uid",
		"device_hash",
		"created_at",
		"deletion_requested_at",
	}
)

// Deps holds all external dependencies of the HTTP API.
type Deps struct {
	Settings Settings
	Docs     Docs
	Blobs    Blobs
	Identity Identity
	Now      func() time.Time
}

func (d *Deps) now() time.Time {
	if d.Now != nil {
		return d.Now()
	}
	return time.Now().UTC()
}

// ------------------------------------------------------------------ errors

type apiError struct {
	Status  int
	Code    string
	Message string
	Extra   map[string]any
}

func (e *apiError) Error() string { return e.Message }

func errUnauthenticated(msg string) *apiError {
	if msg == "" {
		msg = "Sign in again."
	}
	return &apiError{Status: http.StatusUnauthorized, Code: "unauthenticated", Message: msg}
}

func errBadRequest(msg string) *apiError {
	return &apiError{Status: http.StatusBadRequest, Code: "bad_request", Message: msg}
}

func errNotFound(msg string) *apiError {
	if msg == "" {
		msg = "There's no such upload."
	}
	return &apiError{Status: http.StatusNotFound, Code: "not_found", Message: msg}
}

func errRideNotFound() *apiError {
	return &apiError{Status: http.StatusNotFound, Code: "not_found", Message: "There's no such ride."}
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	raw, err := json.Marshal(payload)
	if err != nil {
		log.Printf("json marshal error: %v", err)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"internal","message":"Something went wrong on the server. Try again later."}`))
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(raw)
}

func writeAPIError(w http.ResponseWriter, e *apiError) {
	body := map[string]any{
		"error":   e.Code,
		"message": e.Message,
	}
	for k, v := range e.Extra {
		body[k] = v
		if k == "retry_after_s" {
			w.Header().Set("Retry-After", fmt.Sprintf("%v", v))
		}
	}
	writeJSON(w, e.Status, body)
}

func handleErr(w http.ResponseWriter, err error) {
	var ae *apiError
	if errors.As(err, &ae) {
		writeAPIError(w, ae)
		return
	}
	log.Printf("unhandled error: %v", err)
	writeJSON(w, http.StatusInternalServerError, map[string]any{
		"error":   "internal",
		"message": "Something went wrong on the server. Try again later.",
	})
}

// ------------------------------------------------------------------ value helpers

func RoleOf(user map[string]any) string {
	if user != nil {
		if r, ok := user["role"].(string); ok {
			for _, valid := range Roles {
				if r == valid {
					return r
				}
			}
		}
	}
	return "member"
}

func SpeedUnitOf(user map[string]any) string {
	if user != nil {
		if u, ok := user["speed_unit"].(string); ok {
			for _, valid := range SpeedUnits {
				if u == valid {
					return u
				}
			}
		}
	}
	return "mph"
}

func stationShortName(name string) string {
	if short, ok := shortStations[name]; ok {
		return short
	}
	return name
}

func computeRoute(stopsVal any) any {
	var named []string
	switch list := stopsVal.(type) {
	case []any:
		for _, item := range list {
			if m, ok := item.(map[string]any); ok {
				if s, ok := m["station"].(string); ok && s != "" {
					named = append(named, s)
				}
			}
		}
	case []map[string]any:
		for _, m := range list {
			if s, ok := m["station"].(string); ok && s != "" {
				named = append(named, s)
			}
		}
	}
	if len(named) == 0 {
		return nil
	}
	origin := stationShortName(named[0])
	if len(named) == 1 {
		return origin
	}
	return origin + " → " + stationShortName(named[len(named)-1])
}

func asString(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

func asBool(v any) bool {
	if b, ok := v.(bool); ok {
		return b
	}
	return false
}

func asInt64(v any) (int64, bool) {
	switch x := v.(type) {
	case int:
		return int64(x), true
	case int64:
		return x, true
	case int32:
		return int64(x), true
	case float64:
		return int64(x), true
	default:
		return 0, false
	}
}

func asFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case float32:
		return float64(x), true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	default:
		return 0, false
	}
}

func unixTime(v any) any {
	if v == nil {
		return nil
	}
	if t, ok := v.(time.Time); ok {
		return float64(t.UnixNano()) / 1e9
	}
	return nil
}

func dayUTC(t time.Time) string {
	return t.UTC().Format("2006-01-02")
}

func secondsToMidnight(now time.Time) int {
	u := now.UTC()
	next := time.Date(u.Year(), u.Month(), u.Day()+1, 0, 0, 0, 0, time.UTC)
	secs := int(math.Ceil(next.Sub(u).Seconds()))
	if secs < 1 {
		return 1
	}
	return secs
}

func hashSecret(secret string) string {
	sum := sha256.Sum256([]byte(secret))
	return hex.EncodeToString(sum[:])
}

func opaqueRideID(recordingID, deviceHash string) string {
	if len(deviceHash) >= 16 {
		return recordingID + "-" + deviceHash[:16]
	}
	if deviceHash != "" {
		return recordingID + "-" + deviceHash
	}
	return recordingID
}

func deviceIDOf(deviceHash string) any {
	if deviceHash == "" {
		return nil
	}
	if len(deviceHash) >= 16 {
		return deviceHash[:16]
	}
	return deviceHash
}

// ------------------------------------------------------------------ strict JSON bodies

func readBodyLimited(r *http.Request, limit int64) ([]byte, error) {
	raw, err := io.ReadAll(io.LimitReader(r.Body, limit+1))
	if err != nil {
		return nil, errBadRequest("Bad request body.")
	}
	if int64(len(raw)) > limit {
		return nil, errBadRequest(fmt.Sprintf("The request body is over %d bytes.", limit))
	}
	return raw, nil
}

func decodeStrict(raw []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return errBadRequest(fmt.Sprintf("Bad request body (%v).", err))
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return errBadRequest("Bad request body (trailing data).")
	}
	return nil
}

type accountUpdateReq struct {
	SpeedUnit *string `json:"speed_unit"`
}

func (r *accountUpdateReq) validate() error {
	if r.SpeedUnit != nil && *r.SpeedUnit != "mph" && *r.SpeedUnit != "kmh" {
		return errBadRequest("Bad request body (speed_unit: expected 'mph' or 'kmh').")
	}
	return nil
}

type trainReq struct {
	TripNumber  *int64  `json:"trip_number"`
	CarNumber   *int64  `json:"car_number"`
	CarPosition *string `json:"car_position"`
	CarEnd      *string `json:"car_end"`
}

func (t *trainReq) toDoc() (map[string]any, error) {
	pos := "unspecified"
	if t.CarPosition != nil {
		pos = *t.CarPosition
	}
	switch pos {
	case "unspecified", "upper", "lower", "vestibule":
	default:
		return nil, errBadRequest("Bad request body (train.car_position: invalid value).")
	}
	end := "unspecified"
	if t.CarEnd != nil {
		end = *t.CarEnd
	}
	switch end {
	case "unspecified", "north", "middle", "south":
	default:
		return nil, errBadRequest("Bad request body (train.car_end: invalid value).")
	}
	var trip any
	if t.TripNumber != nil {
		trip = *t.TripNumber
	}
	var car any
	if t.CarNumber != nil {
		car = *t.CarNumber
	}
	return map[string]any{
		"trip_number":  trip,
		"car_number":   car,
		"car_position": pos,
		"car_end":      end,
	}, nil
}

type stopReq struct {
	Station                 *string  `json:"station"`
	FirstStationaryUnixS    *float64 `json:"first_stationary_unix_s"`
	LastStationaryUnixS     *float64 `json:"last_stationary_unix_s"`
	DoorsOpenedUnixS        *float64 `json:"doors_opened_unix_s"`
	DoorsClosedUnixS        *float64 `json:"doors_closed_unix_s"`
	ScheduledDepartureUnixS *float64 `json:"scheduled_departure_unix_s"`
}

func (s *stopReq) toDoc() (map[string]any, error) {
	var station any
	if s.Station != nil {
		if utf8.RuneCountInString(*s.Station) > 100 {
			return nil, errBadRequest("Bad request body (stops.station: too long).")
		}
		station = *s.Station
	}
	optFloat := func(p *float64) any {
		if p == nil {
			return nil
		}
		return *p
	}
	return map[string]any{
		"station":                    station,
		"first_stationary_unix_s":    optFloat(s.FirstStationaryUnixS),
		"last_stationary_unix_s":     optFloat(s.LastStationaryUnixS),
		"doors_opened_unix_s":        optFloat(s.DoorsOpenedUnixS),
		"doors_closed_unix_s":        optFloat(s.DoorsClosedUnixS),
		"scheduled_departure_unix_s": optFloat(s.ScheduledDepartureUnixS),
	}, nil
}

type trajectoryReq struct {
	StartedUnixS *float64    `json:"started_unix_s"`
	StepS        *float64    `json:"step_s"`
	SpeedMps     *[]float64  `json:"speed_mps"`
	PositionM    *[]*float64 `json:"position_m"`
}

func (tr *trajectoryReq) toDoc() (map[string]any, error) {
	if tr.StartedUnixS == nil {
		return nil, errBadRequest("Bad request body (trajectory.started_unix_s: required).")
	}
	if tr.StepS == nil || *tr.StepS <= 0 || *tr.StepS > 60 {
		return nil, errBadRequest("Bad request body (trajectory.step_s: must be in (0, 60]).")
	}
	if tr.SpeedMps == nil {
		return nil, errBadRequest("Bad request body (trajectory.speed_mps: required).")
	}
	if len(*tr.SpeedMps) > 10000 {
		return nil, errBadRequest("Bad request body (trajectory.speed_mps: over 10000 samples).")
	}
	speeds := make([]any, len(*tr.SpeedMps))
	for i, v := range *tr.SpeedMps {
		speeds[i] = v
	}
	var pos any
	if tr.PositionM != nil {
		if len(*tr.PositionM) > 10000 {
			return nil, errBadRequest("Bad request body (trajectory.position_m: over 10000 samples).")
		}
		if len(*tr.PositionM) != len(*tr.SpeedMps) {
			return nil, errBadRequest("trajectory.position_m must have the same length as trajectory.speed_mps.")
		}
		arr := make([]any, len(*tr.PositionM))
		for i, p := range *tr.PositionM {
			if p == nil {
				arr[i] = nil
			} else {
				arr[i] = *p
			}
		}
		pos = arr
	}
	return map[string]any{
		"started_unix_s": *tr.StartedUnixS,
		"step_s":         *tr.StepS,
		"speed_mps":      speeds,
		"position_m":     pos,
	}, nil
}

type measurementReq struct {
	StartedUnixS      *float64       `json:"started_unix_s"`
	EndedUnixS        *float64       `json:"ended_unix_s"`
	AppVersion        *string        `json:"app_version"`
	ModelHash         *string        `json:"model_hash"`
	Train             *trainReq      `json:"train"`
	Direction         *string        `json:"direction"`
	StationConfidence *float64       `json:"station_confidence"`
	Stops             *[]stopReq     `json:"stops"`
	Trajectory        *trajectoryReq `json:"trajectory"`
	WheelStartStop    *[]float64     `json:"wheel_start_stop_unix_s"`
}

func (m *measurementReq) toDoc() (map[string]any, error) {
	if m.StartedUnixS == nil {
		return nil, errBadRequest("Bad request body (started_unix_s: required).")
	}
	if m.AppVersion == nil {
		return nil, errBadRequest("Bad request body (app_version: required).")
	}
	if utf8.RuneCountInString(*m.AppVersion) > 64 {
		return nil, errBadRequest("Bad request body (app_version: too long).")
	}
	if m.Stops == nil {
		return nil, errBadRequest("Bad request body (stops: required).")
	}
	if len(*m.Stops) > 200 {
		return nil, errBadRequest("Bad request body (stops: at most 200 items).")
	}
	// the times the rider marked the wheels starting or stopping; apps from before it don't send it
	wheel := []any{}
	if m.WheelStartStop != nil {
		if len(*m.WheelStartStop) > 1000 {
			return nil, errBadRequest("Bad request body (wheel_start_stop_unix_s: at most 1000 items).")
		}
		for _, t := range *m.WheelStartStop {
			wheel = append(wheel, t)
		}
	}

	var ended any
	if m.EndedUnixS != nil {
		ended = *m.EndedUnixS
	}
	var modelHash any
	if m.ModelHash != nil {
		if utf8.RuneCountInString(*m.ModelHash) > 128 {
			return nil, errBadRequest("Bad request body (model_hash: too long).")
		}
		modelHash = *m.ModelHash
	}
	var trainDoc any
	if m.Train != nil {
		var err error
		trainDoc, err = m.Train.toDoc()
		if err != nil {
			return nil, err
		}
	}
	var direction any
	if m.Direction != nil {
		if utf8.RuneCountInString(*m.Direction) > 32 {
			return nil, errBadRequest("Bad request body (direction: too long).")
		}
		direction = *m.Direction
	}
	var conf any
	if m.StationConfidence != nil {
		conf = *m.StationConfidence
	}
	stops := make([]any, len(*m.Stops))
	for i := range *m.Stops {
		sd, err := (*m.Stops)[i].toDoc()
		if err != nil {
			return nil, err
		}
		stops[i] = sd
	}
	var trajDoc any
	if m.Trajectory != nil {
		var err error
		trajDoc, err = m.Trajectory.toDoc()
		if err != nil {
			return nil, err
		}
	}

	return map[string]any{
		"started_unix_s":     *m.StartedUnixS,
		"ended_unix_s":       ended,
		"app_version":        *m.AppVersion,
		"model_hash":         modelHash,
		"train":              trainDoc,
		"direction":          direction,
		"station_confidence": conf,
		"stops":              stops,
		"trajectory":         trajDoc,

		"wheel_start_stop_unix_s": wheel,
	}, nil
}

type posteriorStartReq struct {
	Size        *int64  `json:"size"`
	ContentType *string `json:"content_type"`
}

func (p *posteriorStartReq) parse() (int64, string, error) {
	if p.Size == nil || *p.Size < 1 {
		return 0, "", errBadRequest("Bad request body (size: must be >= 1).")
	}
	ct := "application/gzip"
	if p.ContentType != nil {
		ct = *p.ContentType
	}
	if !contentTypeRe.MatchString(ct) {
		return 0, "", errBadRequest("Bad request body (content_type: invalid).")
	}
	return *p.Size, ct, nil
}

type posteriorCompleteReq struct {
	Blob *string `json:"blob"`
}

func (p *posteriorCompleteReq) parse() (string, error) {
	if p.Blob == nil || len(*p.Blob) < 1 || len(*p.Blob) > 256 {
		return "", errBadRequest("Bad request body (blob: must be 1..256 chars).")
	}
	return *p.Blob, nil
}

type fileSpecReq struct {
	Name        *string `json:"name"`
	Size        *int64  `json:"size"`
	ContentType *string `json:"content_type"`
}

type uploadStartReq struct {
	RecordingID *string        `json:"recording_id"`
	Files       *[]fileSpecReq `json:"files"`
}

func (u *uploadStartReq) parse() (string, []map[string]any, int64, bool, error) {
	if u.RecordingID == nil || !recordingIDRe.MatchString(*u.RecordingID) {
		return "", nil, 0, false, errBadRequest("Bad request body (recording_id: invalid).")
	}
	if u.Files == nil || len(*u.Files) < 1 || len(*u.Files) > 50 {
		return "", nil, 0, false, errBadRequest("Bad request body (files: must have 1..50 items).")
	}
	seen := make(map[string]struct{}, len(*u.Files))
	files := make([]map[string]any, 0, len(*u.Files))
	var total int64
	overflow := false
	hasMeta := false
	for _, f := range *u.Files {
		if f.Name == nil || !fileNameRe.MatchString(*f.Name) {
			return "", nil, 0, false, errBadRequest("Bad request body (files.name: invalid).")
		}
		if f.Size == nil || *f.Size < 0 {
			return "", nil, 0, false, errBadRequest("Bad request body (files.size: must be >= 0).")
		}
		if f.ContentType == nil || !contentTypeRe.MatchString(*f.ContentType) {
			return "", nil, 0, false, errBadRequest("Bad request body (files.content_type: invalid).")
		}
		if _, dup := seen[*f.Name]; dup {
			return "", nil, 0, false, errBadRequest("File names must be distinct.")
		}
		seen[*f.Name] = struct{}{}
		if *f.Name == "meta.json" {
			hasMeta = true
		}
		if *f.Size > math.MaxInt64-total {
			overflow = true
		} else {
			total += *f.Size
		}
		files = append(files, map[string]any{
			"name":         *f.Name,
			"size":         *f.Size,
			"content_type": *f.ContentType,
		})
	}
	if !hasMeta {
		return "", nil, 0, false, errBadRequest("An upload must include meta.json.")
	}
	return *u.RecordingID, files, total, overflow, nil
}

// ------------------------------------------------------------------ server

type server struct {
	deps *Deps
}

// NewHandler constructs the HTTP handler for the recorder API.
func NewHandler(deps *Deps) http.Handler {
	s := &server{deps: deps}
	mux := http.NewServeMux()

	// Account
	mux.HandleFunc("GET /v1/account", s.wrap(s.getAccount))
	mux.HandleFunc("PATCH /v1/account", s.wrap(s.updateAccount))
	mux.HandleFunc("POST /v1/account", s.wrap(s.registerAccount))
	mux.HandleFunc("DELETE /v1/account", s.wrap(s.deleteAccount))
	mux.HandleFunc("POST /v1/claim", s.wrap(s.claim))

	// Measurements
	mux.HandleFunc("PUT /v1/measurements/{ride_id}", s.wrap(s.putMeasurement))
	mux.HandleFunc("POST /v1/measurements/{ride_id}/posterior", s.wrap(s.startPosteriorUpload))
	mux.HandleFunc("POST /v1/measurements/{ride_id}/posterior/complete", s.wrap(s.completePosteriorUpload))
	mux.HandleFunc("GET /v1/measurements", s.wrap(s.listMeasurements))
	mux.HandleFunc("POST /v1/measurements/deletion-request", s.wrap(s.askMeasurementDeletion))

	// Uploads
	mux.HandleFunc("POST /v1/uploads", s.wrap(s.startUpload))
	mux.HandleFunc("POST /v1/uploads/deletion-request", s.wrap(s.askUploadDeletion))
	mux.HandleFunc("POST /v1/uploads/{upload_id}/complete", s.wrap(s.completeUpload))
	mux.HandleFunc("GET /v1/uploads", s.wrap(s.listUploads))

	// Rides (unified member + admin detail endpoint)
	mux.HandleFunc("GET /v1/rides/{ride_id}", s.wrap(s.getRide))

	// Admin
	mux.HandleFunc("GET /v1/admin/rides", s.wrap(s.adminListRides))

	// Pages & icons
	addPageRoutes(mux, deps.Settings)

	return securityHeaders(&jsonErrorInterceptor{next: mux})
}

func securityHeaders(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("Referrer-Policy", "no-referrer")
		h.Set("X-Frame-Options", "DENY")
		if strings.HasPrefix(r.URL.Path, "/v1/") {
			h.Set("Cache-Control", "no-store")
			h.Set("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
		} else if r.URL.Path == "/auth/email-link" {
			h.Set("Cache-Control", "no-store")
		}
		next.ServeHTTP(w, r)
	})
}

func (s *server) wrap(fn func(http.ResponseWriter, *http.Request) error) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if err := fn(w, r); err != nil {
			handleErr(w, err)
		}
	}
}

// jsonErrorInterceptor converts ServeMux's default plain-text 404/405 into JSON API errors.
type jsonErrorInterceptor struct {
	next http.Handler
}

func (j *jsonErrorInterceptor) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	rw := &interceptWriter{ResponseWriter: w}
	j.next.ServeHTTP(rw, r)
	if rw.intercepted == http.StatusNotFound {
		writeJSON(w, http.StatusNotFound, map[string]any{
			"error":   "not_found",
			"message": "There's nothing here.",
		})
	} else if rw.intercepted == http.StatusMethodNotAllowed {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]any{
			"error":   "method_not_allowed",
			"message": "That method isn't allowed here.",
		})
	}
}

type interceptWriter struct {
	http.ResponseWriter
	wroteHeader bool
	intercepted int
}

func (w *interceptWriter) WriteHeader(code int) {
	if w.wroteHeader {
		return
	}
	w.wroteHeader = true
	if (code == http.StatusNotFound || code == http.StatusMethodNotAllowed) &&
		strings.HasPrefix(w.Header().Get("Content-Type"), "text/plain") {
		w.Header().Del("Content-Type")
		w.intercepted = code
		return
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *interceptWriter) Write(p []byte) (int, error) {
	if !w.wroteHeader {
		w.WriteHeader(http.StatusOK)
	}
	if w.intercepted != 0 {
		return len(p), nil
	}
	return w.ResponseWriter.Write(p)
}

// ------------------------------------------------------------------ auth helpers

func (s *server) claimsOf(r *http.Request) (map[string]any, error) {
	h := r.Header.Get("Authorization")
	if h == "" {
		return nil, nil
	}
	scheme, token, found := strings.Cut(h, " ")
	token = strings.TrimSpace(token)
	if !found || !strings.EqualFold(scheme, "bearer") || token == "" {
		return nil, errUnauthenticated("")
	}
	claims, err := s.deps.Identity.Verify(r.Context(), token)
	if err != nil {
		if errors.Is(err, ErrInvalidToken) {
			return nil, errUnauthenticated("")
		}
		return nil, err
	}
	return claims, nil
}

func (s *server) tokenClaims(r *http.Request) (map[string]any, error) {
	claims, err := s.claimsOf(r)
	if err != nil {
		return nil, err
	}
	if claims == nil {
		return nil, errUnauthenticated("Sign in first.")
	}
	return claims, nil
}

func (s *server) registeredUser(ctx context.Context, claims map[string]any) (string, map[string]any, error) {
	uid := asString(claims["sub"])
	user, err := s.deps.Docs.Get(ctx, "users/"+uid)
	if err != nil {
		return "", nil, err
	}
	if user == nil {
		return "", nil, &apiError{
			Status:  http.StatusForbidden,
			Code:    "not_registered",
			Message: "This account isn't registered. Sign in again.",
		}
	}
	if user["deleted_at"] != nil {
		return "", nil, errUnauthenticated("This account has been deleted.")
	}
	if asBool(user["blocked"]) {
		return "", nil, &apiError{
			Status:  http.StatusForbidden,
			Code:    "blocked",
			Message: "This account has been blocked.",
		}
	}
	return uid, user, nil
}

func (s *server) requireAccount(r *http.Request) (string, map[string]any, error) {
	claims, err := s.tokenClaims(r)
	if err != nil {
		return "", nil, err
	}
	return s.registeredUser(r.Context(), claims)
}

func (s *server) requireAdmin(r *http.Request) (string, error) {
	uid, user, err := s.requireAccount(r)
	if err != nil {
		return "", err
	}
	if RoleOf(user) != "admin" {
		return "", &apiError{
			Status:  http.StatusForbidden,
			Code:    "forbidden",
			Message: "Admin access is required.",
		}
	}
	return uid, nil
}

func (s *server) optionalAccountUser(r *http.Request) (string, map[string]any, error) {
	claims, err := s.claimsOf(r)
	if err != nil || claims == nil {
		return "", nil, err
	}
	return s.registeredUser(r.Context(), claims)
}

func (s *server) optionalDevice(r *http.Request) (string, error) {
	if _, present := r.Header["X-Device-Secret"]; !present {
		return "", nil
	}
	secret := r.Header.Get("X-Device-Secret")
	if !deviceSecretRe.MatchString(secret) {
		return "", &apiError{
			Status:  http.StatusBadRequest,
			Code:    "bad_device_secret",
			Message: "The device secret is malformed.",
		}
	}
	return hashSecret(secret), nil
}

func (s *server) requireDevice(r *http.Request) (string, error) {
	dh, err := s.optionalDevice(r)
	if err != nil {
		return "", err
	}
	if dh == "" {
		return "", &apiError{
			Status:  http.StatusBadRequest,
			Code:    "bad_device_secret",
			Message: "The X-Device-Secret header is missing.",
		}
	}
	return dh, nil
}

func (s *server) requireDeviceOrAccount(r *http.Request) (string, string, map[string]any, error) {
	dh, err := s.optionalDevice(r)
	if err != nil {
		return "", "", nil, err
	}
	uid, user, err := s.optionalAccountUser(r)
	if err != nil {
		return "", "", nil, err
	}
	if dh == "" && uid == "" {
		return "", "", nil, errUnauthenticated("Send a device secret or sign in.")
	}
	return dh, uid, user, nil
}

// ------------------------------------------------------------------ counters

func (s *server) counted(ctx context.Context, counter string, limit int, then func(Tx) error) (bool, error) {
	allowed := false
	err := s.deps.Docs.RunTransaction(ctx, func(ctx context.Context, tx Tx) error {
		c, err := tx.Get(ctx, "counters/"+counter)
		if err != nil {
			return err
		}
		var n int64
		if c != nil {
			n, _ = asInt64(c["count"])
		}
		if int(n) >= limit {
			allowed = false
			return nil
		}
		if then != nil {
			if err := then(tx); err != nil {
				return err
			}
		}
		if err := tx.Set("counters/"+counter, map[string]any{"count": n + 1}); err != nil {
			return err
		}
		allowed = true
		return nil
	})
	return allowed, err
}

// ------------------------------------------------------------------ account endpoints

func formatAccount(uid string, user map[string]any) map[string]any {
	var email any
	if user["email"] != nil {
		email = user["email"]
	}
	return map[string]any{
		"uid":        uid,
		"email":      email,
		"role":       RoleOf(user),
		"speed_unit": SpeedUnitOf(user),
	}
}

func (s *server) getAccount(w http.ResponseWriter, r *http.Request) error {
	uid, user, err := s.requireAccount(r)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, formatAccount(uid, user))
	return nil
}

func (s *server) updateAccount(w http.ResponseWriter, r *http.Request) error {
	uid, user, err := s.requireAccount(r)
	if err != nil {
		return err
	}
	raw, err := readBodyLimited(r, maxAccountBody)
	if err != nil {
		return err
	}
	var req accountUpdateReq
	if err := decodeStrict(raw, &req); err != nil {
		return err
	}
	if err := req.validate(); err != nil {
		return err
	}
	updates := map[string]any{}
	if req.SpeedUnit != nil {
		updates["speed_unit"] = *req.SpeedUnit
	}
	if len(updates) > 0 {
		if err := s.deps.Docs.Update(r.Context(), "users/"+uid, updates); err != nil {
			return err
		}
		user = cloneMap(user)
		for k, v := range updates {
			user[k] = v
		}
	}
	writeJSON(w, http.StatusOK, formatAccount(uid, user))
	return nil
}

func (s *server) registerAccount(w http.ResponseWriter, r *http.Request) error {
	claims, err := s.tokenClaims(r)
	if err != nil {
		return err
	}
	uid := asString(claims["sub"])
	existing, err := s.deps.Docs.Get(r.Context(), "users/"+uid)
	if err != nil {
		return err
	}
	if existing != nil {
		if existing["deleted_at"] != nil {
			return errUnauthenticated("This account has been deleted.")
		}
		if asBool(existing["blocked"]) {
			return &apiError{Status: http.StatusForbidden, Code: "blocked", Message: "This account has been blocked."}
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"created":    false,
			"role":       RoleOf(existing),
			"speed_unit": SpeedUnitOf(existing),
		})
		return nil
	}

	// Only allow accounts whose sign-in proved the email belongs to them (email link,
	// Google, Apple). Password sign-up, which Identity Platform's email provider also
	// accepts, takes any unverified address; delete that rogue user without consuming
	// the daily signup quota.
	email, _ := claims["email"].(string)
	if email == "" || claims["email_verified"] != true {
		if delErr := s.deps.Identity.DeleteUser(r.Context(), uid); delErr != nil {
			log.Printf("couldn't delete the identity user of an unverified signup: %v", delErr)
		}
		return &apiError{
			Status:  http.StatusForbidden,
			Code:    "email_not_verified",
			Message: "A verified email address is required. Sign in with Apple, Google, or an emailed sign-in link.",
		}
	}

	now := s.deps.now()
	var outcome, role, speedUnit string
	err = s.deps.Docs.RunTransaction(r.Context(), func(ctx context.Context, tx Tx) error {
		user, err := tx.Get(ctx, "users/"+uid)
		if err != nil {
			return err
		}
		if user != nil {
			if user["deleted_at"] != nil {
				outcome = "deleted"
				return nil
			}
			if asBool(user["blocked"]) {
				outcome, role, speedUnit = "blocked", RoleOf(user), SpeedUnitOf(user)
				return nil
			}
			outcome, role, speedUnit = "exists", RoleOf(user), SpeedUnitOf(user)
			return nil
		}
		counter := "signups-" + dayUTC(now)
		c, err := tx.Get(ctx, "counters/"+counter)
		if err != nil {
			return err
		}
		var n int64
		if c != nil {
			n, _ = asInt64(c["count"])
		}
		if int(n) >= s.deps.Settings.SignupsPerDay {
			outcome, role, speedUnit = "full", "member", "mph"
			return nil
		}
		if err := tx.Set("users/"+uid, map[string]any{
			"created_at": now,
			"email":      email,
			"blocked":    false,
			"role":       "member",
			"speed_unit": "mph",
		}); err != nil {
			return err
		}
		if err := tx.Set("counters/"+counter, map[string]any{"count": n + 1}); err != nil {
			return err
		}
		outcome, role, speedUnit = "created", "member", "mph"
		return nil
	})
	if err != nil {
		return err
	}

	switch outcome {
	case "deleted":
		return errUnauthenticated("This account has been deleted.")
	case "blocked":
		return &apiError{Status: http.StatusForbidden, Code: "blocked", Message: "This account has been blocked."}
	case "exists":
		writeJSON(w, http.StatusOK, map[string]any{"created": false, "role": role, "speed_unit": speedUnit})
		return nil
	case "created":
		log.Printf("registered a new account")
		writeJSON(w, http.StatusCreated, map[string]any{"created": true, "role": role, "speed_unit": speedUnit})
		return nil
	default:
		if delErr := s.deps.Identity.DeleteUser(r.Context(), uid); delErr != nil {
			log.Printf("couldn't delete the identity user of a refused signup: %v", delErr)
		}
		return &apiError{
			Status:  http.StatusTooManyRequests,
			Code:    "signups_full",
			Message: "Too many new accounts today; try again tomorrow. You can still record and upload without an account.",
			Extra:   map[string]any{"retry_after_s": secondsToMidnight(now)},
		}
	}
}

func (s *server) deleteAccount(w http.ResponseWriter, r *http.Request) error {
	uid, _, err := s.requireAccount(r)
	if err != nil {
		return err
	}
	ctx := r.Context()
	rawM, err := s.deps.Docs.Query(ctx, "measurements", "uid", uid, []string{"deletion_requested_at"})
	if err != nil {
		return err
	}
	rawU, err := s.deps.Docs.Query(ctx, "uploads", "uid", uid, []string{"deletion_requested_at"})
	if err != nil {
		return err
	}
	mIDs := unmarkedIDs(rawM)
	uIDs := unmarkedIDs(rawU)
	if err := s.requestDeletion(ctx, uIDs, mIDs, "account_deleted", uid, ""); err != nil {
		return err
	}
	if err := s.deps.Identity.DeleteUser(ctx, uid); err != nil {
		return err
	}
	// Replace the user doc with a tombstone (email stripped) rather than deleting it,
	// so an unexpired ID token cannot resurrect the account or burn the daily signup
	// quota via POST /v1/account.
	if err := s.deps.Docs.Set(ctx, "users/"+uid, map[string]any{
		"deleted_at": s.deps.now(),
		"email":      nil,
		"blocked":    false,
	}); err != nil {
		return err
	}
	log.Printf("deleted an account (%d measurements, %d uploads to delete)", len(mIDs), len(uIDs))
	writeJSON(w, http.StatusOK, map[string]any{
		"measurements_pending_deletion": len(mIDs),
		"uploads_pending_deletion":      len(uIDs),
	})
	return nil
}

func (s *server) claim(w http.ResponseWriter, r *http.Request) error {
	uid, _, err := s.requireAccount(r)
	if err != nil {
		return err
	}
	deviceHash, err := s.requireDevice(r)
	if err != nil {
		return err
	}
	ctx := r.Context()
	counts := map[string]int{}
	for _, col := range []string{"uploads", "measurements"} {
		entries, err := s.deps.Docs.Query(ctx, col, "device_hash", deviceHash, nil)
		if err != nil {
			return err
		}
		n := 0
		for _, e := range entries {
			if e.Data["uid"] == nil {
				if err := s.deps.Docs.Update(ctx, col+"/"+e.ID, map[string]any{"uid": uid}); err != nil {
					return err
				}
				n++
			}
		}
		counts[col] = n
	}
	writeJSON(w, http.StatusOK, counts)
	return nil
}

// ------------------------------------------------------------------ measurements

func measurementPath(rideID, deviceHash string) (string, error) {
	if !recordingIDRe.MatchString(rideID) {
		return "", errBadRequest("A ride id is a recording id, like 20000101T000000Z.")
	}
	return fmt.Sprintf("measurements/%s-%s", rideID, deviceHash[:16]), nil
}

func parseBoolQuery(r *http.Request, name string) bool {
	v := strings.ToLower(strings.TrimSpace(r.URL.Query().Get(name)))
	return v == "true" || v == "1" || v == "yes"
}

func (s *server) putMeasurement(w http.ResponseWriter, r *http.Request) error {
	deviceHash, err := s.requireDevice(r)
	if err != nil {
		return err
	}
	uid, _, err := s.optionalAccountUser(r)
	if err != nil {
		return err
	}
	rideID := r.PathValue("ride_id")
	path, err := measurementPath(rideID, deviceHash)
	if err != nil {
		return err
	}
	raw, err := readBodyLimited(r, maxMeasurementBody)
	if err != nil {
		return err
	}
	var req measurementReq
	if err := decodeStrict(raw, &req); err != nil {
		return err
	}
	doc, err := req.toDoc()
	if err != nil {
		return err
	}

	undoDeletion := parseBoolQuery(r, "undo_deletion")
	ctx := r.Context()
	now := s.deps.now()
	existing, err := s.deps.Docs.Get(ctx, path)
	if err != nil {
		return err
	}

	var linkedTo any
	if existing != nil && existing["uid"] != nil {
		linkedTo = existing["uid"]
	} else if uid != "" {
		linkedTo = uid
	}
	if existing != nil && existing["deletion_requested_at"] != nil {
		if !undoDeletion {
			return &apiError{
				Status:  http.StatusConflict,
				Code:    "deletion_pending",
				Message: "These measurements are waiting to be deleted, so they can't be shared again.",
			}
		}
		if uid != "" {
			linkedTo = uid
		} else {
			linkedTo = nil
		}
	}

	doc["ride_id"] = rideID
	doc["device_hash"] = deviceHash
	doc["uid"] = linkedTo
	doc["shared_at"] = now
	doc["deletion_requested_at"] = nil
	if existing != nil {
		doc["posterior_blob"] = existing["posterior_blob"]
		doc["posterior_bytes"] = existing["posterior_bytes"]
		doc["pending_posterior_blob"] = existing["pending_posterior_blob"]
		doc["pending_posterior_bytes"] = existing["pending_posterior_bytes"]
		doc["pending_posterior_content_type"] = existing["pending_posterior_content_type"]
		if err := s.deps.Docs.Set(ctx, path, doc); err != nil {
			return err
		}
		writeJSON(w, http.StatusOK, map[string]any{"id": rideID})
		return nil
	}

	doc["posterior_blob"] = nil
	doc["posterior_bytes"] = nil
	doc["pending_posterior_blob"] = nil
	doc["pending_posterior_bytes"] = nil
	doc["pending_posterior_content_type"] = nil

	var counter string
	var limit int
	if uid != "" {
		counter = fmt.Sprintf("user-measurements-%s-%s", uid, dayUTC(now))
		limit = s.deps.Settings.UserMeasurementsPerDay
	} else {
		counter = "anon-measurements-" + dayUTC(now)
		limit = s.deps.Settings.AnonMeasurementsPerDay
	}
	ok, err := s.counted(ctx, counter, limit, func(tx Tx) error {
		return tx.Set(path, doc)
	})
	if err != nil {
		return err
	}
	if !ok {
		return &apiError{
			Status:  http.StatusTooManyRequests,
			Code:    "rate_limited",
			Message: "Too many measurements shared today; they'll be shared tomorrow.",
			Extra:   map[string]any{"retry_after_s": secondsToMidnight(now)},
		}
	}
	writeJSON(w, http.StatusCreated, map[string]any{"id": rideID})
	return nil
}

func (s *server) startPosteriorUpload(w http.ResponseWriter, r *http.Request) error {
	deviceHash, err := s.requireDevice(r)
	if err != nil {
		return err
	}
	uid, _, err := s.optionalAccountUser(r)
	if err != nil {
		return err
	}
	rideID := r.PathValue("ride_id")
	path, err := measurementPath(rideID, deviceHash)
	if err != nil {
		return err
	}
	raw, err := readBodyLimited(r, maxPosteriorMetaBody)
	if err != nil {
		return err
	}
	var req posteriorStartReq
	if err := decodeStrict(raw, &req); err != nil {
		return err
	}
	size, contentType, err := req.parse()
	if err != nil {
		return err
	}
	if size > s.deps.Settings.MaxPosteriorBytes {
		return &apiError{
			Status:  http.StatusRequestEntityTooLarge,
			Code:    "too_large",
			Message: fmt.Sprintf("The sufficient-stats blob is too large (over %d MB).", s.deps.Settings.MaxPosteriorBytes/1_000_000),
		}
	}
	ctx := r.Context()
	now := s.deps.now()
	var counter string
	var limit int
	if uid != "" {
		counter = fmt.Sprintf("user-posteriors-%s-%s", uid, dayUTC(now))
		limit = s.deps.Settings.UserPosteriorsPerDay
	} else {
		counter = "anon-posteriors-" + dayUTC(now)
		limit = s.deps.Settings.AnonPosteriorsPerDay
	}

	var (
		blob      string
		notFound  bool
		delPend   bool
		rateLimit bool
	)
	err = s.deps.Docs.RunTransaction(ctx, func(ctx context.Context, tx Tx) error {
		blob, notFound, delPend, rateLimit = "", false, false, false

		existing, err := tx.Get(ctx, path)
		if err != nil {
			return err
		}
		if existing == nil {
			notFound = true
			return nil
		}
		if existing["deletion_requested_at"] != nil {
			delPend = true
			return nil
		}

		pendingBytes, hasPendingBytes := asInt64(existing["pending_posterior_bytes"])
		pendingBlob := asString(existing["pending_posterior_blob"])
		reuse := pendingBlob != "" && hasPendingBytes && pendingBytes == size &&
			asString(existing["pending_posterior_content_type"]) == contentType
		if reuse {
			blob = pendingBlob
			if uid != "" && existing["uid"] == nil {
				updated := cloneMap(existing)
				updated["uid"] = uid
				return tx.Set(path, updated)
			}
			return nil
		}

		c, err := tx.Get(ctx, "counters/"+counter)
		if err != nil {
			return err
		}
		var n int64
		if c != nil {
			n, _ = asInt64(c["count"])
		}
		if int(n) >= limit {
			rateLimit = true
			return nil
		}

		blob = fmt.Sprintf("measurements/%s-%s-%s.psf1.gz", rideID, deviceHash[:16], randomHex(4))
		updated := cloneMap(existing)
		updated["pending_posterior_blob"] = blob
		updated["pending_posterior_bytes"] = size
		updated["pending_posterior_content_type"] = contentType
		if uid != "" && updated["uid"] == nil {
			updated["uid"] = uid
		}
		if err := tx.Set(path, updated); err != nil {
			return err
		}
		return tx.Set("counters/"+counter, map[string]any{"count": n + 1})
	})
	if err != nil {
		return err
	}
	if notFound {
		return errNotFound("Upload the ride's measurements before its sufficient stats.")
	}
	if delPend {
		return &apiError{
			Status:  http.StatusConflict,
			Code:    "deletion_pending",
			Message: "These measurements are waiting to be deleted, so sufficient stats can't be attached.",
		}
	}
	if rateLimit {
		return &apiError{
			Status:  http.StatusTooManyRequests,
			Code:    "rate_limited",
			Message: "Too many sufficient-stats uploads today; it will be retried tomorrow.",
			Extra:   map[string]any{"retry_after_s": secondsToMidnight(now)},
		}
	}
	headers := map[string]string{
		"Content-Type":                contentType,
		"x-goog-content-length-range": fmt.Sprintf("%d,%d", size, size),
		"x-goog-if-generation-match":  "0",
	}
	signedURL, err := s.deps.Blobs.SignedPutURL(ctx, blob, headers, URLLifetime)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"blob":           blob,
		"expires_unix_s": now.Add(URLLifetime).Unix(),
		"url":            signedURL,
		"method":         "PUT",
		"headers":        headers,
	})
	return nil
}

func (s *server) completePosteriorUpload(w http.ResponseWriter, r *http.Request) error {
	deviceHash, err := s.requireDevice(r)
	if err != nil {
		return err
	}
	if _, _, err := s.optionalAccountUser(r); err != nil {
		return err
	}
	rideID := r.PathValue("ride_id")
	path, err := measurementPath(rideID, deviceHash)
	if err != nil {
		return err
	}
	raw, err := readBodyLimited(r, maxPosteriorMetaBody)
	if err != nil {
		return err
	}
	var req posteriorCompleteReq
	if err := decodeStrict(raw, &req); err != nil {
		return err
	}
	blob, err := req.parse()
	if err != nil {
		return err
	}
	ctx := r.Context()
	existing, err := s.deps.Docs.Get(ctx, path)
	if err != nil {
		return err
	}
	if existing == nil {
		return errNotFound("There's no such measurement.")
	}
	if existing["deletion_requested_at"] != nil {
		return &apiError{
			Status:  http.StatusConflict,
			Code:    "deletion_pending",
			Message: "These measurements are waiting to be deleted, so sufficient stats can't be attached.",
		}
	}
	uri := fmt.Sprintf("gs://%s/%s", s.deps.Settings.RecordingsBucket, blob)
	if asString(existing["posterior_blob"]) == uri {
		writeJSON(w, http.StatusOK, map[string]any{
			"posterior_blob":  uri,
			"posterior_bytes": existing["posterior_bytes"],
		})
		return nil
	}
	if asString(existing["pending_posterior_blob"]) != blob {
		return errNotFound("There's no pending sufficient-stats upload for that blob.")
	}
	expected, okExp := asInt64(existing["pending_posterior_bytes"])
	sizes, err := s.deps.Blobs.Sizes(ctx, blob)
	if err != nil {
		return err
	}
	actual, exists := sizes[blob]
	if !okExp || !exists || actual != expected {
		return &apiError{
			Status:  http.StatusConflict,
			Code:    "incomplete",
			Message: "The sufficient-stats blob hasn't arrived (or arrived at the wrong size).",
		}
	}
	if err := s.deps.Docs.Update(ctx, path, map[string]any{
		"posterior_blob":                 uri,
		"posterior_bytes":                expected,
		"pending_posterior_blob":         nil,
		"pending_posterior_bytes":        nil,
		"pending_posterior_content_type": nil,
	}); err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"posterior_blob":  uri,
		"posterior_bytes": expected,
	})
	return nil
}

func (s *server) myMeasurements(ctx context.Context, deviceHash, uid string, selectFields []string) (map[string]map[string]any, error) {
	found := make(map[string]map[string]any)
	if deviceHash != "" {
		entries, err := s.deps.Docs.Query(ctx, "measurements", "device_hash", deviceHash, selectFields)
		if err != nil {
			return nil, err
		}
		for _, e := range entries {
			found[e.ID] = e.Data
		}
	}
	if uid != "" {
		entries, err := s.deps.Docs.Query(ctx, "measurements", "uid", uid, selectFields)
		if err != nil {
			return nil, err
		}
		for _, e := range entries {
			found[e.ID] = e.Data
		}
	}
	return found, nil
}

func formatMeasurement(rawDoc map[string]any, summary bool) map[string]any {
	recordingID := asString(rawDoc["ride_id"])
	rideID := opaqueRideID(recordingID, asString(rawDoc["device_hash"]))
	if summary {
		return map[string]any{
			"id":                 recordingID,
			"ride_id":            rideID,
			"started_unix_s":     rawDoc["started_unix_s"],
			"ended_unix_s":       rawDoc["ended_unix_s"],
			"train":              rawDoc["train"],
			"direction":          rawDoc["direction"],
			"station_confidence": rawDoc["station_confidence"],
			"route":              computeRoute(rawDoc["stops"]),
			"linked":             rawDoc["uid"] != nil,
			"shared_at_unix_s":   unixTime(rawDoc["shared_at"]),
			"deletion_requested": rawDoc["deletion_requested_at"] != nil,
		}
	}
	d := cloneMap(rawDoc)
	delete(d, "device_hash")
	delete(d, "pending_posterior_blob")
	delete(d, "pending_posterior_bytes")
	delete(d, "pending_posterior_content_type")
	linked := d["uid"] != nil
	delete(d, "uid")
	shared := d["shared_at"]
	delete(d, "shared_at")
	deletionRequested := d["deletion_requested_at"] != nil
	delete(d, "deletion_requested_at")
	d["id"] = recordingID
	d["ride_id"] = rideID
	d["linked"] = linked
	d["shared_at_unix_s"] = unixTime(shared)
	d["deletion_requested"] = deletionRequested
	if d["stops"] == nil {
		d["stops"] = []any{}
	}
	return d
}

func sortMeasurementsDesc(list []map[string]any) {
	sort.Slice(list, func(i, j int) bool {
		si, _ := asFloat64(list[i]["started_unix_s"])
		sj, _ := asFloat64(list[j]["started_unix_s"])
		if si != sj {
			return si > sj
		}
		return asString(list[i]["id"]) > asString(list[j]["id"])
	})
}

func (s *server) listMeasurements(w http.ResponseWriter, r *http.Request) error {
	deviceHash, uid, _, err := s.requireDeviceOrAccount(r)
	if err != nil {
		return err
	}
	summary := parseBoolQuery(r, "summary")
	var fields []string
	if summary {
		fields = measurementSummaryFields
	}
	found, err := s.myMeasurements(r.Context(), deviceHash, uid, fields)
	if err != nil {
		return err
	}
	out := make([]map[string]any, 0, len(found))
	for _, doc := range found {
		out = append(out, formatMeasurement(doc, summary))
	}
	sortMeasurementsDesc(out)
	writeJSON(w, http.StatusOK, map[string]any{"measurements": out})
	return nil
}

func (s *server) askMeasurementDeletion(w http.ResponseWriter, r *http.Request) error {
	deviceHash, uid, _, err := s.requireDeviceOrAccount(r)
	if err != nil {
		return err
	}
	rideIDFilter := r.URL.Query().Get("ride_id")
	found, err := s.myMeasurements(r.Context(), deviceHash, uid, []string{"ride_id", "deletion_requested_at"})
	if err != nil {
		return err
	}
	var ids []string
	for id, doc := range found {
		if rideIDFilter != "" && asString(doc["ride_id"]) != rideIDFilter {
			continue
		}
		if doc["deletion_requested_at"] == nil {
			ids = append(ids, id)
		}
	}
	if err := s.requestDeletion(r.Context(), nil, ids, "requested", uid, deviceHash); err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, map[string]any{"requested": len(ids)})
	return nil
}

// ------------------------------------------------------------------ uploads

func (s *server) uploadResponse(ctx context.Context, uploadID string, files []map[string]any, now time.Time) (map[string]any, error) {
	out := make([]map[string]any, 0, len(files))
	for _, f := range files {
		name := asString(f["name"])
		size, _ := asInt64(f["size"])
		ct := asString(f["content_type"])
		headers := map[string]string{
			"Content-Type":                ct,
			"x-goog-content-length-range": fmt.Sprintf("%d,%d", size, size),
			"x-goog-if-generation-match":  "0",
		}
		signedURL, err := s.deps.Blobs.SignedPutURL(ctx, fmt.Sprintf("raw/%s/%s", uploadID, name), headers, URLLifetime)
		if err != nil {
			return nil, err
		}
		out = append(out, map[string]any{
			"name":    name,
			"url":     signedURL,
			"method":  "PUT",
			"headers": headers,
		})
	}
	return map[string]any{
		"upload_id":      uploadID,
		"expires_unix_s": now.Add(URLLifetime).Unix(),
		"files":          out,
	}, nil
}

func extractFileMaps(v any) []map[string]any {
	switch list := v.(type) {
	case []map[string]any:
		return list
	case []any:
		out := make([]map[string]any, 0, len(list))
		for _, item := range list {
			if m, ok := item.(map[string]any); ok {
				out = append(out, m)
			}
		}
		return out
	default:
		return nil
	}
}

func fileKey(files []map[string]any) string {
	parts := make([]string, 0, len(files))
	for _, f := range files {
		size, _ := asInt64(f["size"])
		parts = append(parts, fmt.Sprintf("%s\x00%d\x00%s", asString(f["name"]), size, asString(f["content_type"])))
	}
	sort.Strings(parts)
	return strings.Join(parts, "\n")
}

func (s *server) startUpload(w http.ResponseWriter, r *http.Request) error {
	deviceHash, err := s.requireDevice(r)
	if err != nil {
		return err
	}
	uid, _, err := s.optionalAccountUser(r)
	if err != nil {
		return err
	}
	raw, err := readBodyLimited(r, maxUploadBody)
	if err != nil {
		return err
	}
	var req uploadStartReq
	if err := decodeStrict(raw, &req); err != nil {
		return err
	}
	recordingID, files, total, overflow, err := req.parse()
	if err != nil {
		return err
	}
	if overflow || total > s.deps.Settings.MaxUploadBytes {
		return &apiError{
			Status:  http.StatusRequestEntityTooLarge,
			Code:    "too_large",
			Message: fmt.Sprintf("This recording is too large to upload (over %d MB).", s.deps.Settings.MaxUploadBytes/1_000_000),
		}
	}

	ctx := r.Context()
	now := s.deps.now()
	wantKey := fileKey(files)

	// Reuse an unfinished attempt at the same upload from this device (uncounted).
	existing, err := s.deps.Docs.Query(ctx, "uploads", "device_hash", deviceHash, nil)
	if err != nil {
		return err
	}
	for _, e := range existing {
		u := e.Data
		uFiles := extractFileMaps(u["files"])
		if asString(u["recording_id"]) == recordingID &&
			asString(u["status"]) == "pending" &&
			u["deletion_requested_at"] == nil &&
			fileKey(uFiles) == wantKey &&
			(uid == "" || u["uid"] == nil || asString(u["uid"]) == uid) {
			if uid != "" && u["uid"] == nil {
				if err := s.deps.Docs.Update(ctx, "uploads/"+e.ID, map[string]any{"uid": uid}); err != nil {
					return err
				}
			}
			resp, err := s.uploadResponse(ctx, e.ID, uFiles, now)
			if err != nil {
				return err
			}
			writeJSON(w, http.StatusOK, resp)
			return nil
		}
	}

	uploadID := fmt.Sprintf("%s-%s", recordingID, randomHex(4))
	var uidVal any
	if uid != "" {
		uidVal = uid
	}
	filesAny := make([]any, len(files))
	for i, f := range files {
		filesAny[i] = f
	}
	doc := map[string]any{
		"recording_id":          recordingID,
		"uid":                   uidVal,
		"device_hash":           deviceHash,
		"files":                 filesAny,
		"total_bytes":           total,
		"status":                "pending",
		"created_at":            now,
		"completed_at":          nil,
		"deletion_requested_at": nil,
	}

	var counter string
	var limit int
	if uid != "" {
		counter = fmt.Sprintf("user-uploads-%s-%s", uid, dayUTC(now))
		limit = s.deps.Settings.UserUploadsPerDay
	} else {
		counter = "anon-uploads-" + dayUTC(now)
		limit = s.deps.Settings.AnonUploadsPerDay
	}
	ok, err := s.counted(ctx, counter, limit, func(tx Tx) error {
		return tx.Set("uploads/"+uploadID, doc)
	})
	if err != nil {
		return err
	}
	if !ok {
		return &apiError{
			Status:  http.StatusTooManyRequests,
			Code:    "rate_limited",
			Message: "Upload limit reached for today; it will be retried tomorrow.",
			Extra:   map[string]any{"retry_after_s": secondsToMidnight(now)},
		}
	}
	resp, err := s.uploadResponse(ctx, uploadID, files, now)
	if err != nil {
		return err
	}
	writeJSON(w, http.StatusCreated, resp)
	return nil
}

func ownsDoc(doc map[string]any, deviceHash, uid string) bool {
	if deviceHash != "" && asString(doc["device_hash"]) == deviceHash {
		return true
	}
	if uid != "" && asString(doc["uid"]) == uid {
		return true
	}
	return false
}

func (s *server) ownedUpload(ctx context.Context, uploadID, deviceHash, uid string) (map[string]any, error) {
	if !uploadIDRe.MatchString(uploadID) {
		return nil, errNotFound("")
	}
	u, err := s.deps.Docs.Get(ctx, "uploads/"+uploadID)
	if err != nil {
		return nil, err
	}
	if u == nil || !ownsDoc(u, deviceHash, uid) {
		return nil, errNotFound("")
	}
	return u, nil
}

func (s *server) completeUpload(w http.ResponseWriter, r *http.Request) error {
	deviceHash, uid, _, err := s.requireDeviceOrAccount(r)
	if err != nil {
		return err
	}
	uploadID := r.PathValue("upload_id")
	ctx := r.Context()
	u, err := s.ownedUpload(ctx, uploadID, deviceHash, uid)
	if err != nil {
		return err
	}
	if asString(u["status"]) == "complete" {
		writeJSON(w, http.StatusOK, map[string]any{"status": "complete"})
		return nil
	}
	prefix := fmt.Sprintf("raw/%s/", uploadID)
	sizes, err := s.deps.Blobs.Sizes(ctx, prefix)
	if err != nil {
		return err
	}
	missing := make([]string, 0)
	for _, f := range extractFileMaps(u["files"]) {
		name := asString(f["name"])
		wantSize, _ := asInt64(f["size"])
		gotSize, ok := sizes[prefix+name]
		if !ok || gotSize != wantSize {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		return &apiError{
			Status:  http.StatusConflict,
			Code:    "incomplete",
			Message: "Some files haven't arrived (or arrived at the wrong size).",
			Extra:   map[string]any{"missing": missing},
		}
	}
	if err := s.deps.Docs.Update(ctx, "uploads/"+uploadID, map[string]any{
		"status":       "complete",
		"completed_at": s.deps.now(),
	}); err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, map[string]any{"status": "complete"})
	return nil
}

func formatUpload(uploadID string, u map[string]any) map[string]any {
	recordingID := asString(u["recording_id"])
	return map[string]any{
		"upload_id":          uploadID,
		"recording_id":       recordingID,
		"ride_id":            opaqueRideID(recordingID, asString(u["device_hash"])),
		"status":             asString(u["status"]),
		"linked":             u["uid"] != nil,
		"created_unix_s":     unixTime(u["created_at"]),
		"deletion_requested": u["deletion_requested_at"] != nil,
	}
}

func sortUploadsDesc(list []map[string]any) {
	sort.Slice(list, func(i, j int) bool {
		ci, _ := asFloat64(list[i]["created_unix_s"])
		cj, _ := asFloat64(list[j]["created_unix_s"])
		if ci != cj {
			return ci > cj
		}
		return asString(list[i]["upload_id"]) > asString(list[j]["upload_id"])
	})
}

func (s *server) myUploads(ctx context.Context, deviceHash, uid string, selectFields []string) (map[string]map[string]any, error) {
	found := make(map[string]map[string]any)
	if deviceHash != "" {
		entries, err := s.deps.Docs.Query(ctx, "uploads", "device_hash", deviceHash, selectFields)
		if err != nil {
			return nil, err
		}
		for _, e := range entries {
			found[e.ID] = e.Data
		}
	}
	if uid != "" {
		entries, err := s.deps.Docs.Query(ctx, "uploads", "uid", uid, selectFields)
		if err != nil {
			return nil, err
		}
		for _, e := range entries {
			found[e.ID] = e.Data
		}
	}
	return found, nil
}

func (s *server) listUploads(w http.ResponseWriter, r *http.Request) error {
	deviceHash, uid, _, err := s.requireDeviceOrAccount(r)
	if err != nil {
		return err
	}
	found, err := s.myUploads(r.Context(), deviceHash, uid, uploadListFields)
	if err != nil {
		return err
	}
	out := make([]map[string]any, 0, len(found))
	for id, u := range found {
		out = append(out, formatUpload(id, u))
	}
	sortUploadsDesc(out)
	writeJSON(w, http.StatusOK, map[string]any{"uploads": out})
	return nil
}

func (s *server) askUploadDeletion(w http.ResponseWriter, r *http.Request) error {
	deviceHash, uid, _, err := s.requireDeviceOrAccount(r)
	if err != nil {
		return err
	}
	recFilter := r.URL.Query().Get("recording_id")
	found, err := s.myUploads(r.Context(), deviceHash, uid, []string{"recording_id", "deletion_requested_at"})
	if err != nil {
		return err
	}
	var ids []string
	for id, u := range found {
		if recFilter != "" && asString(u["recording_id"]) != recFilter {
			continue
		}
		if u["deletion_requested_at"] == nil {
			ids = append(ids, id)
		}
	}
	if err := s.requestDeletion(r.Context(), ids, nil, "requested", uid, deviceHash); err != nil {
		return err
	}
	writeJSON(w, http.StatusOK, map[string]any{"requested": len(ids)})
	return nil
}

func unmarkedIDs(entries []DocEntry) []string {
	var ids []string
	for _, e := range entries {
		if e.Data["deletion_requested_at"] == nil {
			ids = append(ids, e.ID)
		}
	}
	return ids
}

func (s *server) requestDeletion(ctx context.Context, uploadIDs, measurementIDs []string, reason, uid, deviceHash string) error {
	if len(uploadIDs) == 0 && len(measurementIDs) == 0 {
		return nil
	}
	now := s.deps.now()
	uSorted := append([]string(nil), uploadIDs...)
	mSorted := append([]string(nil), measurementIDs...)
	sort.Strings(uSorted)
	sort.Strings(mSorted)
	if uSorted == nil {
		uSorted = []string{}
	}
	if mSorted == nil {
		mSorted = []string{}
	}
	var uidVal, devVal any
	if uid != "" {
		uidVal = uid
	}
	if deviceHash != "" {
		devVal = deviceHash
	}
	if _, err := s.deps.Docs.Add(ctx, "deletion_requests", map[string]any{
		"requested_at":    now,
		"reason":          reason,
		"uid":             uidVal,
		"device_hash":     devVal,
		"upload_ids":      uSorted,
		"measurement_ids": mSorted,
		"done_at":         nil,
	}); err != nil {
		return err
	}
	for _, id := range uSorted {
		if err := s.deps.Docs.Update(ctx, "uploads/"+id, map[string]any{"deletion_requested_at": now}); err != nil {
			return err
		}
	}
	for _, id := range mSorted {
		if err := s.deps.Docs.Update(ctx, "measurements/"+id, map[string]any{"deletion_requested_at": now}); err != nil {
			return err
		}
	}
	log.Printf("deletion request (%s) for %d uploads, %d measurements", reason, len(uSorted), len(mSorted))
	return nil
}

// ------------------------------------------------------------------ rides & admin

func formatAdminRides(rawMeasurements, rawUploads []DocEntry, emails map[string]any, summary bool) map[string]any {
	measurements := make([]map[string]any, 0, len(rawMeasurements))
	for _, e := range rawMeasurements {
		d := formatMeasurement(e.Data, summary)
		uid := e.Data["uid"]
		var email any
		if uidStr := asString(uid); uidStr != "" {
			email = emails[uidStr]
		}
		d["uid"] = uid
		d["email"] = email
		d["device_id"] = deviceIDOf(asString(e.Data["device_hash"]))
		measurements = append(measurements, d)
	}
	sortMeasurementsDesc(measurements)

	uploads := make([]map[string]any, 0, len(rawUploads))
	for _, e := range rawUploads {
		u := formatUpload(e.ID, e.Data)
		uid := e.Data["uid"]
		var email any
		if uidStr := asString(uid); uidStr != "" {
			email = emails[uidStr]
		}
		u["uid"] = uid
		u["email"] = email
		u["device_id"] = deviceIDOf(asString(e.Data["device_hash"]))
		uploads = append(uploads, u)
	}
	sortUploadsDesc(uploads)

	return map[string]any{
		"measurements": measurements,
		"uploads":      uploads,
	}
}

func (s *server) getRide(w http.ResponseWriter, r *http.Request) error {
	deviceHash, uid, user, err := s.requireDeviceOrAccount(r)
	if err != nil {
		return err
	}
	rideID := r.PathValue("ride_id")
	match := opaqueRideIDRe.FindStringSubmatch(rideID)
	if match == nil {
		return errRideNotFound()
	}
	recordingID, devID := match[1], match[2]
	isAdmin := RoleOf(user) == "admin"

	ctx := r.Context()
	var (
		doc        map[string]any
		allUploads []DocEntry
		mErr, uErr error
		wg         sync.WaitGroup
	)
	wg.Add(2)
	go func() {
		defer wg.Done()
		doc, mErr = s.deps.Docs.Get(ctx, fmt.Sprintf("measurements/%s-%s", recordingID, devID))
	}()
	go func() {
		defer wg.Done()
		allUploads, uErr = s.deps.Docs.Query(ctx, "uploads", "recording_id", recordingID, uploadListFields)
	}()
	wg.Wait()
	if mErr != nil {
		return mErr
	}
	if uErr != nil {
		return uErr
	}

	rawMeasurements := make([]DocEntry, 0, 1)
	if doc != nil && (isAdmin || ownsDoc(doc, deviceHash, uid)) {
		rawMeasurements = append(rawMeasurements, DocEntry{ID: recordingID + "-" + devID, Data: doc})
	}
	rawUploads := make([]DocEntry, 0)
	for _, e := range allUploads {
		dh := asString(e.Data["device_hash"])
		if len(dh) >= 16 && dh[:16] == devID && (isAdmin || ownsDoc(e.Data, deviceHash, uid)) {
			rawUploads = append(rawUploads, e)
		}
	}

	if len(rawMeasurements) == 0 && len(rawUploads) == 0 {
		return errRideNotFound()
	}

	if isAdmin {
		uids := make(map[string]struct{})
		for _, e := range rawMeasurements {
			if u := asString(e.Data["uid"]); u != "" {
				uids[u] = struct{}{}
			}
		}
		for _, e := range rawUploads {
			if u := asString(e.Data["uid"]); u != "" {
				uids[u] = struct{}{}
			}
		}
		emails := make(map[string]any, len(uids))
		for ownerUID := range uids {
			owner, err := s.deps.Docs.Get(ctx, "users/"+ownerUID)
			if err != nil {
				return err
			}
			if owner != nil {
				emails[ownerUID] = owner["email"]
			}
		}
		writeJSON(w, http.StatusOK, formatAdminRides(rawMeasurements, rawUploads, emails, false))
		return nil
	}

	measurements := make([]map[string]any, 0, len(rawMeasurements))
	for _, e := range rawMeasurements {
		measurements = append(measurements, formatMeasurement(e.Data, false))
	}
	uploads := make([]map[string]any, 0, len(rawUploads))
	for _, e := range rawUploads {
		uploads = append(uploads, formatUpload(e.ID, e.Data))
	}
	sortUploadsDesc(uploads)
	writeJSON(w, http.StatusOK, map[string]any{
		"measurements": measurements,
		"uploads":      uploads,
	})
	return nil
}

func (s *server) adminListRides(w http.ResponseWriter, r *http.Request) error {
	if _, err := s.requireAdmin(r); err != nil {
		return err
	}
	summary := parseBoolQuery(r, "summary")
	var mFields []string
	if summary {
		mFields = measurementSummaryFields
	}
	ctx := r.Context()
	var (
		rawUsers         []DocEntry
		rawMeasurements  []DocEntry
		rawUploads       []DocEntry
		uErr, mErr, pErr error
		wg               sync.WaitGroup
	)
	wg.Add(3)
	go func() {
		defer wg.Done()
		rawUsers, uErr = s.deps.Docs.Query(ctx, "users", "", nil, []string{"email"})
	}()
	go func() {
		defer wg.Done()
		rawMeasurements, mErr = s.deps.Docs.Query(ctx, "measurements", "", nil, mFields)
	}()
	go func() {
		defer wg.Done()
		rawUploads, pErr = s.deps.Docs.Query(ctx, "uploads", "", nil, uploadListFields)
	}()
	wg.Wait()
	if uErr != nil {
		return uErr
	}
	if mErr != nil {
		return mErr
	}
	if pErr != nil {
		return pErr
	}
	emails := make(map[string]any, len(rawUsers))
	for _, u := range rawUsers {
		emails[u.ID] = u.Data["email"]
	}
	writeJSON(w, http.StatusOK, formatAdminRides(rawMeasurements, rawUploads, emails, summary))
	return nil
}

// ParsePort returns the listen port from env or default 8080.
func ParsePort(envPort string) int {
	if envPort != "" {
		if p, err := strconv.Atoi(envPort); err == nil && p > 0 {
			return p
		}
	}
	return 8080
}
