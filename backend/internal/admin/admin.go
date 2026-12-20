package admin

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
	"time"

	"cloud.google.com/go/storage"
	"github.com/marcia-pedals/train-fusion/backend/internal/api"
	"google.golang.org/api/iterator"
)

const (
	DueWithin = 30 * 24 * time.Hour
	RawPrefix = "raw/"
	LblPrefix = "labels/"
	HiddenObj = LblPrefix + "HIDDEN"
	Confirm   = "delete"
)

// Bucket abstracts the GCS operations needed by the admin CLI.
type Bucket interface {
	Sizes(ctx context.Context, prefix string) (map[string]int64, error)
	Read(ctx context.Context, name string) (data []byte, generation int64, ok bool, err error)
	Write(ctx context.Context, name string, data []byte, generation int64) error
	Delete(ctx context.Context, name string) error
}

// GCSBucket is the real Google Cloud Storage Bucket adapter.
type GCSBucket struct {
	Handle *storage.BucketHandle
}

func (b *GCSBucket) Sizes(ctx context.Context, prefix string) (map[string]int64, error) {
	it := b.Handle.Objects(ctx, &storage.Query{Prefix: prefix})
	out := make(map[string]int64)
	for {
		attrs, err := it.Next()
		if errors.Is(err, iterator.Done) {
			break
		}
		if err != nil {
			return nil, err
		}
		out[attrs.Name] = attrs.Size
	}
	return out, nil
}

func (b *GCSBucket) Read(ctx context.Context, name string) ([]byte, int64, bool, error) {
	obj := b.Handle.Object(name)
	attrs, err := obj.Attrs(ctx)
	if err != nil {
		if errors.Is(err, storage.ErrObjectNotExist) {
			return nil, 0, false, nil
		}
		return nil, 0, false, err
	}
	r, err := obj.If(storage.Conditions{GenerationMatch: attrs.Generation}).NewReader(ctx)
	if err != nil {
		return nil, 0, false, err
	}
	defer r.Close()
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, 0, false, err
	}
	return data, attrs.Generation, true, nil
}

func (b *GCSBucket) Write(ctx context.Context, name string, data []byte, generation int64) error {
	w := b.Handle.Object(name).If(storage.Conditions{GenerationMatch: generation}).NewWriter(ctx)
	if _, err := w.Write(data); err != nil {
		_ = w.Close()
		return err
	}
	return w.Close()
}

func (b *GCSBucket) Delete(ctx context.Context, name string) error {
	err := b.Handle.Object(name).Delete(ctx)
	if errors.Is(err, storage.ErrObjectNotExist) {
		return nil
	}
	return err
}

// ------------------------------------------------------------------ plan

type Group struct {
	Who          string
	Requests     []api.DocEntry
	Measurements map[string]map[string]any
	Reshared     int
	Uploads      map[string]map[string]any
}

type WaitingRequest struct {
	ID          string
	UsableUntil time.Time
}

type Plan struct {
	Groups  []*Group
	Waiting []WaitingRequest
}

func (p *Plan) Requests() []api.DocEntry {
	var out []api.DocEntry
	for _, g := range p.Groups {
		out = append(out, g.Requests...)
	}
	return out
}

func (p *Plan) Empty() bool {
	return len(p.Groups) == 0
}

func stringSlice(v any) []string {
	switch x := v.(type) {
	case []string:
		return x
	case []any:
		out := make([]string, 0, len(x))
		for _, item := range x {
			if s, ok := item.(string); ok {
				out = append(out, s)
			}
		}
		return out
	default:
		return nil
	}
}

func timeVal(v any) (time.Time, bool) {
	if t, ok := v.(time.Time); ok {
		return t, true
	}
	return time.Time{}, false
}

func floatVal(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	default:
		return 0, false
	}
}

func strVal(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

func boolVal(v any) bool {
	if b, ok := v.(bool); ok {
		return b
	}
	return false
}

func who(ctx context.Context, d api.Docs, r map[string]any) (string, string, error) {
	if uid := strVal(r["uid"]); uid != "" {
		user, err := d.Get(ctx, "users/"+uid)
		if err != nil {
			return "", "", err
		}
		var about string
		if user == nil || user["deleted_at"] != nil {
			about = "account deleted"
		} else {
			about = strVal(user["email"])
			if about == "" {
				about = "no email"
			}
			if boolVal(user["blocked"]) {
				about += ", blocked"
			}
		}
		return "account:" + uid, fmt.Sprintf("account %s (%s)", uid, about), nil
	}
	dev := strVal(r["device_hash"])
	if dev == "" {
		dev = "?"
	}
	short := dev
	if len(short) > 12 {
		short = short[:12]
	}
	return "device:" + dev, fmt.Sprintf("device %s…", short), nil
}

func BuildPlan(ctx context.Context, d api.Docs, now time.Time) (*Plan, error) {
	entries, err := d.Query(ctx, "deletion_requests", "", nil, nil)
	if err != nil {
		return nil, err
	}
	sort.Slice(entries, func(i, j int) bool {
		ti, _ := timeVal(entries[i].Data["requested_at"])
		tj, _ := timeVal(entries[j].Data["requested_at"])
		return ti.Before(tj)
	})

	groupMap := make(map[string]*Group)
	var groupOrder []string
	var waiting []WaitingRequest

	for _, e := range entries {
		r := e.Data
		if r["done_at"] != nil {
			continue
		}
		reqAt, _ := timeVal(r["requested_at"])
		usableUntil := reqAt.Add(api.URLLifetime)
		uploadIDs := stringSlice(r["upload_ids"])
		measurementIDs := stringSlice(r["measurement_ids"])
		if (len(uploadIDs) > 0 || len(measurementIDs) > 0) && usableUntil.After(now) {
			waiting = append(waiting, WaitingRequest{ID: e.ID, UsableUntil: usableUntil})
			continue
		}
		key, line, err := who(ctx, d, r)
		if err != nil {
			return nil, err
		}
		g, ok := groupMap[key]
		if !ok {
			g = &Group{
				Who:          line,
				Measurements: make(map[string]map[string]any),
				Uploads:      make(map[string]map[string]any),
			}
			groupMap[key] = g
			groupOrder = append(groupOrder, key)
		}
		g.Requests = append(g.Requests, e)
		for _, m := range measurementIDs {
			doc, err := d.Get(ctx, "measurements/"+m)
			if err != nil {
				return nil, err
			}
			if doc == nil {
				continue
			}
			if _, exists := g.Measurements[m]; exists {
				continue
			}
			if doc["deletion_requested_at"] == nil {
				g.Reshared++
			} else {
				g.Measurements[m] = doc
			}
		}
		for _, u := range uploadIDs {
			doc, err := d.Get(ctx, "uploads/"+u)
			if err != nil {
				return nil, err
			}
			if doc == nil {
				doc = map[string]any{}
			}
			g.Uploads[u] = doc
		}
	}

	groups := make([]*Group, 0, len(groupOrder))
	for _, k := range groupOrder {
		groups = append(groups, groupMap[k])
	}
	return &Plan{Groups: groups, Waiting: waiting}, nil
}

// ------------------------------------------------------------------ formatting

func dayUTC(t time.Time) string {
	return t.UTC().Format("2006-01-02")
}

func minutes(start, end any) string {
	s, okS := floatVal(start)
	e, okE := floatVal(end)
	if !okS || !okE {
		return "? min"
	}
	m := int(math.Round((e - s) / 60))
	if m < 0 {
		m = 0
	}
	return fmt.Sprintf("%d min", m)
}

func mb(n int64) string {
	if n >= 1_000_000 {
		return fmt.Sprintf("%.0f MB", float64(n)/1e6)
	}
	return fmt.Sprintf("%.1f MB", float64(n)/1e6)
}

func plural(n int, one string) string {
	if n == 1 {
		return fmt.Sprintf("%d %s", n, one)
	}
	return fmt.Sprintf("%d %ss", n, one)
}

func stopCount(v any) int {
	switch x := v.(type) {
	case []any:
		return len(x)
	case []map[string]any:
		return len(x)
	default:
		return 0
	}
}

func recordingLine(ctx context.Context, uploadID string, bucket Bucket) (string, error) {
	raw, err := bucket.Sizes(ctx, RawPrefix+uploadID+"/")
	if err != nil {
		return "", err
	}
	var parts []string
	if len(raw) > 0 {
		metaBytes, _, ok, err := bucket.Read(ctx, RawPrefix+uploadID+"/meta.json")
		if err != nil {
			return "", err
		}
		meta := map[string]any{}
		if ok {
			_ = json.Unmarshal(metaBytes, &meta)
		}
		var sum int64
		for _, sz := range raw {
			sum += sz
		}
		parts = append(parts, fmt.Sprintf("%s, %s", minutes(meta["started_unix_s"], meta["ended_unix_s"]), mb(sum)))
	} else {
		parts = append(parts, "nothing in the bucket")
	}
	labels, err := bucket.Sizes(ctx, LblPrefix+uploadID+"/")
	if err != nil {
		return "", err
	}
	if len(labels) > 0 {
		parts = append(parts, fmt.Sprintf("labels (%s)", plural(len(labels), "file")))
	}
	return fmt.Sprintf("    %s  %s", uploadID, strings.Join(parts, "; ")), nil
}

func waitingLine(p *Plan) string {
	var until time.Time
	for _, w := range p.Waiting {
		if w.UsableUntil.After(until) {
			until = w.UsableUntil
		}
	}
	return fmt.Sprintf("Not yet: %s whose upload URLs work until %s UTC; listed once they've expired.",
		plural(len(p.Waiting), "request"), until.UTC().Format("2006-01-02 15:04"))
}

func Show(ctx context.Context, p *Plan, bucket Bucket, now time.Time, out func(string)) error {
	reqs := p.Requests()
	var earliest time.Time
	for i, r := range reqs {
		t, _ := timeVal(r.Data["requested_at"])
		if i == 0 || t.Before(earliest) {
			earliest = t
		}
	}
	due := earliest.Add(DueWithin)
	overdue := ""
	if due.Before(now) {
		overdue = "  OVERDUE"
	}
	out(fmt.Sprintf("%s, first due %s%s\n", plural(len(reqs), "deletion request"), dayUTC(due), overdue))

	for _, g := range p.Groups {
		out(g.Who)
		if len(g.Measurements) > 0 || g.Reshared > 0 {
			kept := ""
			if g.Reshared > 0 {
				kept = fmt.Sprintf(" (%d shared again since: kept)", g.Reshared)
			}
			out(fmt.Sprintf("  Train Measurements: %d%s", len(g.Measurements), kept))
			mKeys := make([]string, 0, len(g.Measurements))
			for k := range g.Measurements {
				mKeys = append(mKeys, k)
			}
			sort.Strings(mKeys)
			for _, m := range mKeys {
				doc := g.Measurements[m]
				rid := strVal(doc["ride_id"])
				if rid == "" {
					rid = m
				}
				out(fmt.Sprintf("    %s  %s, %s",
					rid, minutes(doc["started_unix_s"], doc["ended_unix_s"]), plural(stopCount(doc["stops"]), "stop")))
			}
		}
		if len(g.Uploads) > 0 {
			out(fmt.Sprintf("  Full Recordings: %d", len(g.Uploads)))
			uKeys := make([]string, 0, len(g.Uploads))
			for k := range g.Uploads {
				uKeys = append(uKeys, k)
			}
			sort.Strings(uKeys)
			for _, u := range uKeys {
				line, err := recordingLine(ctx, u, bucket)
				if err != nil {
					return err
				}
				out(line)
			}
		}
		out("")
	}
	if len(p.Waiting) > 0 {
		out(waitingLine(p))
	}
	return nil
}

// ------------------------------------------------------------------ deleting

func blobName(value string) string {
	if value == "" {
		return ""
	}
	if strings.HasPrefix(value, "gs://") {
		_, rest, ok := strings.Cut(value[5:], "/")
		if !ok {
			return ""
		}
		return rest
	}
	return value
}

func deleteMeasurement(ctx context.Context, d api.Docs, bucket Bucket, measurementID string) error {
	doc, err := d.Get(ctx, "measurements/"+measurementID)
	if err != nil || doc == nil || doc["deletion_requested_at"] == nil {
		return err
	}
	// Every blob ever started for this measurement, not only the ones the document still
	// names: a retried or re-shared upload leaves earlier blobs that nothing points to.
	blobs, err := bucket.Sizes(ctx, "measurements/"+measurementID+"-")
	if err != nil {
		return err
	}
	for _, fieldName := range []string{"posterior_blob", "pending_posterior_blob"} {
		if blob := blobName(strVal(doc[fieldName])); blob != "" {
			blobs[blob] = 0
		}
	}
	for blob := range blobs {
		if err := bucket.Delete(ctx, blob); err != nil {
			return err
		}
	}
	return d.Delete(ctx, "measurements/"+measurementID)
}

func stripLines(ctx context.Context, bucket Bucket, name, uploadID string) error {
	data, gen, ok, err := bucket.Read(ctx, name)
	if err != nil || !ok {
		return err
	}
	text := string(data)
	// Preserve line endings identically to Python's splitlines(keepends=True).
	var lines []string
	for len(text) > 0 {
		idx := strings.IndexByte(text, '\n')
		if idx < 0 {
			lines = append(lines, text)
			break
		}
		lines = append(lines, text[:idx+1])
		text = text[idx+1:]
	}
	var kept []string
	changed := false
	for _, line := range lines {
		if strings.Contains(line, uploadID) {
			changed = true
			continue
		}
		kept = append(kept, line)
	}
	if changed {
		return bucket.Write(ctx, name, []byte(strings.Join(kept, "")), gen)
	}
	return nil
}

func deleteUpload(ctx context.Context, d api.Docs, bucket Bucket, uploadID string) error {
	for _, prefix := range []string{RawPrefix, LblPrefix} {
		sizes, err := bucket.Sizes(ctx, prefix+uploadID+"/")
		if err != nil {
			return err
		}
		for name := range sizes {
			if err := bucket.Delete(ctx, name); err != nil {
				return err
			}
		}
	}
	if err := stripLines(ctx, bucket, HiddenObj, uploadID); err != nil {
		return err
	}
	return d.Delete(ctx, "uploads/"+uploadID)
}

func CarryOut(ctx context.Context, p *Plan, d api.Docs, bucket Bucket, now time.Time, out func(string)) bool {
	failed := make(map[string]struct{})
	attempt := func(item string, fn func() error) {
		if err := fn(); err != nil {
			failed[item] = struct{}{}
			out(fmt.Sprintf("FAILED %s: %v", item, err))
		}
	}

	var measurements, recordings int
	for _, g := range p.Groups {
		for m := range g.Measurements {
			attempt(m, func() error { return deleteMeasurement(ctx, d, bucket, m) })
			if _, bad := failed[m]; !bad {
				measurements++
			}
		}
		for u := range g.Uploads {
			attempt(u, func() error { return deleteUpload(ctx, d, bucket, u) })
			if _, bad := failed[u]; !bad {
				recordings++
			}
		}
	}

	reqs := p.Requests()
	done := 0
	for _, r := range reqs {
		ok := true
		for _, m := range stringSlice(r.Data["measurement_ids"]) {
			if _, bad := failed[m]; bad {
				ok = false
				break
			}
		}
		if ok {
			for _, u := range stringSlice(r.Data["upload_ids"]) {
				if _, bad := failed[u]; bad {
					ok = false
					break
				}
			}
		}
		if ok {
			if err := d.Update(ctx, "deletion_requests/"+r.ID, map[string]any{"done_at": now}); err == nil {
				done++
			} else {
				failed[r.ID] = struct{}{}
				out(fmt.Sprintf("FAILED %s: %v", r.ID, err))
			}
		}
	}

	out(fmt.Sprintf("Deleted %s and %s; %d of %s done.",
		plural(measurements, "Train Measurement"), plural(recordings, "Full Recording"),
		done, plural(len(reqs), "request")))
	if recordings > 0 {
		out("The bucket keeps deleted objects for 7 days (soft delete).")
	}
	return len(failed) == 0
}

func Deletions(ctx context.Context, d api.Docs, bucket Bucket, now time.Time, ask func(string) (string, error), out func(string)) (bool, error) {
	p, err := BuildPlan(ctx, d, now)
	if err != nil {
		return false, err
	}
	if p.Empty() {
		out("Nothing to delete.")
		if len(p.Waiting) > 0 {
			out(waitingLine(p))
		}
		return true, nil
	}
	if err := Show(ctx, p, bucket, now, out); err != nil {
		return false, err
	}
	answer, err := ask(fmt.Sprintf(`Type "%s" to delete all of the above: `, Confirm))
	if err != nil {
		answer = ""
	}
	if strings.TrimSpace(answer) != Confirm {
		out("Nothing deleted.")
		return true, nil
	}
	return CarryOut(ctx, p, d, bucket, now, out), nil
}

// ------------------------------------------------------------------ block & set-role

func Block(ctx context.Context, d api.Docs, id api.Identity, uid string, now time.Time) error {
	if err := id.DisableUser(ctx, uid); err != nil {
		return err
	}
	path := "users/" + uid
	existing, err := d.Get(ctx, path)
	if err != nil {
		return err
	}
	if existing == nil {
		return d.Set(ctx, path, map[string]any{
			"created_at": now,
			"email":      nil,
			"blocked":    true,
			"role":       "member",
			"speed_unit": "mph",
		})
	}
	return d.Update(ctx, path, map[string]any{"blocked": true})
}

func SetRole(ctx context.Context, d api.Docs, target, role string) (string, error) {
	valid := false
	for _, r := range api.Roles {
		if r == role {
			valid = true
			break
		}
	}
	if !valid {
		return "", fmt.Errorf("unknown role %q; expected one of %s", role, strings.Join(api.Roles, ", "))
	}
	// By uid only, never by email: an email on a user record isn't proof of who the
	// account belongs to.
	uid := target
	user, err := d.Get(ctx, "users/"+uid)
	if err != nil {
		return "", err
	}
	if user == nil || user["deleted_at"] != nil {
		return "", fmt.Errorf("no registered account with uid %q", target)
	}
	if err := d.Update(ctx, "users/"+uid, map[string]any{"role": role}); err != nil {
		return "", err
	}
	return uid, nil
}
