package admin

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/marcia-pedals/train-fusion/backend/internal/api"
)

var (
	testNow         = time.Date(2030, 1, 10, 12, 0, 0, 0, time.UTC)
	testUpload      = "20300101T080000Z-3f9a0c1d"
	testOtherUpload = "20300102T080000Z-0badc0de"
)

type memObj struct {
	data []byte
	gen  int64
}

type memoryBucket struct {
	objects map[string]memObj
	gens    int64
}

func newMemoryBucket() *memoryBucket {
	return &memoryBucket{objects: make(map[string]memObj)}
}

func (b *memoryBucket) put(name string, data []byte) {
	b.gens++
	cp := make([]byte, len(data))
	copy(cp, data)
	b.objects[name] = memObj{data: cp, gen: b.gens}
}

func (b *memoryBucket) Sizes(_ context.Context, prefix string) (map[string]int64, error) {
	out := make(map[string]int64)
	for n, o := range b.objects {
		if strings.HasPrefix(n, prefix) {
			out[n] = int64(len(o.data))
		}
	}
	return out, nil
}

func (b *memoryBucket) Read(_ context.Context, name string) ([]byte, int64, bool, error) {
	o, ok := b.objects[name]
	if !ok {
		return nil, 0, false, nil
	}
	cp := make([]byte, len(o.data))
	copy(cp, o.data)
	return cp, o.gen, true, nil
}

func (b *memoryBucket) Write(_ context.Context, name string, data []byte, gen int64) error {
	o, ok := b.objects[name]
	if !ok || o.gen != gen {
		return fmt.Errorf("generation mismatch for %s", name)
	}
	b.put(name, data)
	return nil
}

func (b *memoryBucket) Delete(_ context.Context, name string) error {
	delete(b.objects, name)
	return nil
}

func setupAdminTest() (*api.MemoryDocs, *memoryBucket) {
	ctx := context.Background()
	d := api.NewMemoryDocs()
	bucket := newMemoryBucket()

	_ = d.Set(ctx, "users/u1", map[string]any{"email": "someone@example.com", "blocked": false})
	marked := testNow.Add(-48 * time.Hour)
	_ = d.Set(ctx, "measurements/m1", map[string]any{
		"ride_id":               "20300101T080000Z",
		"started_unix_s":        0.0,
		"ended_unix_s":          2460.0,
		"stops":                 []any{map[string]any{}, map[string]any{}, map[string]any{}},
		"posterior_blob":        "gs://train-fusion-recordings/measurements/m1-deadbeef.psf1.gz",
		"deletion_requested_at": marked,
	})
	_ = d.Set(ctx, "measurements/m2", map[string]any{
		"ride_id":               "20300102T080000Z",
		"started_unix_s":        0.0,
		"ended_unix_s":          nil,
		"stops":                 []any{},
		"deletion_requested_at": nil,
	})
	_ = d.Set(ctx, "uploads/"+testUpload, map[string]any{"total_bytes": 5, "deletion_requested_at": marked})
	_ = d.Set(ctx, "deletion_requests/r1", map[string]any{
		"requested_at":    marked,
		"reason":          "account_deleted",
		"uid":             "u1",
		"device_hash":     nil,
		"upload_ids":      []string{testUpload},
		"measurement_ids": []string{"m1", "m2"},
		"done_at":         nil,
	})
	_ = d.Set(ctx, "deletion_requests/r2", map[string]any{
		"requested_at":    testNow.Add(-time.Hour),
		"reason":          "requested",
		"uid":             nil,
		"device_hash":     strings.Repeat("ab", 32),
		"upload_ids":      []string{testOtherUpload},
		"measurement_ids": []string{},
		"done_at":         nil,
	})

	meta, _ := json.Marshal(map[string]any{"started_unix_s": 0, "ended_unix_s": 1800})
	bucket.put("raw/"+testUpload+"/meta.json", meta)
	bucket.put("raw/"+testUpload+"/audio_000.m4a", make([]byte, 2_000_000))
	bucket.put("labels/"+testUpload+"/stops.csv", []byte("a"))
	bucket.put("labels/HIDDEN", []byte("other-hidden\n"+testUpload+"  # junk\n"))
	bucket.put("measurements/m1-deadbeef.psf1.gz", []byte("gz"))
	bucket.put("measurements/m1-0ff1ce00.psf1.gz", []byte("orphaned by a retried upload"))
	bucket.put("measurements/m2-cafef00d.psf1.gz", []byte("kept"))
	return d, bucket
}

func TestDeletionsListingAndConfirmation(t *testing.T) {
	d, bucket := setupAdminTest()
	var lines []string
	ok, err := Deletions(context.Background(), d, bucket, testNow, func(string) (string, error) {
		return "yes", nil
	}, func(s string) {
		lines = append(lines, s)
	})
	if err != nil || !ok {
		t.Fatalf("unexpected err=%v ok=%v", err, ok)
	}
	text := strings.Join(lines, "\n")
	for _, want := range []string{
		"Nothing deleted.",
		"1 deletion request, first due 2030-02-07\n",
		"account u1 (someone@example.com)",
		"20300101T080000Z  41 min, 3 stops",
		"1 shared again since: kept",
		testUpload + "  30 min, 2 MB; labels (1 file)",
		"Not yet: 1 request whose upload URLs work until 2030-01-10 23:00 UTC",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("missing %q in:\n%s", want, text)
		}
	}
	if doc, _ := d.Get(context.Background(), "measurements/m1"); doc == nil {
		t.Fatalf("m1 should not have been deleted")
	}
}

func TestDeletionsCarryOut(t *testing.T) {
	ctx := context.Background()
	d, bucket := setupAdminTest()
	var lines []string
	ok, err := Deletions(ctx, d, bucket, testNow, func(string) (string, error) {
		return "delete", nil
	}, func(s string) {
		lines = append(lines, s)
	})
	if err != nil || !ok {
		t.Fatalf("carry out failed: err=%v ok=%v output=%s", err, ok, strings.Join(lines, "\n"))
	}
	if doc, _ := d.Get(ctx, "measurements/m1"); doc != nil {
		t.Fatalf("m1 should be deleted")
	}
	if _, exists := bucket.objects["measurements/m1-deadbeef.psf1.gz"]; exists {
		t.Fatalf("posterior blob should be deleted")
	}
	if _, exists := bucket.objects["measurements/m1-0ff1ce00.psf1.gz"]; exists {
		t.Fatalf("orphaned posterior blob should be deleted")
	}
	if _, exists := bucket.objects["measurements/m2-cafef00d.psf1.gz"]; !exists {
		t.Fatalf("another measurement's blob should be kept")
	}
	if doc, _ := d.Get(ctx, "measurements/m2"); doc == nil {
		t.Fatalf("reshared m2 should be kept")
	}
	for name := range bucket.objects {
		if strings.Contains(name, testUpload) {
			t.Fatalf("upload object %s should be deleted", name)
		}
	}
	if doc, _ := d.Get(ctx, "uploads/"+testUpload); doc != nil {
		t.Fatalf("upload doc should be deleted")
	}
	if got := string(bucket.objects["labels/HIDDEN"].data); got != "other-hidden\n" {
		t.Fatalf("HIDDEN got %q", got)
	}
	if r1, _ := d.Get(ctx, "deletion_requests/r1"); r1["done_at"] != testNow {
		t.Fatalf("r1 done_at: %v", r1["done_at"])
	}
	if r2, _ := d.Get(ctx, "deletion_requests/r2"); r2["done_at"] != nil {
		t.Fatalf("r2 should still wait")
	}

	// second run finds nothing to delete
	lines = nil
	ok, err = Deletions(ctx, d, bucket, testNow, func(string) (string, error) {
		return "delete", nil
	}, func(s string) {
		lines = append(lines, s)
	})
	if err != nil || !ok || !strings.Contains(strings.Join(lines, "\n"), "Nothing to delete.") {
		t.Fatalf("second run: err=%v ok=%v lines=%v", err, ok, lines)
	}
}

func TestBuildPlanWaitsForMeasurementPosteriorURLs(t *testing.T) {
	ctx := context.Background()
	d := api.NewMemoryDocs()
	recent := testNow.Add(-2 * time.Hour)
	_ = d.Set(ctx, "measurements/m3", map[string]any{
		"ride_id":               "20300110T090000Z",
		"started_unix_s":        0.0,
		"deletion_requested_at": recent,
	})
	_ = d.Set(ctx, "deletion_requests/rm", map[string]any{
		"requested_at":    recent,
		"reason":          "requested",
		"uid":             nil,
		"device_hash":     strings.Repeat("cd", 32),
		"upload_ids":      []string{},
		"measurement_ids": []string{"m3"},
		"done_at":         nil,
	})

	p, err := BuildPlan(ctx, d, testNow)
	if err != nil {
		t.Fatalf("BuildPlan recent: %v", err)
	}
	if !p.Empty() || len(p.Waiting) != 1 || p.Waiting[0].ID != "rm" {
		t.Fatalf("expected measurement-only deletion request to wait 12h: groups=%d waiting=%+v", len(p.Groups), p.Waiting)
	}

	pLater, err := BuildPlan(ctx, d, recent.Add(api.URLLifetime+time.Second))
	if err != nil {
		t.Fatalf("BuildPlan after URLLifetime: %v", err)
	}
	if len(pLater.Groups) != 1 || len(pLater.Waiting) != 0 {
		t.Fatalf("expected ready after 12h: groups=%d waiting=%+v", len(pLater.Groups), pLater.Waiting)
	}
}

func TestSetRoleAndBlock(t *testing.T) {
	ctx := context.Background()
	d := api.NewMemoryDocs()
	_ = d.Set(ctx, "users/u1", map[string]any{"email": "someone@example.com", "blocked": false, "role": "member"})

	uid, err := SetRole(ctx, d, "u1", "admin")
	if err != nil || uid != "u1" {
		t.Fatalf("SetRole by uid: %v %s", err, uid)
	}
	if doc, _ := d.Get(ctx, "users/u1"); doc["role"] != "admin" {
		t.Fatalf("expected admin, got %v", doc["role"])
	}

	for _, bad := range []string{"missing", "someone@example.com"} {
		if _, err := SetRole(ctx, d, bad, "admin"); err == nil {
			t.Fatalf("expected error for %q", bad)
		}
	}

	id := api.NewMemoryIdentity()
	if err := Block(ctx, d, id, "u1", testNow); err != nil {
		t.Fatalf("Block: %v", err)
	}
	if len(id.Disabled) != 1 || id.Disabled[0] != "u1" {
		t.Fatalf("expected u1 disabled, got %v", id.Disabled)
	}
	if doc, _ := d.Get(ctx, "users/u1"); doc["blocked"] != true {
		t.Fatalf("expected blocked=true")
	}

	// tombstoned account: SetRole refuses it, and BuildPlan displays "(account deleted)"
	_ = d.Set(ctx, "users/u2", map[string]any{"deleted_at": testNow, "email": nil, "blocked": false})
	if _, err := SetRole(ctx, d, "u2", "admin"); err == nil {
		t.Fatalf("SetRole should refuse deleted account")
	}
	_ = d.Set(ctx, "deletion_requests/rd", map[string]any{
		"requested_at":    testNow.Add(-48 * time.Hour),
		"reason":          "account_deleted",
		"uid":             "u2",
		"device_hash":     nil,
		"upload_ids":      []string{},
		"measurement_ids": []string{},
		"done_at":         nil,
	})
	plan, err := BuildPlan(ctx, d, testNow)
	if err != nil || len(plan.Groups) != 1 || plan.Groups[0].Who != "account u2 (account deleted)" {
		t.Fatalf("tombstone who: err=%v groups=%+v", err, plan.Groups)
	}
}
