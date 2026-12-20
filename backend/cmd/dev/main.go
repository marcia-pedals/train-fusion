// Local API server without GCP (for trying the app against it in the simulator or browser).
//
//	go run ./cmd/dev [--port 8090] [--dir ../data/backend-dev] [--fail-puts N]
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/marcia-pedals/train-fusion/backend/internal/api"
)

type localBlobs struct {
	mu       sync.Mutex
	baseURL  string
	folder   string
	objects  map[string]int64
	required map[string]map[string]string
}

func newLocalBlobs(baseURL, folder string) *localBlobs {
	return &localBlobs{
		baseURL:  strings.TrimRight(baseURL, "/"),
		folder:   folder,
		objects:  make(map[string]int64),
		required: make(map[string]map[string]string),
	}
}

func (b *localBlobs) Sizes(_ context.Context, prefix string) (map[string]int64, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make(map[string]int64)
	for n, s := range b.objects {
		if strings.HasPrefix(n, prefix) {
			out[n] = s
		}
	}
	return out, nil
}

func (b *localBlobs) SignedPutURL(_ context.Context, name string, headers map[string]string, _ time.Duration) (string, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	cp := make(map[string]string, len(headers))
	for k, v := range headers {
		cp[k] = v
	}
	b.required[name] = cp
	// Escape each path segment (keeping slashes readable, matching urllib.parse.quote).
	segs := strings.Split(name, "/")
	for i, s := range segs {
		segs[i] = url.PathEscape(s)
	}
	return fmt.Sprintf("%s/_dev/gcs/%s?X-Goog-Signature=dev", b.baseURL, strings.Join(segs, "/")), nil
}

func (b *localBlobs) objectPath(name string) (string, error) {
	absRoot, err := filepath.Abs(b.folder)
	if err != nil {
		return "", err
	}
	p, err := filepath.Abs(filepath.Join(absRoot, filepath.FromSlash(name)))
	if err != nil {
		return "", err
	}
	if !strings.HasPrefix(p, absRoot+string(filepath.Separator)) {
		return "", fmt.Errorf("path escapes root: %s", name)
	}
	return p, nil
}

func (b *localBlobs) snapshot() map[string]int64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make(map[string]int64, len(b.objects))
	for k, v := range b.objects {
		out[k] = v
	}
	return out
}

type statusRecorder struct {
	http.ResponseWriter
	status int
	buf    bytes.Buffer
}

func (r *statusRecorder) WriteHeader(code int) {
	r.status = code
}

func (r *statusRecorder) Write(p []byte) (int, error) {
	if r.status == 0 {
		r.status = http.StatusOK
	}
	return r.buf.Write(p)
}

func logErrorsMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec := &statusRecorder{ResponseWriter: w}
		next.ServeHTTP(rec, r)
		if rec.status == 0 {
			rec.status = http.StatusOK
		}
		if rec.status >= 400 {
			device := "none"
			if secret := r.Header.Get("X-Device-Secret"); secret != "" {
				sum := sha256.Sum256([]byte(secret))
				device = hex.EncodeToString(sum[:])[:16]
			}
			body := rec.buf.String()
			if len(body) > 300 {
				body = body[:300]
			}
			fmt.Printf("  %s %s (device %s) -> %d %s\n", r.Method, r.URL.Path, device, rec.status, body)
		}
		w.WriteHeader(rec.status)
		_, _ = w.Write(rec.buf.Bytes())
	})
}

func main() {
	host := flag.String("host", "127.0.0.1", "listen host")
	port := flag.Int("port", 8090, "listen port")
	dir := flag.String("dir", filepath.Join("..", "data", "backend-dev"), "where the local bucket's objects are written")
	failPuts := flag.Int("fail-puts", 0, "refuse this many object PUTs first (503)")
	adminUID := flag.String("admin-uid", "", "optional uid to pre-seed as an admin account")
	flag.Parse()

	if err := os.MkdirAll(*dir, 0o755); err != nil {
		log.Fatalf("mkdir %s: %v", *dir, err)
	}

	baseURL := fmt.Sprintf("http://%s:%d", *host, *port)
	docs := api.NewMemoryDocs()
	blobs := newLocalBlobs(baseURL, *dir)
	if *adminUID != "" {
		_ = docs.Set(context.Background(), "users/"+*adminUID, map[string]any{
			"created_at": time.Now().UTC(),
			"email":      *adminUID + "@example.com",
			"blocked":    false,
			"role":       "admin",
			"speed_unit": "mph",
		})
	}

	apiHandler := api.NewHandler(&api.Deps{
		Settings: api.DefaultSettings(),
		Docs:     docs,
		Blobs:    blobs,
		Identity: api.NewMemoryIdentity(),
	})

	var failMu sync.Mutex
	remainingFails := *failPuts

	mux := http.NewServeMux()
	mux.HandleFunc("PUT /_dev/gcs/{name...}", func(w http.ResponseWriter, r *http.Request) {
		name := r.PathValue("name")
		failMu.Lock()
		if remainingFails > 0 {
			remainingFails--
			failMu.Unlock()
			http.Error(w, "failing on purpose (--fail-puts)", http.StatusServiceUnavailable)
			return
		}
		failMu.Unlock()

		blobs.mu.Lock()
		need, ok := blobs.required[name]
		_, alreadyExists := blobs.objects[name]
		blobs.mu.Unlock()
		if !ok {
			http.Error(w, "no signed URL was handed out for this object", http.StatusForbidden)
			return
		}
		var rangeSpec string
		for header, value := range need {
			if strings.EqualFold(header, "x-goog-content-length-range") {
				rangeSpec = value
				continue
			}
			if r.Header.Get(header) != value {
				http.Error(w, fmt.Sprintf("header %s must be %q, got %q", header, value, r.Header.Get(header)), http.StatusForbidden)
				return
			}
		}
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "failed reading body", http.StatusBadRequest)
			return
		}
		if rangeSpec != "" {
			loStr, hiStr, ok := strings.Cut(rangeSpec, ",")
			lo, err1 := strconv.Atoi(loStr)
			hi, err2 := strconv.Atoi(hiStr)
			if !ok || err1 != nil || err2 != nil || len(body) < lo || len(body) > hi {
				http.Error(w, fmt.Sprintf("size %d outside %d..%d", len(body), lo, hi), http.StatusBadRequest)
				return
			}
		}
		if alreadyExists && need["x-goog-if-generation-match"] == "0" {
			http.Error(w, "the object exists", http.StatusPreconditionFailed)
			return
		}
		p, err := blobs.objectPath(name)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if err := os.WriteFile(p, body, 0o644); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		blobs.mu.Lock()
		blobs.objects[name] = int64(len(body))
		blobs.mu.Unlock()
		w.WriteHeader(http.StatusOK)
	})

	mux.HandleFunc("GET /_dev/gcs/{name...}", func(w http.ResponseWriter, r *http.Request) {
		name := r.PathValue("name")
		blobs.mu.Lock()
		_, ok := blobs.objects[name]
		blobs.mu.Unlock()
		if !ok {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		p, err := blobs.objectPath(name)
		if err != nil {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		http.ServeFile(w, r, p)
	})

	mux.HandleFunc("GET /_dev/state", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"docs":    docs.Snapshot(),
			"objects": blobs.snapshot(),
		})
	})

	mux.Handle("/", apiHandler)

	addr := fmt.Sprintf("%s:%d", *host, *port)
	log.Printf("dev API listening on http://%s (dir %s)", addr, *dir)
	srv := &http.Server{
		Addr:              addr,
		Handler:           logErrorsMiddleware(mux),
		ReadHeaderTimeout: 10 * time.Second,
	}
	if err := srv.ListenAndServe(); err != nil {
		log.Fatal(err)
	}
}
