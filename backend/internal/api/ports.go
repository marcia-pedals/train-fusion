package api

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"net/url"
	"strings"
	"sync"
	"time"
)

// DocEntry is a document ID paired with its top-level fields.
type DocEntry struct {
	ID   string
	Data map[string]any
}

// Tx represents a Firestore transaction (all Gets before any Sets).
type Tx interface {
	Get(ctx context.Context, path string) (map[string]any, error)
	Set(path string, data map[string]any) error
}

// Docs is a document store with Firestore's shape.
type Docs interface {
	Get(ctx context.Context, path string) (map[string]any, error)
	Set(ctx context.Context, path string, data map[string]any) error
	Update(ctx context.Context, path string, fields map[string]any) error
	Delete(ctx context.Context, path string) error
	Add(ctx context.Context, collection string, data map[string]any) (string, error)
	// Query returns (id, data) of every document in collection, optionally filtered by
	// field == value (when field != "") and projected to selectFields (when len > 0).
	Query(ctx context.Context, collection, field string, value any, selectFields []string) ([]DocEntry, error)
	RunTransaction(ctx context.Context, fn func(context.Context, Tx) error) error
}

// Blobs abstracts the recordings GCS bucket for the API.
type Blobs interface {
	Sizes(ctx context.Context, prefix string) (map[string]int64, error)
	SignedPutURL(ctx context.Context, name string, headers map[string]string, expiration time.Duration) (string, error)
}

// ErrInvalidToken indicates an invalid or expired ID token.
var ErrInvalidToken = errors.New("invalid token")

// Identity verifies Identity Platform ID tokens and manages accounts.
type Identity interface {
	Verify(ctx context.Context, token string) (map[string]any, error)
	DeleteUser(ctx context.Context, uid string) error
	DisableUser(ctx context.Context, uid string) error
}

// ------------------------------------------------------------------ deep copy helpers

func cloneValue(v any) any {
	switch x := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = cloneValue(val)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, val := range x {
			out[i] = cloneValue(val)
		}
		return out
	case []string:
		out := make([]string, len(x))
		copy(out, x)
		return out
	case []float64:
		out := make([]float64, len(x))
		copy(out, x)
		return out
	case []map[string]any:
		out := make([]map[string]any, len(x))
		for i, m := range x {
			out[i] = cloneMap(m)
		}
		return out
	default:
		return v
	}
}

func cloneMap(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = cloneValue(v)
	}
	return out
}

func randomHex(nBytes int) string {
	b := make([]byte, nBytes)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// ------------------------------------------------------------------ in-memory fakes

// MemoryDocs is a thread-safe in-memory Docs implementation for tests and local dev.
type MemoryDocs struct {
	mu   sync.Mutex
	Data map[string]map[string]any
}

func NewMemoryDocs() *MemoryDocs {
	return &MemoryDocs{Data: make(map[string]map[string]any)}
}

func (m *MemoryDocs) Get(_ context.Context, path string) (map[string]any, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	d, ok := m.Data[path]
	if !ok {
		return nil, nil
	}
	return cloneMap(d), nil
}

func (m *MemoryDocs) Set(_ context.Context, path string, data map[string]any) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.Data[path] = cloneMap(data)
	return nil
}

func (m *MemoryDocs) Update(_ context.Context, path string, fields map[string]any) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	d, ok := m.Data[path]
	if !ok {
		return fmt.Errorf("document not found: %s", path)
	}
	for k, v := range fields {
		d[k] = cloneValue(v)
	}
	return nil
}

func (m *MemoryDocs) Delete(_ context.Context, path string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.Data, path)
	return nil
}

func (m *MemoryDocs) Add(ctx context.Context, collection string, data map[string]any) (string, error) {
	id := randomHex(10)
	if err := m.Set(ctx, collection+"/"+id, data); err != nil {
		return "", err
	}
	return id, nil
}

func (m *MemoryDocs) Query(_ context.Context, collection, field string, value any, selectFields []string) ([]DocEntry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	prefix := collection + "/"
	var fieldSet map[string]struct{}
	if len(selectFields) > 0 {
		fieldSet = make(map[string]struct{}, len(selectFields))
		for _, f := range selectFields {
			fieldSet[f] = struct{}{}
		}
	}
	out := make([]DocEntry, 0)
	for path, d := range m.Data {
		if !strings.HasPrefix(path, prefix) {
			continue
		}
		rest := path[len(prefix):]
		if strings.Contains(rest, "/") {
			continue
		}
		if field != "" && d[field] != value {
			continue
		}
		var projected map[string]any
		if fieldSet != nil {
			projected = make(map[string]any, len(fieldSet))
			for k, v := range d {
				if _, ok := fieldSet[k]; ok {
					projected[k] = cloneValue(v)
				}
			}
		} else {
			projected = cloneMap(d)
		}
		out = append(out, DocEntry{ID: rest, Data: projected})
	}
	return out, nil
}

type memoryTx struct {
	m *MemoryDocs
}

func (t *memoryTx) Get(_ context.Context, path string) (map[string]any, error) {
	d, ok := t.m.Data[path]
	if !ok {
		return nil, nil
	}
	return cloneMap(d), nil
}

func (t *memoryTx) Set(path string, data map[string]any) error {
	t.m.Data[path] = cloneMap(data)
	return nil
}

func (m *MemoryDocs) RunTransaction(ctx context.Context, fn func(context.Context, Tx) error) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	return fn(ctx, &memoryTx{m: m})
}

// Snapshot returns a deep copy of all documents (for /_dev/state).
func (m *MemoryDocs) Snapshot() map[string]map[string]any {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make(map[string]map[string]any, len(m.Data))
	for k, v := range m.Data {
		out[k] = cloneMap(v)
	}
	return out
}

// SignedRecord logs calls to MemoryBlobs.SignedPutURL.
type SignedRecord struct {
	Name       string
	Headers    map[string]string
	Expiration time.Duration
}

// MemoryBlobs is an in-memory Blobs implementation for tests.
type MemoryBlobs struct {
	mu      sync.Mutex
	Objects map[string]int64
	Signed  []SignedRecord
}

func NewMemoryBlobs() *MemoryBlobs {
	return &MemoryBlobs{Objects: make(map[string]int64)}
}

func (b *MemoryBlobs) Sizes(_ context.Context, prefix string) (map[string]int64, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make(map[string]int64)
	for n, s := range b.Objects {
		if strings.HasPrefix(n, prefix) {
			out[n] = s
		}
	}
	return out, nil
}

func (b *MemoryBlobs) SignedPutURL(_ context.Context, name string, headers map[string]string, expiration time.Duration) (string, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	cp := make(map[string]string, len(headers))
	for k, v := range headers {
		cp[k] = v
	}
	b.Signed = append(b.Signed, SignedRecord{Name: name, Headers: cp, Expiration: expiration})
	return fmt.Sprintf("https://storage.example/%s?signed", url.PathEscape(name)), nil
}

// MemoryIdentity accepts tokens of the form "token:<uid>", "token:<uid>:<email>" (a verified
// email) or "token:<uid>:<email>:unverified".
type MemoryIdentity struct {
	mu       sync.Mutex
	Deleted  []string
	Disabled []string
}

func NewMemoryIdentity() *MemoryIdentity {
	return &MemoryIdentity{}
}

func (id *MemoryIdentity) Verify(_ context.Context, token string) (map[string]any, error) {
	parts := strings.Split(token, ":")
	if len(parts) < 2 || len(parts) > 4 || parts[0] != "token" || parts[1] == "" ||
		(len(parts) == 4 && parts[3] != "unverified") {
		return nil, ErrInvalidToken
	}
	claims := map[string]any{"sub": parts[1], "user_id": parts[1]}
	if len(parts) >= 3 {
		claims["email"] = parts[2]
		claims["email_verified"] = len(parts) == 3
	}
	return claims, nil
}

func (id *MemoryIdentity) DeleteUser(_ context.Context, uid string) error {
	id.mu.Lock()
	defer id.mu.Unlock()
	id.Deleted = append(id.Deleted, uid)
	return nil
}

func (id *MemoryIdentity) DisableUser(_ context.Context, uid string) error {
	id.mu.Lock()
	defer id.mu.Unlock()
	id.Disabled = append(id.Disabled, uid)
	return nil
}
