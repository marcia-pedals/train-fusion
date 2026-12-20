package api

import (
	"bytes"
	"context"
	"crypto"
	"crypto/rsa"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"cloud.google.com/go/firestore"
	"cloud.google.com/go/storage"
	"golang.org/x/oauth2"
	"golang.org/x/oauth2/google"
	"google.golang.org/api/iterator"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

const (
	cloudPlatformScope         = "https://www.googleapis.com/auth/cloud-platform"
	firebaseCertsURL           = "https://www.googleapis.com/robot/v1/metadata/x509/securetoken@system.gserviceaccount.com"
	identityToolkitAPI         = "https://identitytoolkit.googleapis.com/v1"
	defaultCertRefreshCooldown = 30 * time.Second
	maxCertsBodyBytes          = 1 << 20
)

// ------------------------------------------------------------------ Firestore

type firestoreTx struct {
	client *firestore.Client
	tx     *firestore.Transaction
}

func (t *firestoreTx) Get(_ context.Context, path string) (map[string]any, error) {
	snap, err := t.tx.Get(t.client.Doc(path))
	if err != nil {
		if status.Code(err) == codes.NotFound {
			return nil, nil
		}
		return nil, err
	}
	return snap.Data(), nil
}

func (t *firestoreTx) Set(path string, data map[string]any) error {
	return t.tx.Set(t.client.Doc(path), data)
}

// FirestoreDocs is the GCP Firestore adapter for Docs.
type FirestoreDocs struct {
	Client *firestore.Client
}

func NewFirestoreDocs(ctx context.Context, project string) (*FirestoreDocs, error) {
	client, err := firestore.NewClient(ctx, project)
	if err != nil {
		return nil, err
	}
	return &FirestoreDocs{Client: client}, nil
}

func (d *FirestoreDocs) Close() error {
	return d.Client.Close()
}

func (d *FirestoreDocs) Get(ctx context.Context, path string) (map[string]any, error) {
	snap, err := d.Client.Doc(path).Get(ctx)
	if err != nil {
		if status.Code(err) == codes.NotFound {
			return nil, nil
		}
		return nil, err
	}
	return snap.Data(), nil
}

func (d *FirestoreDocs) Set(ctx context.Context, path string, data map[string]any) error {
	_, err := d.Client.Doc(path).Set(ctx, data)
	return err
}

func (d *FirestoreDocs) Update(ctx context.Context, path string, fields map[string]any) error {
	updates := make([]firestore.Update, 0, len(fields))
	for k, v := range fields {
		updates = append(updates, firestore.Update{Path: k, Value: v})
	}
	_, err := d.Client.Doc(path).Update(ctx, updates)
	return err
}

func (d *FirestoreDocs) Delete(ctx context.Context, path string) error {
	_, err := d.Client.Doc(path).Delete(ctx)
	return err
}

func (d *FirestoreDocs) Add(ctx context.Context, collection string, data map[string]any) (string, error) {
	ref, _, err := d.Client.Collection(collection).Add(ctx, data)
	if err != nil {
		return "", err
	}
	return ref.ID, nil
}

func (d *FirestoreDocs) Query(ctx context.Context, collection, field string, value any, selectFields []string) ([]DocEntry, error) {
	q := d.Client.Collection(collection).Query
	if field != "" {
		q = q.Where(field, "==", value)
	}
	if len(selectFields) > 0 {
		q = q.Select(selectFields...)
	}
	it := q.Documents(ctx)
	defer it.Stop()
	out := make([]DocEntry, 0)
	for {
		snap, err := it.Next()
		if errors.Is(err, iterator.Done) {
			break
		}
		if err != nil {
			return nil, err
		}
		out = append(out, DocEntry{ID: snap.Ref.ID, Data: snap.Data()})
	}
	return out, nil
}

func (d *FirestoreDocs) RunTransaction(ctx context.Context, fn func(context.Context, Tx) error) error {
	return d.Client.RunTransaction(ctx, func(ctx context.Context, tx *firestore.Transaction) error {
		return fn(ctx, &firestoreTx{client: d.Client, tx: tx})
	})
}

// ------------------------------------------------------------------ GCS

// GCSBlobs is the GCP Cloud Storage adapter for Blobs.
type GCSBlobs struct {
	Client *storage.Client
	Bucket *storage.BucketHandle
}

func NewGCSBlobs(ctx context.Context, bucketName string) (*GCSBlobs, error) {
	client, err := storage.NewClient(ctx)
	if err != nil {
		return nil, err
	}
	return &GCSBlobs{
		Client: client,
		Bucket: client.Bucket(bucketName),
	}, nil
}

func (b *GCSBlobs) Close() error {
	return b.Client.Close()
}

func (b *GCSBlobs) Sizes(ctx context.Context, prefix string) (map[string]int64, error) {
	it := b.Bucket.Objects(ctx, &storage.Query{Prefix: prefix})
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

func (b *GCSBlobs) SignedPutURL(_ context.Context, name string, headers map[string]string, expiration time.Duration) (string, error) {
	var contentType string
	extHeaders := make([]string, 0, len(headers))
	for k, v := range headers {
		if strings.EqualFold(k, "Content-Type") {
			contentType = v
		} else {
			extHeaders = append(extHeaders, fmt.Sprintf("%s:%s", k, v))
		}
	}
	sort.Strings(extHeaders)
	// Leaving GoogleAccessID and PrivateKey empty uses Cloud Run's automatic keyless IAM
	// signBlob signing as the service's own service account.
	return b.Bucket.SignedURL(name, &storage.SignedURLOptions{
		Scheme:      storage.SigningSchemeV4,
		Method:      http.MethodPut,
		Expires:     time.Now().Add(expiration),
		ContentType: contentType,
		Headers:     extHeaders,
	})
}

// ------------------------------------------------------------------ Identity Platform

var maxAgeRe = regexp.MustCompile(`max-age=(\d+)`)

// IdentityPlatform verifies Firebase/Identity Platform RS256 ID tokens against Google's
// public certificates and calls Identity Toolkit REST APIs to delete/disable accounts.
type IdentityPlatform struct {
	Project             string
	QuotaProject        string
	HTTPClient          *http.Client
	CertsURL            string
	CertRefreshCooldown time.Duration
	Now                 func() time.Time

	certFetchMu   sync.Mutex
	certMu        sync.Mutex
	certs         map[string]*rsa.PublicKey
	certsExp      time.Time
	lastCertFetch time.Time
	authMu        sync.Mutex
	authedCli     *http.Client
}

func NewIdentityPlatform(project, quotaProject string) *IdentityPlatform {
	return &IdentityPlatform{
		Project:      project,
		QuotaProject: quotaProject,
		HTTPClient:   &http.Client{Timeout: 30 * time.Second},
		CertsURL:     firebaseCertsURL,
		Now:          func() time.Time { return time.Now().UTC() },
	}
}

func (id *IdentityPlatform) cachedCerts(now time.Time, forceRefresh bool) map[string]*rsa.PublicKey {
	cooldown := id.CertRefreshCooldown
	if cooldown <= 0 {
		cooldown = defaultCertRefreshCooldown
	}
	id.certMu.Lock()
	defer id.certMu.Unlock()
	if id.certs == nil {
		return nil
	}
	if !forceRefresh && now.Before(id.certsExp) {
		return id.certs
	}
	if forceRefresh && !id.lastCertFetch.IsZero() && now.Sub(id.lastCertFetch) < cooldown {
		return id.certs
	}
	return nil
}

func (id *IdentityPlatform) fetchCerts(ctx context.Context, forceRefresh bool) (map[string]*rsa.PublicKey, error) {
	if c := id.cachedCerts(id.now(), forceRefresh); c != nil {
		return c, nil
	}

	// Serialize outbound refreshes so concurrent unknown-kid tokens coalesce into one fetch.
	id.certFetchMu.Lock()
	defer id.certFetchMu.Unlock()

	now := id.now()
	if c := id.cachedCerts(now, forceRefresh); c != nil {
		return c, nil
	}

	certsURL := id.CertsURL
	if certsURL == "" {
		certsURL = firebaseCertsURL
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, certsURL, nil)
	if err != nil {
		return nil, err
	}
	resp, err := id.httpClient().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("fetch firebase certs: HTTP %d", resp.StatusCode)
	}
	var raw map[string]string
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxCertsBodyBytes)).Decode(&raw); err != nil {
		return nil, err
	}
	parsed := make(map[string]*rsa.PublicKey, len(raw))
	for kid, pemStr := range raw {
		block, _ := pem.Decode([]byte(pemStr))
		if block == nil {
			continue
		}
		cert, err := x509.ParseCertificate(block.Bytes)
		if err != nil {
			continue
		}
		if now.Before(cert.NotBefore) || now.After(cert.NotAfter) {
			continue
		}
		if pub, ok := cert.PublicKey.(*rsa.PublicKey); ok {
			parsed[kid] = pub
		}
	}

	ttl := time.Hour
	if cc := resp.Header.Get("Cache-Control"); cc != "" {
		if m := maxAgeRe.FindStringSubmatch(cc); len(m) == 2 {
			if secs, err := strconv.Atoi(m[1]); err == nil && secs > 0 {
				ttl = time.Duration(secs) * time.Second
			}
		}
	}

	id.certMu.Lock()
	id.certs = parsed
	id.certsExp = now.Add(ttl)
	id.lastCertFetch = now
	id.certMu.Unlock()
	return parsed, nil
}

func (id *IdentityPlatform) now() time.Time {
	if id.Now != nil {
		return id.Now()
	}
	return time.Now().UTC()
}

func (id *IdentityPlatform) httpClient() *http.Client {
	if id.HTTPClient != nil {
		return id.HTTPClient
	}
	return http.DefaultClient
}

func (id *IdentityPlatform) Verify(ctx context.Context, token string) (map[string]any, error) {
	parts := strings.Split(token, ".")
	if len(parts) != 3 {
		return nil, ErrInvalidToken
	}
	headerBytes, err := base64.RawURLEncoding.DecodeString(parts[0])
	if err != nil {
		return nil, ErrInvalidToken
	}
	var header struct {
		Alg string `json:"alg"`
		Kid string `json:"kid"`
	}
	if err := json.Unmarshal(headerBytes, &header); err != nil || header.Alg != "RS256" || header.Kid == "" {
		return nil, ErrInvalidToken
	}

	payloadBytes, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return nil, ErrInvalidToken
	}
	sigBytes, err := base64.RawURLEncoding.DecodeString(parts[2])
	if err != nil {
		return nil, ErrInvalidToken
	}

	var pub *rsa.PublicKey
	for attempt := 0; attempt < 2; attempt++ {
		certs, err := id.fetchCerts(ctx, attempt > 0)
		if err != nil {
			return nil, ErrInvalidToken
		}
		if k, ok := certs[header.Kid]; ok {
			pub = k
			break
		}
	}
	if pub == nil {
		return nil, ErrInvalidToken
	}

	digest := sha256.Sum256([]byte(parts[0] + "." + parts[1]))
	if err := rsa.VerifyPKCS1v15(pub, crypto.SHA256, digest[:], sigBytes); err != nil {
		return nil, ErrInvalidToken
	}

	var claims map[string]any
	if err := json.Unmarshal(payloadBytes, &claims); err != nil {
		return nil, ErrInvalidToken
	}

	const skew = 10.0
	nowS := float64(id.now().Unix())
	exp, okExp := asFloat64(claims["exp"])
	iat, okIat := asFloat64(claims["iat"])
	aud, _ := claims["aud"].(string)
	iss, _ := claims["iss"].(string)
	sub, _ := claims["sub"].(string)
	if !okExp || !okIat || exp <= nowS-skew || iat > nowS+skew {
		return nil, ErrInvalidToken
	}
	if aud != id.Project || iss != "https://securetoken.google.com/"+id.Project || sub == "" {
		return nil, ErrInvalidToken
	}
	return claims, nil
}

func (id *IdentityPlatform) authorizedClient(ctx context.Context) (*http.Client, error) {
	id.authMu.Lock()
	defer id.authMu.Unlock()
	if id.authedCli != nil {
		return id.authedCli, nil
	}
	ts, err := google.DefaultTokenSource(ctx, cloudPlatformScope)
	if err != nil {
		return nil, err
	}
	cli := oauth2.NewClient(context.Background(), ts)
	cli.Timeout = 30 * time.Second
	id.authedCli = cli
	return cli, nil
}

func (id *IdentityPlatform) accountsOp(ctx context.Context, op string, body map[string]any) (int, string, error) {
	cli, err := id.authorizedClient(ctx)
	if err != nil {
		return 0, "", err
	}
	raw, err := json.Marshal(body)
	if err != nil {
		return 0, "", err
	}
	url := fmt.Sprintf("%s/projects/%s/accounts:%s", identityToolkitAPI, id.Project, op)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(raw))
	if err != nil {
		return 0, "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if id.QuotaProject != "" {
		req.Header.Set("X-Goog-User-Project", id.QuotaProject)
	}
	resp, err := cli.Do(req)
	if err != nil {
		return 0, "", err
	}
	defer resp.Body.Close()
	respBytes, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(respBytes), nil
}

func (id *IdentityPlatform) DeleteUser(ctx context.Context, uid string) error {
	code, text, err := id.accountsOp(ctx, "delete", map[string]any{"localId": uid})
	if err != nil {
		return err
	}
	if code == http.StatusBadRequest && strings.Contains(text, "USER_NOT_FOUND") {
		return nil
	}
	if code < 200 || code >= 300 {
		return fmt.Errorf("identity delete user: HTTP %d: %s", code, text)
	}
	return nil
}

func (id *IdentityPlatform) DisableUser(ctx context.Context, uid string) error {
	code, text, err := id.accountsOp(ctx, "update", map[string]any{"localId": uid, "disableUser": true})
	if err != nil {
		return err
	}
	if code < 200 || code >= 300 {
		return fmt.Errorf("identity disable user: HTTP %d: %s", code, text)
	}
	return nil
}

// RealDeps builds production GCP-backed Deps from Settings.
func RealDeps(ctx context.Context, s Settings) (*Deps, func() error, error) {
	docs, err := NewFirestoreDocs(ctx, s.Project)
	if err != nil {
		return nil, nil, err
	}
	blobs, err := NewGCSBlobs(ctx, s.RecordingsBucket)
	if err != nil {
		_ = docs.Close()
		return nil, nil, err
	}
	deps := &Deps{
		Settings: s,
		Docs:     docs,
		Blobs:    blobs,
		Identity: NewIdentityPlatform(s.Project, ""),
		Now:      func() time.Time { return time.Now().UTC() },
	}
	closeFn := func() error {
		err1 := docs.Close()
		err2 := blobs.Close()
		if err1 != nil {
			return err1
		}
		return err2
	}
	return deps, closeFn, nil
}
