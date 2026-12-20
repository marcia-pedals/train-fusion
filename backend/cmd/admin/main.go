// Admin commands for the recorder API, run on a laptop with your own credentials
// (`gcloud auth application-default login`). Through the Justfile:
//
//	just deletions
//	just block-account <uid>
//	just set-role <uid-or-email> <member|admin>
package main

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"strings"
	"time"

	"cloud.google.com/go/storage"
	"github.com/marcia-pedals/train-fusion/backend/internal/admin"
	"github.com/marcia-pedals/train-fusion/backend/internal/api"
)

func envOr(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func usage() {
	fmt.Fprintf(os.Stderr, `usage: admin <command> [args...]

commands:
  deletions                 list pending deletion requests; type "delete" to carry them all out
  block <uid>               disable an account and mark it blocked
  set-role <account> <role> set an account's role (member or admin)
`)
	os.Exit(2)
}

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	ctx := context.Background()
	project := envOr("GCP_PROJECT", "train-fusion")
	bucketName := envOr("RECORDINGS_BUCKET", "train-fusion-recordings")

	switch os.Args[1] {
	case "deletions":
		docs, err := api.NewFirestoreDocs(ctx, project)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		defer docs.Close()
		sc, err := storage.NewClient(ctx)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		defer sc.Close()
		reader := bufio.NewReader(os.Stdin)
		ask := func(prompt string) (string, error) {
			fmt.Print(prompt)
			line, err := reader.ReadString('\n')
			return strings.TrimRight(line, "\r\n"), err
		}
		ok, err := admin.Deletions(ctx, docs, &admin.GCSBucket{Handle: sc.Bucket(bucketName)}, time.Now().UTC(), ask, func(s string) {
			fmt.Println(s)
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		if !ok {
			os.Exit(1)
		}

	case "block":
		if len(os.Args) != 3 {
			usage()
		}
		uid := os.Args[2]
		docs, err := api.NewFirestoreDocs(ctx, project)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		defer docs.Close()
		id := api.NewIdentityPlatform(project, project)
		if err := admin.Block(ctx, docs, id, uid, time.Now().UTC()); err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("blocked %s: disabled in Identity Platform, and the API refuses it\n", uid)

	case "set-role":
		if len(os.Args) != 4 {
			usage()
		}
		account, role := os.Args[2], os.Args[3]
		docs, err := api.NewFirestoreDocs(ctx, project)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		defer docs.Close()
		uid, err := admin.SetRole(ctx, docs, account, role)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("set role of %s to %s\n", uid, role)

	default:
		usage()
	}
}
