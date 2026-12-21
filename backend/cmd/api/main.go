package main

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/marcia-pedals/train-fusion/backend/internal/api"
)

func main() {
	ctx := context.Background()
	settings := api.SettingsFromEnv()
	deps, closeFn, err := api.RealDeps(ctx, settings)
	if err != nil {
		log.Fatalf("init gcp deps: %v", err)
	}
	defer func() {
		if err := closeFn(); err != nil {
			log.Printf("close deps: %v", err)
		}
	}()

	port := api.ParsePort(os.Getenv("PORT"))
	srv := &http.Server{
		Addr:              fmt.Sprintf(":%d", port),
		Handler:           api.NewHandler(deps),
		ReadHeaderTimeout: 10 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		log.Printf("listening on :%d", port)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
		close(errCh)
	}()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	select {
	case err := <-errCh:
		if err != nil {
			log.Fatalf("server error: %v", err)
		}
	case <-sigCh:
		shutCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := srv.Shutdown(shutCtx); err != nil {
			log.Printf("shutdown error: %v", err)
		}
	}
}
