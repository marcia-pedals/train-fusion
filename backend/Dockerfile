# The recorder API on Cloud Run (infra/api.tf). Built by `just api-deploy` (Cloud Build).
FROM golang:1.26-alpine AS build

WORKDIR /src
COPY go.mod go.sum ./
# Download and pre-compile external dependencies in a layer that BuildKit caches in Artifact
# Registry across deploys whenever go.mod/go.sum haven't changed.
RUN go mod download && \
    CGO_ENABLED=0 GOOS=linux go build -trimpath \
      cloud.google.com/go/firestore \
      cloud.google.com/go/storage \
      golang.org/x/oauth2/google \
      google.golang.org/api/iterator \
      google.golang.org/grpc/codes \
      google.golang.org/grpc/status
COPY cmd/api/ cmd/api/
COPY internal/api/ internal/api/
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /api ./cmd/api

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /api /api
# Cloud Run sets PORT
ENTRYPOINT ["/api"]
