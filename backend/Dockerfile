# The recorder API on Cloud Run (infra/api.tf). Built by `just api-deploy` (Cloud Build).
FROM golang:1.26 AS build

WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY cmd/api/ cmd/api/
COPY internal/api/ internal/api/
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /api ./cmd/api

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /api /api
# Cloud Run sets PORT
ENTRYPOINT ["/api"]
