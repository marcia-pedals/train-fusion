# train-fusion commands. Run inside the nix dev shell (direnv does this for you).

default:
    @just --list

# download what's new in the GCS archive into rt/ and gtfs/ of ~/data/train-fusion (shared by
# every worktree; $TRAIN_FUSION_SHARED to move it); `just sync --last-days 3` for only the
# service dates among the last 3 days (gtfs/ is always synced whole)
sync *args:
    python -m train_fusion.sync {{args}}

# rebuild everything in data/derived for exactly these service dates (or --last-week), from
# the local archive as it is (no sync: run `just sync` when you want new data)
build +args:
    python -m train_fusion.build {{args}}

# generate web/packages/types/tables.ts (not checked in) from the stages' schemas.py
types:
    python -m train_fusion.gen_types

# explorer dev server on whatever is in data/derived
explore: types
    cd web/explorer && rm -rf src/.observablehq/cache && npm install --no-audit --no-fund && npm run dev

# run the archiver locally, into ~/data/train-fusion, beside what `just sync` downloads (the
# deployed one runs on a VM: docs/deploy.md)
fetch:
    python -m fetchers.gtfs.fetch --data-dir "${TRAIN_FUSION_SHARED:-$HOME/data/train-fusion}"

# terraform in infra/, e.g. `just tf plan`, `just tf apply` (deploys the fetcher)
tf *args:
    terraform -chdir=infra {{args}}

# follow the fetcher VM's logs
fetcher-logs:
    gcloud compute ssh "$(terraform -chdir=infra output -raw fetcher_name)" --tunnel-through-iap \
        --zone "$(terraform -chdir=infra output -raw zone)" --project train-fusion \
        -- sudo journalctl -u google-startup-scripts -u fetcher -f

# write every Secret Manager secret into .env.local (other lines kept)
pull-secrets:
    pull-secrets

# one-off: upload an existing local archive (e.g. ../train-fusion/data) to the bucket
migrate dir:
    python -m fetchers.cloud migrate --data-dir {{dir}} --bucket train-fusion-archive

# generate the phone recorder's Xcode project (ios/) and open it: docs/recorder.md
# (without ios/Config.xcconfig from `just ios-config`, a placeholder: the app then can't
# upload or sign in)
ios:
    [ -f ios/Config.xcconfig ] || printf 'API_HOST = example.invalid\nIDENTITY_API_KEY =\nGOOGLE_IOS_CLIENT_ID =\nGOOGLE_REVERSED_CLIENT_ID =\nSITE_HOST =\n' > ios/Config.xcconfig
    cd ios && xcodegen && open TrainRecorder.xcodeproj

# write the fitted model and the timetable where the app bundles them
# (ios/TrainRecorder/model.json, gtfs.json from the newest static GTFS feed), and the
# reference features that bin/ios-replay-cli and bin/ios-sim-replay compare the app against
ios-model:
    cd phone-sensor-fusion && python -m app.export

# write ios/Config.xcconfig (gitignored): the API host and the sign-in settings the app
# builds with, from terraform's outputs. Then `just ios` and rebuild.
ios-config:
    #!/usr/bin/env bash
    set -euo pipefail
    url=$(terraform -chdir=infra output -raw api_url)
    key=$(terraform -chdir=infra output -raw identity_api_key)
    # from terraform.tfvars, not an output: a targeted apply (docs/deploy.md) doesn't record
    # outputs that only repeat a variable
    client=$(echo 'var.google_ios_client_id' | terraform -chdir=infra console | tr -d '"')
    [ -n "$client" ] || { echo "set google_ios_client_id in infra/terraform.tfvars and apply (docs/deploy.md)" >&2; exit 1; }
    host=${url#https://}; host=${host%/}
    site=$(terraform -chdir=infra output -raw site_host)
    # no "//" anywhere: xcconfig starts a comment there, hence a host and not a URL
    printf '%s\n' \
        "API_HOST = $host" \
        "IDENTITY_API_KEY = $key" \
        "GOOGLE_IOS_CLIENT_ID = $client" \
        "GOOGLE_REVERSED_CLIENT_ID = com.googleusercontent.apps.${client%.apps.googleusercontent.com}" \
        "SITE_HOST = $site" \
        > ios/Config.xcconfig
    echo "wrote ios/Config.xcconfig (API at $host, privacy policy at https://$site/privacy)"

# the API on this machine with in-memory fakes and a local bucket (backend/cmd/dev), for the
# app in the simulator: launch it with `-TRBackendURL http://127.0.0.1:8090`
api-dev *args:
    cd backend && go run ./cmd/dev {{args}}

# build backend/ with Cloud Build and deploy it to the Cloud Run service `api` (infra/api.tf)
api-deploy:
    #!/usr/bin/env bash
    set -euo pipefail
    tf() { terraform -chdir=infra output -raw "$1"; }
    repo="$(tf api_image_repository)"
    image="$repo/api:$(date -u +%Y%m%dT%H%M%S)-$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- backend || echo -dirty)"
    gcloud builds submit backend --project train-fusion --region us-west1 \
        --config backend/cloudbuild.yaml --substitutions "_IMAGE=$image,_CACHE=$repo/buildcache:latest" \
        --service-account "$(tf api_builder_service_account)" \
        --gcs-source-staging-dir "gs://$(tf api_builds_bucket)/source"
    gcloud run services update api --project train-fusion --region us-west1 --image "$image"
    curl -fsS "$(tf api_url)/health" && echo " <- $(tf api_url)"

# write web/app/.env.local (gitignored): the web Identity Platform API key and API proxy
# target for local dev, from terraform's outputs.
web-config:
    #!/usr/bin/env bash
    set -euo pipefail
    key=$(terraform -chdir=infra output -raw web_identity_api_key)
    url=$(terraform -chdir=infra output -raw api_url)
    printf '%s\n' \
        "VITE_FIREBASE_API_KEY=$key" \
        "VITE_FIREBASE_PROJECT_ID=train-fusion" \
        "VITE_FIREBASE_AUTH_DOMAIN=train-fusion.firebaseapp.com" \
        "VITE_API_TARGET=$url" \
        > web/app/.env.local
    echo "wrote web/app/.env.local (API proxy -> $url)"

# web app dev server on http://localhost:3050 (proxies /v1 and /privacy to VITE_API_TARGET)
web-dev:
    cd web/app && npm install --no-audit --no-fund && npm run dev

# web app unit tests and typecheck
web-test:
    cd web/app && npm run check && npm test

# build web/app/ and deploy it to Firebase Hosting (https://train-fusion.web.app)
web-deploy: web-config
    #!/usr/bin/env bash
    set -euo pipefail
    (cd web/app && npm install --no-audit --no-fund && npm run build)
    if command -v firebase >/dev/null 2>&1; then
        firebase deploy --only hosting
    else
        npx --yes firebase-tools deploy --only hosting
    fi

# put an Android release APK (default: the last `./gradlew :app:assembleRelease` in android/)
# where https://train-fusion.web.app/android-beta.apk sends people: the public Android bucket
# (infra/android.tf). Anyone with the link can download it.
android-upload apk="android/app/build/outputs/apk/release/app-release.apk":
    gcloud storage cp "{{apk}}" gs://train-fusion-android-builds/train-fusion.apk --project=train-fusion \
        --content-type=application/vnd.android.package-archive --cache-control=no-store \
        --content-disposition='attachment; filename="train-fusion.apk"'
    @echo "https://train-fusion.web.app/android-beta.apk"

# backend/cmd/admin: what people asked to have deleted, in the bucket and Firestore
# list pending deletion requests, then delete all of it if you type "delete"
deletions:
    cd backend && go run ./cmd/admin deletions

# refuse an account: disable it in Identity Platform and mark it blocked in the API
block-account uid:
    cd backend && go run ./cmd/admin block {{uid}}

# set an account's role (`member` or `admin`), by uid (Identity Platform's Users page lists them)
set-role uid role:
    cd backend && go run ./cmd/admin set-role {{uid}} {{role}}

# phone recordings: download new ones from the bucket's raw/, sync labels/ both ways, in
# ~/data/train-fusion/recordings, shared by every worktree (phone-sensor-fusion/common/sync.py);
# e.g. `just sync-recordings --dry-run`
sync-recordings *args:
    cd phone-sensor-fusion && python -m common.sync {{args}}

# keep recordings in the bucket but stop downloading them (labels/HIDDEN; a local copy is
# left alone): `just hide <upload id>... [--reason "..."]`; `just unhide <upload id>...` undoes it
# (positional arguments, so that a quoted reason stays one argument)
[positional-arguments]
hide *args:
    cd phone-sensor-fusion && python -m common.hide "$@"

[positional-arguments]
unhide *args:
    cd phone-sensor-fusion && python -m common.hide --unhide "$@"

# phone recordings synced locally:unlabelled, then labelled (with their end stations), newest
# first, with size, duration and phone (phone-sensor-fusion/common/status.py)
recordings:
    cd phone-sensor-fusion && python -m common.status

# phone-sensor-fusion: features -> fit -> infer -> evaluate, stratified K-fold CV (default 10 folds; --loo for leave-one-out), kept as a run
# (phone-sensor-fusion/README.md); e.g. `just psf --name NAME`, `just psf --folds 5`, `just psf --ablate`, `just psf --final`
psf *args:
    cd phone-sensor-fusion && python -m pipeline {{args}}

# phone-sensor-fusion EN 12299 continuous comfort pipeline: from a CV run's results + raw IMU/features
# -> <run>/comfort.json (default: newest run); e.g. `just psf-comfort --run NAME`
psf-comfort *args:
    cd phone-sensor-fusion && python -m comfort {{args}}

# phone-sensor-fusion results viewer on port 3040: per-ride and per-leg metrics of each `just psf` run, and diffs between runs.
# Served on this machine's tailnet address (only your own devices reach it), else on 127.0.0.1;
# `just psf-view 127.0.0.1` (or any address) to choose
psf-view host="":
    #!/usr/bin/env bash
    set -euo pipefail
    host="{{host}}"
    if [ -z "$host" ]; then
        ts=$(command -v tailscale || echo /Applications/Tailscale.app/Contents/MacOS/Tailscale)
        host=$("$ts" ip -4 2>/dev/null | head -n1 || true)
        [ -n "$host" ] || { host=127.0.0.1; echo "no tailnet address (is Tailscale up?): serving on $host"; }
    fi
    cd phone-sensor-fusion && python -m model.schemas
    cd viewer && npm install --no-audit --no-fund && npm run dev -- --host "$host"

test:
    python -m pytest -q tests
    cd phone-sensor-fusion && python -m pytest -q tests
    cd backend && go test ./...
