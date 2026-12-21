# The public site, https://<project>.web.app, is deployed to Firebase Hosting with
# `just web-deploy` (firebase.json at the repo root), which serves web/app/dist and
# rewrites /privacy and /v1/** to the Cloud Run `api` service (api.tf).
#
# Earlier, terraform managed a release with only /privacy and a / -> /privacy redirect.
# `removed` drops those resources from state without touching the live site; Identity
# Platform's reserved /__/ paths are unaffected either way.
locals {
  hosting_site = var.project
}

removed {
  from = google_firebase_hosting_release.site
  lifecycle {
    destroy = false
  }
}

removed {
  from = google_firebase_hosting_version.site
  lifecycle {
    destroy = false
  }
}
