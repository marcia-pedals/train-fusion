# Every secret the project uses, one per environment variable of the same name. Terraform
# only creates the containers: values are added out of band (docs/deploy.md), so they
# never appear in the repo or in terraform state. `just pull-secrets` writes them all into
# .env.local for local runs.
variable "secrets" {
  type    = set(string)
  default = ["API_KEY_511_1", "API_KEY_511_2"]
}

resource "google_secret_manager_secret" "s" {
  for_each  = var.secrets
  secret_id = each.key
  labels    = { app = "train-fusion" }

  replication {
    auto {}
  }

  depends_on = [google_project_service.api]
}

# The Android app's shared signing key (android/README.md, "Signing"): the keystore and its
# password. Kept apart from the secrets above (another label, so `just pull-secrets` doesn't
# put a keystore into .env.local; nothing on the fetcher or the devbox can read them).
# Made and stored once by `android/bin/android-keystore --create`; read by the same script,
# as whoever runs it: the project's owners, and var.android_signers.
resource "google_secret_manager_secret" "android_signing" {
  for_each  = toset(["ANDROID_SIGNING_KEYSTORE", "ANDROID_SIGNING_PASSWORD"])
  secret_id = each.key
  labels    = { app = "train-fusion-android-signing" }

  replication {
    auto {}
  }

  depends_on = [google_project_service.api]
}

resource "google_secret_manager_secret_iam_member" "android_signers" {
  for_each = {
    for p in setproduct(keys(google_secret_manager_secret.android_signing), var.android_signers) :
    "${p[0]} ${p[1]}" => { secret = p[0], member = p[1] }
  }
  secret_id = google_secret_manager_secret.android_signing[each.value.secret].id
  role      = "roles/secretmanager.secretAccessor"
  member    = each.value.member
}
