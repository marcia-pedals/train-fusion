# Android test builds, for installing from a link: `just android-upload` puts the release APK
# at https://storage.googleapis.com/<project>-android-builds/train-fusion.apk, and
# https://<project>.web.app/android-beta.apk redirects there (firebase.json), so a new build needs no
# site deploy. Public: anyone with the link can download what's here, so only builds meant
# for that. Objects can be read one by one, not listed.
resource "google_storage_bucket" "android" {
  name                        = "${var.project}-android-builds"
  location                    = upper(var.region)
  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "inherited"

  # an overwritten build isn't worth keeping
  soft_delete_policy {
    retention_duration_seconds = 0
  }

  depends_on = [google_project_service.api]
}

# legacyObjectReader: get an object, without objectViewer's listing of the bucket
resource "google_storage_bucket_iam_member" "android_public" {
  bucket = google_storage_bucket.android.name
  role   = "roles/storage.legacyObjectReader"
  member = "allUsers"
}
