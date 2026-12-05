# The devbox (a VM in another project, marcia-devbox) reaches two buckets here as its own
# service account. There's no key: programs on the VM get the account's tokens from the
# metadata server, so `gcloud storage` and the client libraries just work there. The devbox
# is treated as untrusted (anything running on it, agents included, has these permissions),
# so it gets only what working there needs:
#
#   - recordings: read everything; create, replace and delete only under labels/ (the same
#     split as `just sync-recordings` from a laptop). raw/ can't be recorded again, so it
#     stays read-only.
#   - archive: read only. The fetcher is its only writer.
#
# Leaving devbox_service_account empty removes all of it.

locals {
  devbox_member = var.devbox_service_account == "" ? [] : ["serviceAccount:${var.devbox_service_account}"]
}

# List and download the whole bucket. (Listing is checked against the bucket, not object
# names, so it can't carry the labels/ condition below.)
resource "google_storage_bucket_iam_member" "devbox_recordings_read" {
  for_each = toset(local.devbox_member)
  bucket   = google_storage_bucket.recordings.name
  role     = "roles/storage.objectViewer"
  member   = each.value
}

resource "google_storage_bucket_iam_member" "devbox_recordings_labels" {
  for_each = toset(local.devbox_member)
  bucket   = google_storage_bucket.recordings.name
  role     = "roles/storage.objectUser"
  member   = each.value

  condition {
    title      = "labels-only"
    expression = "resource.name.startsWith(\"projects/_/buckets/${google_storage_bucket.recordings.name}/objects/labels/\")"
  }
}

resource "google_storage_bucket_iam_member" "devbox_archive_read" {
  for_each = toset(local.devbox_member)
  bucket   = google_storage_bucket.archive.name
  role     = "roles/storage.objectViewer"
  member   = each.value
}
