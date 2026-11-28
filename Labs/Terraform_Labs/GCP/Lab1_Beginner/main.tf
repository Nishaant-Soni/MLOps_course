# -----------------------------------------------------------------------------
# Main stack: a small "ML model host" on GCP.
#
#   VPC + subnet ─┬─ firewall: HTTP :80 from var.http_source_ranges
#                 └─ firewall: SSH :22 only from Google IAP
#   GCS buckets (for_each): raw / processed / models
#   models bucket ── model_card.json (written by Terraform)
#   service account ── read-only on the models bucket
#   module "web_vm" ── nginx VM that downloads the model card at boot and
#                      serves it on http://<ip>/model_card.json
# -----------------------------------------------------------------------------

locals {
  vm_tag = "${var.name_prefix}-web"
}

# --------------------------------- Network -----------------------------------

resource "google_compute_network" "vpc" {
  name                    = "${var.name_prefix}-vpc"
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "subnet" {
  name                     = "${var.name_prefix}-subnet"
  ip_cidr_range            = var.subnet_cidr
  region                   = var.region
  network                  = google_compute_network.vpc.id
  private_ip_google_access = true
}

resource "google_compute_firewall" "allow_http" {
  name          = "${var.name_prefix}-allow-http"
  network       = google_compute_network.vpc.id
  direction     = "INGRESS"
  source_ranges = var.http_source_ranges
  target_tags   = [local.vm_tag]

  allow {
    protocol = "tcp"
    ports    = ["80"]
  }
}

# SSH is only reachable through Identity-Aware Proxy (`gcloud compute ssh
# --tunnel-through-iap`), never directly from the internet.
resource "google_compute_firewall" "allow_ssh_iap" {
  name          = "${var.name_prefix}-allow-ssh-iap"
  network       = google_compute_network.vpc.id
  direction     = "INGRESS"
  source_ranges = ["35.235.240.0/20"]
  target_tags   = [local.vm_tag]

  allow {
    protocol = "tcp"
    ports    = ["22"]
  }
}

# --------------------------------- Storage -----------------------------------

resource "google_storage_bucket" "data" {
  for_each = var.data_buckets

  name          = "${var.project_id}-${var.name_prefix}-${each.key}"
  location      = var.region
  force_destroy = true

  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  versioning {
    enabled = each.value.versioning
  }

  # Only add a lifecycle rule when delete_after_days is set.
  dynamic "lifecycle_rule" {
    for_each = each.value.delete_after_days == null ? [] : [each.value.delete_after_days]
    content {
      condition {
        age = lifecycle_rule.value
      }
      action {
        type = "Delete"
      }
    }
  }

  labels = {
    stage = each.key
  }
}

resource "google_storage_bucket_object" "model_card" {
  bucket       = google_storage_bucket.data["models"].name
  name         = "model_card.json"
  content_type = "application/json"
  content = jsonencode({
    model_name  = "iris-classifier"
    version     = "1.0.0"
    framework   = "scikit-learn"
    environment = var.environment
    metrics     = { accuracy = 0.97 }
    buckets     = { for k, b in google_storage_bucket.data : k => b.url }
  })
}

# ------------------------------------ IAM ------------------------------------

resource "google_service_account" "vm" {
  account_id   = "${var.name_prefix}-vm"
  display_name = "Lab VM (read-only on models bucket)"
}

# Least privilege: the VM can read objects in the models bucket and nothing else.
resource "google_storage_bucket_iam_member" "vm_reads_models" {
  bucket = google_storage_bucket.data["models"].name
  role   = "roles/storage.objectViewer"
  member = google_service_account.vm.member
}

# ------------------------------------ VM -------------------------------------

module "web_vm" {
  source = "./modules/web_vm"

  name                  = "${var.name_prefix}-vm"
  machine_type          = var.machine_type
  zone                  = var.zone
  image                 = var.vm_image
  disk_size_gb          = var.disk_size_gb
  subnetwork_self_link  = google_compute_subnetwork.subnet.self_link
  network_tags          = [local.vm_tag]
  service_account_email = google_service_account.vm.email
  environment           = var.environment
  greeting              = "MLOps Terraform Lab - ${var.environment}"
  model_card_uri        = "gs://${google_storage_bucket.data["models"].name}/${google_storage_bucket_object.model_card.name}"

  labels = {
    role = "web"
  }

  # Grant access before the VM boots so its first download attempt can succeed.
  depends_on = [google_storage_bucket_iam_member.vm_reads_models]
}
