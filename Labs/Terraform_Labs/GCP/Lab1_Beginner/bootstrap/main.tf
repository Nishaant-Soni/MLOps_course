# -----------------------------------------------------------------------------
# Bootstrap stack (run ONCE, before the main stack).
#
# Solves the chicken-and-egg problem of remote state: the main stack stores its
# state in a GCS bucket, but that bucket has to exist before `terraform init`
# can use it. This small stack keeps its own state locally and creates:
#   1. the Google APIs the lab needs (Compute, IAM, Storage)
#   2. a versioned GCS bucket that holds the main stack's terraform.tfstate
# -----------------------------------------------------------------------------

terraform {
  required_version = ">= 1.5.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  required_apis = [
    "compute.googleapis.com",
    "iam.googleapis.com",
    "storage.googleapis.com",
    "cloudresourcemanager.googleapis.com",
  ]
}

resource "google_project_service" "apis" {
  for_each = toset(local.required_apis)

  service = each.value

  # Leave the APIs on when this stack is destroyed; other work in the project
  # may depend on them.
  disable_on_destroy = false
}

resource "google_storage_bucket" "tf_state" {
  name     = "${var.project_id}-tfstate"
  location = var.region

  # Versioning keeps every previous state file, so a bad apply can be rolled back.
  versioning {
    enabled = true
  }

  # Keep only the 10 most recent non-current state versions.
  lifecycle_rule {
    condition {
      num_newer_versions = 10
      with_state         = "ARCHIVED"
    }
    action {
      type = "Delete"
    }
  }

  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  # Set to true only when you are tearing the whole lab down (see README).
  force_destroy = var.allow_state_bucket_destroy

  labels = {
    purpose    = "terraform-state"
    managed-by = "terraform"
  }

  depends_on = [google_project_service.apis]
}
