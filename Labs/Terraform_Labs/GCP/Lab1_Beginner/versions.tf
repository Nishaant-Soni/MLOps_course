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
  zone    = var.zone

  # Every resource that supports labels gets these automatically.
  default_labels = {
    project     = var.name_prefix
    environment = var.environment
    owner       = var.owner
    managed-by  = "terraform"
  }
}
