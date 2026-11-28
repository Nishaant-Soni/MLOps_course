# -----------------------------------------------------------------------------
# Reusable module: one Compute Engine VM that boots, installs nginx and serves
# a status page plus the model card it downloads from a GCS bucket.
# Call it more than once (with different names) to get more servers.
# -----------------------------------------------------------------------------

resource "google_compute_instance" "this" {
  name         = var.name
  machine_type = var.machine_type
  zone         = var.zone
  tags         = var.network_tags
  labels       = var.labels

  boot_disk {
    initialize_params {
      image = var.image
      size  = var.disk_size_gb
      type  = "pd-standard"
    }
  }

  network_interface {
    subnetwork = var.subnetwork_self_link

    # An empty access_config block gives the VM an ephemeral public IP.
    access_config {}
  }

  # The VM runs as a dedicated, least-privilege service account rather than
  # the project's default Compute service account (which has Editor).
  service_account {
    email  = var.service_account_email
    scopes = ["cloud-platform"]
  }

  metadata = {
    enable-oslogin = "TRUE"
  }

  metadata_startup_script = templatefile("${path.module}/startup.sh.tftpl", {
    environment     = var.environment
    model_card_uri  = var.model_card_uri
    server_greeting = var.greeting
  })

  shielded_instance_config {
    enable_secure_boot          = true
    enable_vtpm                 = true
    enable_integrity_monitoring = true
  }

  # Lets Terraform stop the VM to change machine_type in place
  # instead of failing the apply.
  allow_stopping_for_update = true
}
