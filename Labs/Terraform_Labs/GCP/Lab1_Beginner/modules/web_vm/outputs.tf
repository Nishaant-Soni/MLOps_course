output "name" {
  description = "Instance name."
  value       = google_compute_instance.this.name
}

output "zone" {
  description = "Instance zone."
  value       = google_compute_instance.this.zone
}

output "external_ip" {
  description = "Ephemeral public IP of the instance."
  value       = google_compute_instance.this.network_interface[0].access_config[0].nat_ip
}

output "internal_ip" {
  description = "Private IP of the instance inside the VPC."
  value       = google_compute_instance.this.network_interface[0].network_ip
}
