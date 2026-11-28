output "state_bucket" {
  description = "Name of the bucket that stores the main stack's state. Put this in ../backend.hcl."
  value       = google_storage_bucket.tf_state.name
}

output "enabled_apis" {
  description = "APIs enabled by the bootstrap stack."
  value       = sort([for s in google_project_service.apis : s.service])
}
