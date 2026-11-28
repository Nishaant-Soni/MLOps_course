output "vm_name" {
  description = "Name of the web VM."
  value       = module.web_vm.name
}

output "vm_external_ip" {
  description = "Public IP of the web VM."
  value       = module.web_vm.external_ip
}

output "web_url" {
  description = "Status page served by nginx on the VM."
  value       = "http://${module.web_vm.external_ip}"
}

output "model_card_url" {
  description = "Model card the VM downloaded from the models bucket."
  value       = "http://${module.web_vm.external_ip}/model_card.json"
}

output "bucket_urls" {
  description = "gs:// URL of each data bucket, keyed by stage."
  value       = { for k, b in google_storage_bucket.data : k => b.url }
}

output "vm_service_account" {
  description = "Service account the VM runs as."
  value       = google_service_account.vm.email
}

output "ssh_command" {
  description = "SSH into the VM through Identity-Aware Proxy."
  value       = "gcloud compute ssh ${module.web_vm.name} --zone ${module.web_vm.zone} --tunnel-through-iap --project ${var.project_id}"
}
