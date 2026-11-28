variable "project_id" {
  description = "GCP project ID that will host the lab."
  type        = string
}

variable "region" {
  description = "Region for the Terraform state bucket."
  type        = string
  default     = "us-central1"
}

variable "allow_state_bucket_destroy" {
  description = "Allow `terraform destroy` to delete the state bucket even if it still holds state files."
  type        = bool
  default     = false
}
