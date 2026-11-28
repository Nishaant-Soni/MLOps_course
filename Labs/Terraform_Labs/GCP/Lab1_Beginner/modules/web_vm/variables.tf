variable "name" {
  description = "Instance name."
  type        = string
}

variable "machine_type" {
  description = "Compute Engine machine type."
  type        = string
}

variable "zone" {
  description = "Zone to create the instance in."
  type        = string
}

variable "image" {
  description = "Boot image, e.g. debian-cloud/debian-12."
  type        = string
}

variable "disk_size_gb" {
  description = "Boot disk size in GB."
  type        = number
}

variable "subnetwork_self_link" {
  description = "Self link of the subnet the VM attaches to."
  type        = string
}

variable "network_tags" {
  description = "Network tags; firewall rules target these."
  type        = list(string)
  default     = []
}

variable "service_account_email" {
  description = "Service account the VM runs as."
  type        = string
}

variable "labels" {
  description = "Labels applied to the instance."
  type        = map(string)
  default     = {}
}

variable "environment" {
  description = "Environment name shown on the status page."
  type        = string
}

variable "model_card_uri" {
  description = "gs:// URI of the model card JSON the VM downloads at boot."
  type        = string
}

variable "greeting" {
  description = "Text shown as the heading of the status page."
  type        = string
}
