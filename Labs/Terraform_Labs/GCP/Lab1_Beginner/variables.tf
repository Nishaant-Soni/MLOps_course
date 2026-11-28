# ----------------------------- Project & location -----------------------------

variable "project_id" {
  description = "GCP project ID to deploy into."
  type        = string
}

variable "region" {
  description = "Region for the subnet and buckets."
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "Zone for the VM. Must be inside var.region."
  type        = string
  default     = "us-central1-a"

  validation {
    condition     = startswith(var.zone, var.region)
    error_message = "zone must be inside region (e.g. us-central1-a for us-central1)."
  }
}

# --------------------------------- Naming -------------------------------------

variable "name_prefix" {
  description = "Prefix for every resource name."
  type        = string
  default     = "mlops-tf-lab"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,20}$", var.name_prefix))
    error_message = "name_prefix must be 3-21 chars of lowercase letters, digits or hyphens, starting with a letter."
  }
}

variable "environment" {
  description = "Deployment environment."
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of: dev, staging, prod."
  }
}

variable "owner" {
  description = "Value of the `owner` label on every resource (lowercase, no spaces)."
  type        = string
  default     = "mlops-student"
}

# -------------------------------- Network -------------------------------------

variable "subnet_cidr" {
  description = "IP range of the lab subnet."
  type        = string
  default     = "10.10.0.0/24"

  validation {
    condition     = can(cidrhost(var.subnet_cidr, 0))
    error_message = "subnet_cidr must be a valid CIDR block, e.g. 10.10.0.0/24."
  }
}

variable "http_source_ranges" {
  description = "CIDR ranges allowed to reach the web server on port 80. Narrow this to your own IP (x.x.x.x/32) for a tighter setup."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

# ---------------------------------- VM ----------------------------------------

variable "machine_type" {
  description = "VM machine type. Restricted to small, cheap types for the lab."
  type        = string
  default     = "e2-micro"

  validation {
    condition     = contains(["e2-micro", "e2-small", "e2-medium"], var.machine_type)
    error_message = "machine_type must be e2-micro, e2-small or e2-medium (keeps lab costs low)."
  }
}

variable "vm_image" {
  description = "Boot image for the VM."
  type        = string
  default     = "debian-cloud/debian-12"
}

variable "disk_size_gb" {
  description = "Boot disk size in GB."
  type        = number
  default     = 12

  validation {
    condition     = var.disk_size_gb >= 10 && var.disk_size_gb <= 30
    error_message = "disk_size_gb must be between 10 and 30."
  }
}

# -------------------------------- Storage -------------------------------------

variable "data_buckets" {
  description = <<-EOT
    ML data buckets to create, keyed by short name. Each one gets
    "<project_id>-<name_prefix>-<key>" as its name.
      versioning         - keep old object versions
      delete_after_days  - lifecycle rule that deletes objects after N days (null = never)
  EOT
  type = map(object({
    versioning        = bool
    delete_after_days = optional(number)
  }))
  default = {
    raw       = { versioning = false, delete_after_days = 30 }
    processed = { versioning = false, delete_after_days = 90 }
    models    = { versioning = true }
  }

  validation {
    condition     = contains(keys(var.data_buckets), "models")
    error_message = "data_buckets must include a \"models\" bucket; the VM reads its model card from it."
  }
}
