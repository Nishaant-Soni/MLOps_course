# Remote state: terraform.tfstate lives in a versioned GCS bucket (created by
# ./bootstrap) instead of on your laptop. GCS also provides state locking, so
# two people running `apply` at once cannot corrupt the state.
#
# The bucket name is supplied at init time so this file stays project-agnostic:
#   terraform init -backend-config=backend.hcl
terraform {
  backend "gcs" {}
}
