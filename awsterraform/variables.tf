variable "region" {
  default = "us-west-2"
}

variable "cluster_name" {
  default = "llm-bench"
}

variable "tags" {
  default = {
    Project = "llm-inference-benchmark"
    Owner   = "ruthvikg"
  }
}
