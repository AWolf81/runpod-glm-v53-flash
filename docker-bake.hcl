# Two images in one bake:
#   recipe  - Mia's docker/Dockerfile, unchanged, from the checkout in ./recipe
#   runpod  - our thin stage (docker/Dockerfile) on top of it; this is what gets pushed
#
# Our pins come from pins.env; TF_REPO, ZIG_VERSION, ZIG_SHA256 and SM from the recipe's
# scripts/config.sh; PATCHES_HASH from its `scripts/prepare.sh --label`. The workflow exports
# them all. Local build (needs ~40 GiB of disk, no GPU): see README.md.

variable "REGISTRY_IMAGE" { default = "ghcr.io/awolf81/runpod-glm-v53-flash" }
variable "IMAGE_TAG"      { default = "dev" }
variable "VERSION_TAG"    { default = "" }
variable "RECIPE_COMMIT"  { default = "" }
variable "HF_HUB_VERSION" { default = "" }

# From the recipe's scripts/config.sh
variable "TF_REPO"      { default = "" }
variable "TF_REF"       { default = "" }
variable "ZIG_VERSION"  { default = "" }
variable "ZIG_SHA256"   { default = "" }
variable "SM"           { default = "120" }
variable "PATCHES_HASH" { default = "dev" }

# Deliberate differences from Mia's start.sh build:
#   ZIG_CPU=x86_64_v3  instead of native, so the image runs on RunPod's CPUs (PRD 5.1)
#   TOOLS=1            kept for the first image (tf-cuda-test for debugging on the pod)
variable "ZIG_CPU"    { default = "x86_64_v3" }
variable "TOOLS"      { default = "1" }
variable "WITH_VIDEO" { default = "0" }

group "default" { targets = ["runpod"] }

target "recipe" {
  context    = "recipe"
  dockerfile = "docker/Dockerfile"
  args = {
    TF_REPO      = TF_REPO
    TF_REF       = TF_REF
    ZIG_VERSION  = ZIG_VERSION
    ZIG_SHA256   = ZIG_SHA256
    SM           = SM
    PATCHES_HASH = PATCHES_HASH
    ZIG_CPU      = ZIG_CPU
    TOOLS        = TOOLS
    WITH_VIDEO   = WITH_VIDEO
  }
  labels    = { "tf.patches" = PATCHES_HASH }
  platforms = ["linux/amd64"]
}

target "runpod" {
  context    = "."
  dockerfile = "docker/Dockerfile"
  contexts = {
    recipe = "target:recipe"
  }
  args = {
    HF_HUB_VERSION = HF_HUB_VERSION
    RECIPE_COMMIT  = RECIPE_COMMIT
    TF_REF         = TF_REF
    PATCHES_HASH   = PATCHES_HASH
    IMAGE_TAG      = IMAGE_TAG
  }
  # Never :latest. The template always names the pin tag.
  tags = compact([
    "${REGISTRY_IMAGE}:${IMAGE_TAG}",
    VERSION_TAG != "" ? "${REGISTRY_IMAGE}:${VERSION_TAG}" : "",
  ])
  platforms = ["linux/amd64"]
  labels = {
    "org.opencontainers.image.source"      = "https://github.com/AWolf81/runpod-glm-v53-flash"
    "org.opencontainers.image.description" = "GLM-5.3-Flash on 2x RTX PRO 6000 (TensorFold, Mia's recipe) for RunPod Pods"
    "org.opencontainers.image.licenses"    = "MIT AND Apache-2.0"
    "tf.patches"                           = PATCHES_HASH
  }
}
