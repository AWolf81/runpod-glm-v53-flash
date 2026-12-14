# Two images in one bake:
#   recipe  - Mia's docker/Dockerfile, unchanged, from the checkout in ./recipe
#   runpod  - our thin stage (docker/Dockerfile) on top of it; this is what gets pushed
#
# Pins come from pins.env; the workflow exports them as environment variables.
# Local build (needs ~40 GiB of disk, no GPU):
#   git clone https://github.com/$RECIPE_REPO recipe && git -C recipe checkout $RECIPE_COMMIT
#   set -a; . ./pins.env; set +a; docker buildx bake --load runpod

variable "REGISTRY_IMAGE" { default = "ghcr.io/awolf81/runpod-glm-v53-flash" }
variable "IMAGE_TAG"      { default = "dev" }
variable "VERSION_TAG"    { default = "" }
variable "RECIPE_COMMIT"  { default = "" }
variable "TF_REF"         { default = "" }
variable "HF_HUB_VERSION" { default = "" }

# Build args for Mia's Dockerfile, as in her scripts/config.sh, with two deliberate changes:
#   ZIG_CPU=x86_64_v3  instead of native, so the image runs on RunPod's CPUs (PRD 5.1)
#   TOOLS=1            kept for the first image (tf-cuda-test for debugging on the pod)
variable "ZIG_CPU"    { default = "x86_64_v3" }
variable "TOOLS"      { default = "1" }
variable "SM"         { default = "120" }
variable "WITH_VIDEO" { default = "0" }

group "default" { targets = ["runpod"] }

target "recipe" {
  context    = "recipe"
  dockerfile = "docker/Dockerfile"
  args = {
    TF_REF     = TF_REF
    ZIG_CPU    = ZIG_CPU
    TOOLS      = TOOLS
    SM         = SM
    WITH_VIDEO = WITH_VIDEO
  }
  platforms = ["linux/amd64"]
}

target "runpod" {
  context    = "."
  dockerfile = "docker/Dockerfile"
  contexts = {
    recipe     = "target:recipe"
    recipe-src = "recipe"
  }
  args = {
    HF_HUB_VERSION = HF_HUB_VERSION
    RECIPE_COMMIT  = RECIPE_COMMIT
    TF_REF         = TF_REF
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
  }
}
