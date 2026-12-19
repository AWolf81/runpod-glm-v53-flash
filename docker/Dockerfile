# syntax=docker/dockerfile:1.7
#
# Thin RunPod stage on top of Mia's unchanged recipe image.
#
# "recipe" is not a registry image: docker-bake.hcl builds Mia's docker/Dockerfile
# (target "recipe") and passes the result in as a named build context.
# third_party/recipe/ holds files the workflow copies out of the recipe checkout
# (licences, chat template); the recipe's own .dockerignore keeps them out of its context.

FROM recipe

ARG HF_HUB_VERSION
ARG RECIPE_COMMIT
ARG TF_REF
ARG PATCHES_HASH
ARG IMAGE_TAG=dev

# Runs as root: RunPod mounts /workspace as root, and the entrypoint starts sshd.
USER root

# The recipe's runtime image has no Python. python3 runs the entrypoint's helpers; the hf CLI
# gets its own venv. openssh-server for optional SSH, curl for the health checks.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      python3 python3-venv ca-certificates curl openssh-server procps \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/hf \
 && /opt/hf/bin/pip install --no-cache-dir "huggingface_hub[hf_xet]==${HF_HUB_VERSION}" \
 && ln -s /opt/hf/bin/hf /usr/local/bin/hf

# Licences and credits of everything in the image (PRD section 7). The engine's own
# (TensorFold, xgrammar, codecs) are in /opt/tensorfold/LICENSES from the recipe build.
COPY LICENSE THIRD_PARTY.md /opt/runpod/licenses/
COPY third_party/recipe/LICENSE third_party/recipe/NOTICE.md third_party/recipe/CREDITS.md /opt/runpod/licenses/recipe/
COPY third_party/recipe/templates/ /opt/runpod/templates/
# EXPERIMENT: licence and credits of the engine patch stack (Mia's 1210 Spark recipe, Apache-2.0)
COPY third_party/patches/ /opt/runpod/licenses/patches/

COPY pins.env /opt/runpod/pins.env
COPY entrypoint.sh /opt/runpod/entrypoint.sh
RUN chmod 755 /opt/runpod/entrypoint.sh \
 && printf 'IMAGE_TAG=%s\nRECIPE_COMMIT=%s\nTF_REF=%s\nPATCHES_HASH=%s\n' \
      "${IMAGE_TAG}" "${RECIPE_COMMIT}" "${TF_REF}" "${PATCHES_HASH}" > /opt/runpod/build-info \
 && tensorfold-native --version

ENV PORT=8000 \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1

EXPOSE 8000
ENTRYPOINT ["/opt/runpod/entrypoint.sh"]
CMD []
