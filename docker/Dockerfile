# syntax=docker/dockerfile:1.7
#
# Thin RunPod stage on top of Mia's unchanged recipe image.
#
# "recipe" is not a registry image: docker-bake.hcl builds Mia's docker/Dockerfile
# (target "recipe") and passes the result in as a named build context.

FROM recipe

ARG HF_HUB_VERSION
ARG RECIPE_COMMIT
ARG TF_REF
ARG IMAGE_TAG=dev

# Runs as root: RunPod mounts /workspace as root, and the entrypoint starts sshd.
USER root

# hf CLI for the weights (own venv, so nothing in the recipe image's Python changes),
# openssh-server for optional SSH, jq/curl for the checks in entrypoint.sh.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      python3 python3-venv ca-certificates curl jq openssh-server procps \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/hf \
 && /opt/hf/bin/pip install --no-cache-dir "huggingface_hub[hf_xet]==${HF_HUB_VERSION}" \
 && ln -s /opt/hf/bin/hf /usr/local/bin/hf

# Licences and credits of everything in the image (PRD section 7)
COPY LICENSE THIRD_PARTY.md /opt/runpod/licenses/
COPY --from=recipe-src LICENSE /opt/runpod/licenses/recipe/LICENSE
COPY --from=recipe-src NOTICE.md /opt/runpod/licenses/recipe/NOTICE.md
COPY --from=recipe-src CREDITS.md /opt/runpod/licenses/recipe/CREDITS.md

COPY pins.env /opt/runpod/pins.env
COPY entrypoint.sh /opt/runpod/entrypoint.sh
RUN chmod 755 /opt/runpod/entrypoint.sh \
 && printf 'IMAGE_TAG=%s\nRECIPE_COMMIT=%s\nTF_REF=%s\n' "${IMAGE_TAG}" "${RECIPE_COMMIT}" "${TF_REF}" \
      > /opt/runpod/build-info

ENV PORT=8000 \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1

EXPOSE 8000
ENTRYPOINT ["/opt/runpod/entrypoint.sh"]
CMD []
