# Engine fixes on top of the experiment's patch stack

The build copies these after Mia's patches (`ENGINE_PATCHES_REPO`), so they apply last, in name order.

- `0097-glm-tp2-no-solo-into-short-pair-tail.patch`: with TP=2 prompt pairs on, a prompt whose last step had
  2,049–2,303 tokens left (for example 59,596 = 7 × 8,192 + 2,252, or 2,200) stopped both ranks with `BadChunk`. Found on
  the 2026-12-20 pod test; reported upstream is still to do.
