# Manual chat test (2026-12-21)

Five hand-picked prompts against a pod deployed from the public template
[`3x2zuskhxz`](https://console.runpod.io/hub/template/3x2zuskhxz?ref=nqca85x5) (v0.1.1, image
`ghcr.io/awolf81/runpod-glm-v53-flash:v0.1.1`, 2× RTX PRO 6000 Server Edition,
MTP), through [Open WebUI](https://github.com/open-webui/open-webui) on a laptop (see "Chat in the browser" in
[runpod-template.md](../../runpod-template.md)). Thinking on with `reasoning_effort: high` unless noted. Token counts,
times and speeds are the engine's own `done` lines. Open WebUI adds about 10K tokens of its own system prompt and tool
definitions to every chat, and sends extra small requests (title, tags, follow-ups) that are not counted here.

| # | Task | Output | Time | Speed | Verdict |
|---|---|---:|---:|---:|---|
| 1 | Maths: smallest n with n, n+1, n+2 each divisible by a square > 1 | 12,428 tokens | 59.7 s | 212.5 tok/s | **Correct** (48), with a full proof |
| 2 | Poem: 6 lines starting G, L, M, F, A, S, no letter "e" | 558 tokens | 3.1 s | 187.4 tok/s | **Almost**: letters right, one "e" ("unsurpassed") |
| 3 | Single-file HTML Snake game (gradient, speed-ups, high score, pause) | ~6,100 + ~2,800 tokens | 26.5 + 4.8 s | 231 / 662 tok/s | **Correct**, every requirement met |
| 4 | Cost estimate: $/M tokens at 230 tok/s, users needed for $2/M | not recorded | | | **Maths right**, on an unstated reading of the price |
| 5 | SVG: pelican on a bicycle in a data centre, carrying a server rack | 12,136 tokens | 47.6 s | 255.9 tok/s | **Good scene**, the pelican floats and the rack is hidden |

## 1. Maths

> Find the smallest positive integer n such that n, n+1 and n+2 are each divisible by a perfect square greater than 1.
> Show your reasoning and check the answer.

Answer 48 (48 = 16·3, 49 = 7², 50 = 2·25). The proof is sound: for n ≤ 46 only 4, 9 and 25 can divide the three
numbers, each divides at most one of them, so the six assignments are CRT systems; their smallest solutions (548,
124, 423, 774, 475, 350, all checked) are above 46, and 47 is prime. One slip in a side note: (242, 243, 244) is called
"famous" for three in a row; it is the start of the smallest run of *four* (245 = 5·7²).

## 2. Writing under a letter constraint

> Write a 6-line poem about graphics cards. The lines must start with the letters G, L, M, F, A, S in that order, and
> the whole poem must not contain the letter "e".

    Graphics cards hum, churning bits so fast,
    Loud fans spin as fury burns unsurpassed,
    Millions of dots now spark on my display,
    Frantic math runs all night and all day,
    Arcs of light bloom in worlds unknown,
    Silicon minds craft visions of my own.

The starting letters are right and it rhymes in pairs; one "e" slipped in ("unsurpassed"). At `high` the model judged
the task easy and thought for 558 tokens only; letter-level constraints are a known weak spot of token-based models.
A retry with "check every word letter by letter" or `xhigh` would likely fix it (not tried).

## 3. Code

> Write a single-file HTML page with a playable Snake game: arrow keys, the snake's colour shifts along a gradient
> from head to tail, speed increases every 5 apples, high score kept in localStorage, and a pause on the space bar.
> No external libraries.

[snake.html](snake.html) (the model's code without Open WebUI's artifact wrapper; JavaScript parses).
**[Play it on CodeSandbox](https://codesandbox.io/embed/w9lyck?view=editor+%2B+preview&module=%2Findex.html)** (code and preview side by side). All
requirements met: a two-turn input queue that blocks reversals, an HSL gradient head (green) to tail (violet), 130 ms a
step and 8 ms faster per 5 apples (minimum 55), localStorage with a fallback to Open WebUI's store, pause overlay. Done
with care: the tail moves away before the self-collision check, food never lands on the snake, the eyes follow the
direction. Minor: one immediate step after a long pause; placing food would loop forever on a full board (400 cells);
the colours use Open WebUI's CSS variables (plain fallback elsewhere). The second request (2,800 tokens at 662 tok/s)
is most likely Open WebUI writing the artifact: on code, MTP's drafts are almost always accepted.

## 4. An estimate with an ambiguous premise

> I rent 2× RTX PRO 6000 at $5.38/hour and get 230 tokens/s for one user. How much does a million output tokens
> cost me, and how many parallel users would I need to match $2 per million tokens? Explain briefly.

It read $5.38 as the price of each GPU ($10.76/hr) without saying so; on that reading the arithmetic is right ($13.00
per million, 6.5 users). With the pod's real price ($5.38/hr for both): $6.50 per million and 3.25 users, *if*
throughput grew with users. Its caveat that it does not is right, but it gave no figures. Measured on these pods (story
prompt, MTP): 160 / 221 / 260 / 283 tok/s in total at 1 / 2 / 3 / 4 streams, so at best about $5.28 per million with
4 users; $2 per million would need about 750 tok/s.

## 5. Drawing

> Generate an SVG of a pelican riding a bicycle through a data centre, carrying a server rack. Make it detailed.

[pelican-datacentre.html](pelican-datacentre.html) (the artifact), rendered in headless Chrome:

<img src="pelican-datacentre.png" width="700" alt="A pelican on an orange bicycle in a data centre, by GLM-5.3-Flash at reasoning effort high">

A convincing data centre: racks with LEDs, ceiling lights, cable trays, fibre cables, a warning sign and a terminal
readout ("rack_transfer.exe — IN PROGRESS · pedals: 94 RPM"). An expressive pelican (S-neck, frown, a pouch with two
fish tails) and a clean bike with a basket holding a switch. Weaker: the server rack on its back is almost hidden, and
the pelican floats above the bike with its legs barely visible. At `high` it used about a fifth of the tokens of the
`xhigh` pelicans in the main README (~68K tokens, 5-6 min).

## Notes for chatting through Open WebUI

- Thinking: set the parameter `reasoning_effort` (Admin Panel → Settings → Models → GLM-5.3-Flash → Erweiterte
  Parameter / Advanced Params) to `high`. A custom `chat_template_kwargs` parameter does not work: Open WebUI sends it
  as text and the engine ignores it. `medium` is not one of the checkpoint's levels and becomes Max.
- A downloaded chat page holds the artifact only as an iframe link; copy the artifact's code from the app instead.
