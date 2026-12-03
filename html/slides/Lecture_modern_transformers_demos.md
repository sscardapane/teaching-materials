---
theme: default
layout: full
title: "NNDS 2026 — Modern transformers: interactive demos"
css: unocss
fonts:
  sans: 'Fira Sans'
  mono: 'Fira Mono'
colorSchema: light
routerMode: hash
---

<style>@import '../styles/index.css';</style>

<script setup>
import BeamerTitle from '../components/BeamerTitle.vue'
</script>

<!-- Written by Claude (2026-12-03): demos for Lecture_modern_transformers.tex, in
     lecture order. RoPE and the ALiBi masks moved here from the Transformer demos
     when relative positional embeddings moved to this deck. -->

<BeamerTitle lecture="Modern transformers" subtitle="Interactive demos" />

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
import RopeDial from '../components/RopeDial.vue'
</script>

<BeamerFrame title="Rotary positional embeddings">

RoPE rotates each pair of components of a query and a key by an angle proportional to its position. Move the two positions, or shift both together.

<RopeDial />

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
import MaskExplorer from '../components/MaskExplorer.vue'
</script>

<BeamerFrame title="Masks and positional biases">

The attention weights of one head. With all scores equal, only the mask and the ALiBi penalty decide where each token looks; with random queries and keys, content and position compete.

<MaskExplorer />

</BeamerFrame>
