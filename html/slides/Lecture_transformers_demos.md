---
theme: default
layout: full
title: "NNDS 2026 — Attention and the transformer: interactive demos"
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

<!-- Written by Claude (2026-10-28): demos for Lecture_transformers.tex, in lecture
     order. GPT-2 data from scripts/make_gpt2_attention.py. RoPE and the mask/ALiBi
     explorer moved to Lecture_modern_transformers_demos.md on 2026-12-03. -->

<BeamerTitle lecture="Attention and the transformer" subtitle="Interactive demos" />

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
import GPT2Heads from '../components/GPT2Heads.vue'
</script>

<BeamerFrame title="The 144 heads of GPT-2">

GPT-2 (small) has 12 layers with 12 heads each. Pick a sentence and a head, then hover a row to see where that token attends.

<GPT2Heads />

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
import InductionHeads from '../components/InductionHeads.vue'
</script>

<BeamerFrame title="Induction heads">

GPT-2 (small) reads fifteen random tokens twice. Pick a token and a head to see where the head attends from that token ([Olsson et al., 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)).

<InductionHeads />

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
import RaspPlayground from '../components/RaspPlayground.vue'
</script>

<BeamerFrame title="Thinking like a transformer (RASP)">

In RASP, a small language that maps to transformers, <code>select</code> builds an attention pattern, <code>aggregate</code> reads values through it, and elementwise operations are MLPs.

<RaspPlayground />

<div class="research-note">

Weiss et al. (2021), [Thinking like transformers](https://arxiv.org/abs/2106.06981); more programs in the [RASP guide](https://sidn.baulab.info/rasp/) and [interactive notebook](https://srush.github.io/raspy/).

</div>

</BeamerFrame>
