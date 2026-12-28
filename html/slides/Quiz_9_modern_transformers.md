---
theme: default
layout: full
title: "NNDS 2026 — Self-evaluation quiz 9: Modern transformers"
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

<!-- Written by Claude (2026-12-28): self-evaluation quiz for
     Lecture_modern_transformers.tex, following Quiz_7_transformers.md. Only
     what was done in class: no optional slides, no sliding-window attention
     (Simone, 2026-12-28). -->

<BeamerTitle lecture="Self-evaluation quiz" subtitle="9. Modern transformers" />

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="How this quiz works">

There are 10 questions in total, each graded 1 to 3 stars based on expected difficulty. They do not cover the slides marked as optional, nor sliding-window attention. Question 8 is optional: it asks you to compute the memory of a KV cache.

<p>You can retry a question as many times as you like, or ask for the solution. Every solution comes with an explanation.</p>

<div class="definition-box">

The quiz is **not graded**. Your answers are stored only in this browser, and the last slide summarizes them. Question 10 runs Python inside the page, so its first run needs a network connection.

</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`Prefill processes all the tokens of the prompt in one parallel pass.`, correct: true },
  { text: String.raw`Decode generates all the new tokens in one parallel pass.` },
  { text: String.raw`The next token is predicted from the average of all the output rows.` },
  { text: String.raw`The next token is predicted from the last output row.`, correct: true },
  { text: String.raw`Attention is the only part of the block that mixes different tokens.`, correct: true },
  { text: String.raw`The MLP of the block mixes different tokens.` },
]
</script>

<BeamerFrame title="1 · Prefill and decode  ★">

A decoder transformer language model answers a prompt of $T$ tokens. Which statements are true?

<QuizChoice id="9-q1" :options="options" multiple :columns="2">
<template #explanation>

Decode runs one pass for every new token, because each token is part of the input of the next pass. Norms, projections and the MLP act on each row separately. See [Prefill and decode](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=3).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`Without a cache, the time of a decode step is quadratic in $t$.`, correct: true },
  { text: String.raw`With a cache, the time of a decode step is linear in $t$.`, correct: true },
  { text: String.raw`With a cache, the time of a decode step does not depend on $t$.` },
  { text: String.raw`We must also store the queries of the past tokens.` },
  { text: String.raw`The output for token $t$ is the same with and without a cache.`, correct: true },
  { text: String.raw`The cache would work in the same way without the causal mask.` },
]
</script>

<BeamerFrame title="2 · The KV cache  ★★">

We decode token $t$ with a causal transformer. Which statements are true?

<QuizChoice id="9-q2" :options="options" multiple :columns="2">
<template #explanation>

With a cache, a step costs $\mathcal{O}(D^2+tD)$ per layer instead of $\mathcal{O}(tD^2+t^2D)$: the new query is still compared with $t$ keys. Without the causal mask, a new token would change the past rows, and their keys and values in the next layers. See [The cost of one layer](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=4), [The KV cache](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=5) and [Decoding with a KV cache](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=6).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="3 · RMSNorm by hand  ★">

We apply RMSNorm to $\mathbf{z}=(1,7)$, with gain $\boldsymbol{\gamma}=(1,2)$ and $\varepsilon=0$. What is the **second** element of the output?

<QuizInput id="9-q3" kind="number" :expected="2.8" :tolerance="0.001" solution="$2.8$">
<template #explanation>

The denominator is $\sqrt{(1+49)/2}=5$, so the output is $(1,2)\odot(1,7)/5=(0.2,\;2.8)$. LayerNorm would also subtract the mean, which is $4$: with the same gain and no bias, it gives $(1,2)\odot(-3,3)/3=(-1,2)$. See [RMSNorm](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=8).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`The queries and the keys are rotated, the values are not.`, correct: true },
  { text: String.raw`It is added once to $\mathbf{X}$, before the first block.` },
  { text: String.raw`The positions enter the score only through $t'-t$.`, correct: true },
  { text: String.raw`The frequencies are trained with the rest of the model.` },
  { text: String.raw`The rotation changes the norm of the queries.` },
  { text: String.raw`Pairs that rotate slowly help to separate distant tokens.`, correct: true },
]
</script>

<BeamerFrame title="4 · Rotary positional embeddings  ★★">

Which statements about RoPE are true?

<QuizChoice id="9-q4" :options="options" multiple :columns="2">
<template #explanation>

RoPE is applied inside every attention layer and has no parameters. A rotation keeps the norm, and $\mathbf{R}_t^\top\mathbf{R}_{t'}=\mathbf{R}_{t'-t}$, so only the difference between the positions is left in the score. See [Rotary positional embeddings](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=12), [RoPE for all pairs](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=14) and [RoPE in code](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=15).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`The normalizations come before the attention and before the MLP.`, correct: true },
  { text: String.raw`The normalizations subtract the mean of each token.` },
  { text: String.raw`Positional embeddings are added to the input of every block.` },
  { text: String.raw`In SwiGLU, a second projection of the input acts as a gate.`, correct: true },
  { text: String.raw`To keep $8D^2$ parameters, SwiGLU uses a hidden size below $4D$.`, correct: true },
  { text: String.raw`The gate of SwiGLU mixes different tokens.` },
]
</script>

<BeamerFrame title="5 · Inside a modern block  ★★">

Consider a modern transformer block with RMSNorm, RoPE and a SwiGLU MLP. Which statements are true?

<QuizChoice id="9-q5b" :options="options" multiple :columns="2">
<template #explanation>

RMSNorm only divides by the norm. RoPE adds nothing to the input: it rotates queries and keys inside the attention. SwiGLU has three matrices instead of two, so $M\approx\frac{2}{3}\cdot4D$ keeps the $8D^2$ parameters of the original MLP. See [RMSNorm](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=8), [SwiGLU](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=22) and [One modern block](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=42).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`In ALiBi, heads with a large slope focus on nearby tokens.`, correct: true },
  { text: String.raw`The slopes of ALiBi are trained with the rest of the model.` },
  { text: String.raw`ALiBi rotates the queries and the keys.` },
  { text: String.raw`A causal model can learn the positions without positional embeddings.`, correct: true },
  { text: String.raw`An encoder without positional embeddings is permutation equivariant.`, correct: true },
  { text: String.raw`NoPE replaces the causal mask with a penalty on the distance.` },
]
</script>

<BeamerFrame title="6 · ALiBi and NoPE  ★★">

Which statements are true?

<QuizChoice id="9-q6" :options="options" multiple :columns="2">
<template #explanation>

ALiBi subtracts $m_i\,(t-t')$ from the scores, with a fixed slope $m_i$ for each head. NoPE only keeps the causal mask: token $t$ attends to exactly $t+1$ tokens, and later layers can read the position from this. An encoder has no mask, so this information is missing. See [ALiBi](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=16), [Visualizing ALiBi](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=17) and [NoPE](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=18).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="7 · Active parameters  ★★">

We replace the MLP of a block with a sparse mixture of $E=8$ SwiGLU experts, and select the top $k=2$ for each token. Each expert has $D=1000$, hidden size $M=2000$ and no biases. Ignoring the router, how many **millions** of parameters are active for each token?

<QuizInput id="9-q7" kind="number" :expected="12" :tolerance="0" solution="$12$">
<template #explanation>

A SwiGLU layer has three matrices ($\mathbf{W}_u$, $\mathbf{W}_g$ and $\mathbf{W}_o$), so an expert has $3DM=6$ million parameters. With $k=2$, each token uses $12$ million, out of a total of $8\cdot6=48$ million. See [SwiGLU](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=22) and [Sparse MoE](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=23).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="8 · Memory of the KV cache (optional)  ★★">

A model has $N=50$ layers and $D=2000$, and stores each number in $2$ bytes. Its weights take $5$ GB of a GPU with $24$ GB. How many sequences of $T=5000$ tokens can we keep in the cache at the same time? (Use $1$ GB $=10^9$ bytes, and ignore any other use of the memory.)

<QuizInput id="9-q8" kind="number" :expected="9" :tolerance="0" solution="$9$">
<template #explanation>

Every token stores a key and a value of size $D$ in each layer. One sequence needs $2\cdot N\cdot D\cdot T\cdot b=2\cdot50\cdot2000\cdot5000\cdot2=2\cdot10^9$ bytes, or $2$ GB. The free memory is $24-5=19$ GB, which is enough for $9$ sequences. See [How large is the KV cache?](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=30).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="9 · Attention in two chunks  ★★★">

For one query, online softmax has processed two chunks of keys and values (the values are scalars):

$$
(m_A,\ell_A,o_A)=(\ln 2,\;1.5,\;4) \,,\qquad (m_B,\ell_B,o_B)=(\ln 4,\;1,\;5) \,.
$$

What is the output of the attention for this query, over both chunks?

<QuizInput id="9-q9" kind="number" :expected="4" :tolerance="0.001" solution="$4$">
<template #explanation>

The new maximum is $m=\ln4$, so chunk $A$ is rescaled by $e^{\ln2-\ln4}=1/2$ and chunk $B$ by $1$. This gives $\ell=0.75+1=1.75$ and $o=2+5=7$, and the output is $7/1.75=4$. For example, chunk $A$ could have scores $(\ln2,0)$ and values $(3,2)$, chunk $B$ score $\ln4$ and value $5$: the usual softmax gives $(2\cdot3+1\cdot2+4\cdot5)/7=4$. See [Online softmax](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=40).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const initialCode = [
  'import numpy as np',
  'def decode_step(x, K, V, Wq, Wk, Wv):',
  '    # x: (D,) new token. K: (t, Dk), V: (t, Dv) past keys and values',
  '    # Returns h: (Dv,), and the updated K: (t+1, Dk), V: (t+1, Dv)',
  '    ...',
].join('\n')
const tests = String.raw`
import numpy as np
_rng = np.random.default_rng(0)
for _T, _D, _Dk, _Dv in [(1, 4, 2, 3), (6, 8, 4, 3), (12, 16, 8, 5)]:
    _X = _rng.normal(size=(_T, _D))
    _Wq, _Wk = _rng.normal(size=(_D, _Dk)), _rng.normal(size=(_D, _Dk))
    _Wv = _rng.normal(size=(_D, _Dv))
    _K, _V = np.zeros((0, _Dk)), np.zeros((0, _Dv))
    for _t in range(_T):
        _out = decode_step(_X[_t].copy(), _K.copy(), _V.copy(), _Wq, _Wk, _Wv)
        assert _out is not None, "the function returns None"
        assert isinstance(_out, tuple) and len(_out) == 3, "return three values: h, K and V"
        _h, _K, _V = _out
        _rK, _rV = _X[:_t + 1] @ _Wk, _X[:_t + 1] @ _Wv
        assert np.shape(_K) == _rK.shape, f"with {_t} past tokens: expected K of shape {_rK.shape}, got {np.shape(_K)}"
        assert np.shape(_V) == _rV.shape, f"with {_t} past tokens: expected V of shape {_rV.shape}, got {np.shape(_V)}"
        assert np.allclose(_K, _rK) and np.allclose(_V, _rV), "the new key and value must be the last rows of K and V"
        assert np.shape(_h) == (_Dv,), f"expected h of shape ({_Dv},), got {np.shape(_h)}"
        _s = _rK @ (_X[_t] @ _Wq) / np.sqrt(_Dk)
        _a = np.exp(_s - _s.max())
        assert np.allclose(_h, _a @ _rV / _a.sum()), f"with {_t} past tokens: h differs from the last row of causal attention (the new token attends also to itself; check the scaling)"
`
const solution = [
  'def decode_step(x, K, V, Wq, Wk, Wv):',
  '    K = np.vstack([K, x @ Wk])',
  '    V = np.vstack([V, x @ Wv])',
  '    s = K @ (x @ Wq) / np.sqrt(K.shape[1])',
  '    a = np.exp(s - s.max())',
  '    return (a / a.sum()) @ V, K, V',
].join('\n')
</script>

<BeamerFrame title="10 · A decode step in NumPy  ★★★">

Complete one decode step of a single-head causal attention layer with a KV cache. The cache is empty ($t=0$) for the first token.

<QuizCode id="9-q10" :initial-code="initialCode" :tests="tests" :solution="solution" :code-rows="6">
<template #explanation>

We project only the new token, append its key and value to the cache, and compare its query with all the keys, including its own. The cache never contains future tokens, so we do not need a mask. See [Decoding with a KV cache](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=6) and [The KV cache in code](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_modern_transformers.pdf#page=29).

</template>
</QuizCode>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
const items = [
  { id: '9-q1', title: 'Prefill and decode', stars: 1, slide: 3 },
  { id: '9-q2', title: 'The KV cache', stars: 2, slide: 4 },
  { id: '9-q3', title: 'RMSNorm by hand', stars: 1, slide: 5 },
  { id: '9-q4', title: 'Rotary positional embeddings', stars: 2, slide: 6 },
  { id: '9-q5b', title: 'Inside a modern block', stars: 2, slide: 7 },
  { id: '9-q6', title: 'ALiBi and NoPE', stars: 2, slide: 8 },
  { id: '9-q7', title: 'Active parameters', stars: 2, slide: 9 },
  { id: '9-q8', title: 'Memory of the KV cache (optional)', stars: 2, slide: 10 },
  { id: '9-q9', title: 'Attention in two chunks', stars: 3, slide: 11 },
  { id: '9-q10', title: 'A decode step in NumPy', stars: 3, slide: 12 },
]
</script>

<BeamerFrame title="Your answers">

<div style="font-size: 0.82em">

<QuizSummary prefix="9-" :items="items" />

</div>

</BeamerFrame>
