---
theme: default
layout: full
title: "NNDS 2026 — Self-evaluation quiz 10: Recurrent models"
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

<!-- Written by Claude (2026-12-29): self-evaluation quiz for
     Lecture_recurrent_models.tex, following Quiz_9_modern_transformers.md.
     The linearized transformer was skipped in class; from structured SSMs
     onwards everything is optional (Simone, 2026-12-29). -->

<BeamerTitle lecture="Self-evaluation quiz" subtitle="10. Recurrent models" />

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="How this quiz works">

There are 10 questions in total, each graded 1 to 3 stars based on expected difficulty. They do not cover the linearized transformer. Questions 8, 9 and 10 are optional: they cover structured SSMs and the sections after them.

<p>You can retry a question as many times as you like, or ask for the solution. Every solution comes with an explanation.</p>

<div class="definition-box">

The quiz is **not graded**. Your answers are stored only in this browser, and the last slide summarizes them. Question 7 runs Python inside the page, so its first run needs a network connection.

</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`The size of the state does not depend on the number of tokens seen so far.`, correct: true },
  { text: String.raw`The cost of processing a new token grows with its position $t$.` },
  { text: String.raw`The same transition function is applied at every step.`, correct: true },
  { text: String.raw`The output $\mathbf{h}_t$ depends on $\mathbf{x}_{t+1}$.` },
  { text: String.raw`In a bidirectional layer, each output depends on the entire sequence.`, correct: true },
  { text: String.raw`In a bidirectional layer, the two directions share their parameters.` },
]
</script>

<BeamerFrame title="1 · The recurrent layer  ★">

Which statements about recurrent layers are true?

<QuizChoice id="10-q1" :options="options" multiple :columns="2">
<template #explanation>

The state $\mathbf{s}_t=f(\mathbf{s}_{t-1},\mathbf{x}_t)$ has a fixed size $E$, so memory and cost per step are constant, and the layer is causal. A bidirectional layer concatenates the outputs of two recurrent layers with separate parameters, one for each direction. See [General formulation](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=13) and [Additional comments](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=14).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="2 · Counting parameters  ★">

Consider a vanilla recurrent layer without biases:

$$
\mathbf{s}_t=\phi(\mathbf{A}\mathbf{s}_{t-1}+\mathbf{B}\mathbf{x}_t) \,,\qquad \mathbf{h}_t=\mathbf{C}\mathbf{s}_t+\mathbf{W}_{\mathrm{skip}}\mathbf{x}_t \,.
$$

The tokens have size $D=3$, the state $E=4$ and the outputs $O=2$. How many parameters does the layer have?

<QuizInput id="10-q2" kind="number" :expected="42" :tolerance="0" solution="$42$">
<template #explanation>

$\mathbf{A}\sim(4,4)$ has $16$ parameters, $\mathbf{B}\sim(4,3)$ has $12$, $\mathbf{C}\sim(2,4)$ has $8$ and $\mathbf{W}_{\mathrm{skip}}\sim(2,3)$ has $6$, for a total of $42$. The length of the sequence does not matter, because all the steps use the same matrices. See [Basic recurrent layer](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=16).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="3 · A recurrent layer by hand  ★★">

Tokens, state and output are all scalars, with $s_0=0$ and:

$$
s_t=\mathrm{ReLU}(2s_{t-1}+x_t) \,,\qquad h_t=3s_t-x_t \,.
$$

The input sequence is $(x_1,x_2,x_3)=(1,-3,2)$. What is $h_3$?

<QuizInput id="10-q3" kind="number" :expected="4" :tolerance="0.001" solution="$4$">
<template #explanation>

The states are $s_1=\mathrm{ReLU}(1)=1$, $s_2=\mathrm{ReLU}(2-3)=0$ and $s_3=\mathrm{ReLU}(0+2)=2$, so $h_3=3\cdot2-2=4$. The ReLU sets $s_2$ to zero, so in this example $h_3$ does not depend on the first token. See [Basic recurrent layer](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=16).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`The sequences of a mini-batch can be processed in parallel.`, correct: true },
  { text: String.raw`All tokens are known in training, so all states can be computed in parallel.` },
  { text: String.raw`The backward pass goes from the last state to the first one.`, correct: true },
  { text: String.raw`Every step contributes a term to the gradient of $\mathbf{A}$.`, correct: true },
  { text: String.raw`$\mathbf{A}$ is updated once for every token of the sequence.` },
  { text: String.raw`The states can be discarded during the forward pass.` },
]
</script>

<BeamerFrame title="4 · Training a recurrent layer  ★★">

We train a vanilla recurrent layer, $\mathbf{s}_t=\phi(\mathbf{A}\mathbf{s}_{t-1}+\mathbf{B}\mathbf{x}_t)$, with backpropagation through time (BPTT). Which statements are true?

<QuizChoice id="10-q4" :options="options" multiple :columns="2">
<template #explanation>

Each state needs the previous one, even when all the tokens are known. BPTT is reverse-mode differentiation: it needs the states of the forward pass, and sums the terms of all the steps into one gradient for $\mathbf{A}$. See [Issues](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=18) and [Backpropagation through time](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=19).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`Backpropagating from $\mathbf{s}_t$ to $\mathbf{s}_k$ multiplies $t-k$ Jacobians.`, correct: true },
  { text: String.raw`With ReLU activations, the gradient cannot explode.` },
  { text: String.raw`With $\tanh$ and $\Vert\mathbf{A}\Vert<1$, the gradient vanishes over long distances.`, correct: true },
  { text: String.raw`With $\tanh$ and $\Vert\mathbf{A}\Vert>1$, the gradient always explodes.` },
  { text: String.raw`Clipping the norm of the gradient does not change its direction.`, correct: true },
  { text: String.raw`Clipping the norm also solves the problem of vanishing gradients.` },
]
</script>

<BeamerFrame title="5 · Vanishing and exploding gradients  ★★">

In a vanilla layer, $\mathbf{s}_t=\phi(\mathbf{A}\mathbf{s}_{t-1}+\mathbf{B}\mathbf{x}_t)$. Which statements are true?

<QuizChoice id="10-q5" :options="options" multiple :columns="2">
<template #explanation>

Each Jacobian is the product of an activation factor and $\mathbf{A}$. The ReLU factor is at most $1$, but $\mathbf{A}$ can still make the product grow. With $\tanh$ and $\Vert\mathbf{A}\Vert>1$, saturated units can still make it vanish. Clipping only rescales large gradients. See [Vanishing and exploding gradients](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=22) and [Why it is worse in recurrent layers](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=23).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="6 · A gate by hand  ★★">

Consider one feature of the state in a Li-GRU layer. Its old value is $4$, and the new value computed by the transition is $8$. Before the sigmoid, the gate is equal to $-\ln 3$. What is the value of the feature after the update?

<QuizInput id="10-q6" kind="number" :expected="5" :tolerance="0.001" solution="$5$">
<template #explanation>

The gate is $\gamma=\sigma(-\ln3)=1/(1+3)=1/4$, and it multiplies the new value: $\frac{1}{4}\cdot8+\frac{3}{4}\cdot4=5$. For $\gamma\approx0$ the feature is copied from the previous state, as in a residual connection. See [What is a gate?](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=25) and [The Li-GRU model](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=26).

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
  'def li_gru(X, A, B, V, U):',
  '    # X: (T, D) tokens. A, V: (E, E). B, U: (E, D)',
  '    # Returns the states s_1, ..., s_T as a matrix (T, E)',
  '    ...',
].join('\n')
const tests = String.raw`
import numpy as np
_rng = np.random.default_rng(0)
for _T, _D, _E in [(1, 3, 2), (2, 3, 4), (10, 4, 6)]:
    _X = _rng.normal(size=(_T, _D))
    _A, _V = _rng.normal(size=(_E, _E)), _rng.normal(size=(_E, _E))
    _B, _U = _rng.normal(size=(_E, _D)), _rng.normal(size=(_E, _D))
    _S = li_gru(_X.copy(), _A.copy(), _B.copy(), _V.copy(), _U.copy())
    assert _S is not None, "the function returns None"
    assert np.shape(_S) == (_T, _E), f"expected states of shape ({_T}, {_E}), got {np.shape(_S)}"
    _s, _w, _R, _W = np.zeros(_E), np.zeros(_E), [], []
    for _x in _X:
        _g = 1 / (1 + np.exp(-(_V @ _s + _U @ _x)))
        _s = _g * np.tanh(_A @ _s + _B @ _x) + (1 - _g) * _s
        _R.append(_s)
        _g = 1 / (1 + np.exp(-(_V @ _w + _U @ _x)))
        _w = (1 - _g) * np.tanh(_A @ _w + _B @ _x) + _g * _w
        _W.append(_w)
    assert not np.allclose(_S, _W), "the gate is swapped: it must multiply the new values, not the old ones"
    assert np.allclose(_S[0], _R[0]), "the first state is wrong (check the gate, tanh, and that the initial state is zero)"
    assert np.allclose(_S, _R), "the first state is correct, but the next ones are not (check how you use the previous state)"
`
const solution = [
  'def li_gru(X, A, B, V, U):',
  '    s, S = np.zeros(A.shape[0]), []',
  '    for x in X:',
  '        g = 1 / (1 + np.exp(-(V @ s + U @ x)))',
  '        s = g * np.tanh(A @ s + B @ x) + (1 - g) * s',
  '        S.append(s)',
  '    return np.stack(S)',
].join('\n')
</script>

<BeamerFrame title="7 · A gated layer in NumPy  ★★★">

Implement the transition of a Li-GRU layer over a sequence. The new values are $\tanh(\mathbf{A}\mathbf{s}_{t-1}+\mathbf{B}\mathbf{x}_t)$, the gate is $\sigma(\mathbf{V}\mathbf{s}_{t-1}+\mathbf{U}\mathbf{x}_t)$, and $\mathbf{s}_0=\mathbf{0}$.

<QuizCode id="10-q7" :initial-code="initialCode" :tests="tests" :solution="solution" :code-rows="7">
<template #explanation>

The gate and the new values are both computed from the previous state, which we overwrite only at the end of the step. The loop over the tokens cannot be vectorized. See [The recurrent layer in code](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=17) and [The Li-GRU model](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=26).

</template>
</QuizCode>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`All the states can now be computed with a parallel scan.`, correct: true },
  { text: String.raw`With a diagonal $\mathbf{A}$, the product of two transition matrices costs $\mathcal{O}(E)$.`, correct: true },
  { text: String.raw`Every square matrix $\mathbf{A}$ can be diagonalized exactly.` },
  { text: String.raw`If some $|\lambda_i|>1$, the state can diverge.`, correct: true },
  { text: String.raw`The layer is more expressive than a vanilla recurrent layer.` },
  { text: String.raw`A network of these layers cannot contain any nonlinearity.` },
]
</script>

<BeamerFrame title="8 · Structured SSMs (optional)  ★★">

We remove the nonlinearity from a recurrent layer: $\mathbf{s}_t=\mathbf{A}\mathbf{s}_{t-1}+\mathbf{B}\mathbf{x}_t$, where $\mathbf{A}$ has eigenvalues $\lambda_i$. Which statements are true?

<QuizChoice id="10-q8" :options="options" multiple :columns="2">
<template #explanation>

A dense $\mathbf{A}$ would cost $\mathcal{O}(E^3)$ for each product in the scan. The layer alone is less expressive than a vanilla one, so we add activation functions after the output or alternate it with MLPs. See [Structured SSMs](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=29), [SSMs and parallel scans](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=35) and [Diagonal SSMs](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=38).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="9 · Associative scans (optional)  ★★">

We want all the prefixes $x_1,\;x_1\star x_2,\;\ldots,\;x_1\star\cdots\star x_{1024}$ of an associative operation $\star$. An iterative algorithm needs $1023$ sequential steps. With as many parallel threads as we want, what is the minimum number of sequential steps?

<QuizInput id="10-q9" kind="number" :expected="10" :tolerance="0" solution="$10$">
<template #explanation>

Each step can at most double the number of elements combined in one result, so the last prefix needs at least $\log_2 1024=10$ steps. A balanced scan computes all the other prefixes in the same $10$ steps. In the slides, six elements need $\lceil\log_2 6\rceil=3$ steps. See [An interlude: associative scans](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=33) and [A worked-out example](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=34).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`In Mamba, the transition depends on the current token.`, correct: true },
  { text: String.raw`Mamba is equivalent to a convolution with a fixed filter.` },
  { text: String.raw`A state of fixed size can store any sequence exactly, whatever its length.` },
  { text: String.raw`A full attention layer can retrieve individual past tokens.`, correct: true },
  { text: String.raw`With three recurrent layers per attention layer, we need no KV cache.` },
  { text: String.raw`The state of a recurrent layer takes the same memory at every step.`, correct: true },
]
</script>

<BeamerFrame title="10 · Mamba and hybrid models (optional)  ★★">

Which statements are true?

<QuizChoice id="10-q10" :options="options" multiple :columns="2">
<template #explanation>

Mamba is a selective SSM: its matrices change with every token, so there is no fixed filter. With $b$ bits, a state can distinguish at most $2^b$ sequences. Hybrid models keep a few attention layers to retrieve past tokens, and only these layers need a KV cache. See [The Mamba block](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=41), [How many associations can we recall?](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=49) and [How much of the KV cache do we need?](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_recurrent_models.pdf#page=51).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
const items = [
  { id: '10-q1', title: 'The recurrent layer', stars: 1, slide: 3 },
  { id: '10-q2', title: 'Counting parameters', stars: 1, slide: 4 },
  { id: '10-q3', title: 'A recurrent layer by hand', stars: 2, slide: 5 },
  { id: '10-q4', title: 'Training a recurrent layer', stars: 2, slide: 6 },
  { id: '10-q5', title: 'Vanishing and exploding gradients', stars: 2, slide: 7 },
  { id: '10-q6', title: 'A gate by hand', stars: 2, slide: 8 },
  { id: '10-q7', title: 'A gated layer in NumPy', stars: 3, slide: 9 },
  { id: '10-q8', title: 'Structured SSMs (optional)', stars: 2, slide: 10 },
  { id: '10-q9', title: 'Associative scans (optional)', stars: 2, slide: 11 },
  { id: '10-q10', title: 'Mamba and hybrid models (optional)', stars: 2, slide: 12 },
]
</script>

<BeamerFrame title="Your answers">

<div style="font-size: 0.82em">

<QuizSummary prefix="10-" :items="items" />

</div>

</BeamerFrame>
