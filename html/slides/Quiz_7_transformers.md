---
theme: default
layout: full
title: "NNDS 2026 — Self-evaluation quiz 7: Attention and the transformer"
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

<!-- Written by Claude (2026-12-15): self-evaluation quiz for
     Lecture_transformers.tex, following Quiz_6_deeper_models.md. Every
     question comes from the lecture slides. -->

<BeamerTitle lecture="Self-evaluation quiz" subtitle="7. Attention and the transformer" />

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="How this quiz works">

There are 15 questions in total, each graded 1 to 3 stars based on expected difficulty.

<p>You can retry a question as many times as you like, or ask for the solution. Every solution comes with an explanation.</p>

<div class="definition-box">

The quiz is **not graded**. Your answers are stored only in this browser, and the last slide summarizes them. Question 15 runs Python inside the page, so its first run needs a network connection.

</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`In a 1D convolution, the weight given to a neighbor depends only on its offset.`, correct: true },
  { text: String.raw`The parameters of a 1D convolution grow linearly with the kernel size $s$.`, correct: true },
  { text: String.raw`A continuous convolution needs more parameters for longer sequences.` },
  { text: String.raw`In a non-local network, the weight depends on the content of the two tokens.`, correct: true },
  { text: String.raw`Stacking enough convolutions makes the weights depend on the content of the tokens.` },
  { text: String.raw`A non-local network can relate two distant tokens within a single layer.`, correct: true },
]
</script>

<BeamerFrame title="1 · From convolutions to attention  ★">

Which statements are true?

<QuizChoice id="7-q1" :options="options" multiple :columns="2">
<template #explanation>

A convolution stores one $D\times D$ matrix per offset. A continuous convolution computes it with a small network $g(t'-t)$, so its parameters do not depend on $T$. Stacking layers grows the receptive field, but the weights still depend only on the offsets. A non-local network sums over all $T$ tokens, wherever they are. See [Beyond locality](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=8), [Continuous convolutions](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=10) and [Non-local networks](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=11).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="2 · Why we divide by √D  ★★">

Two tokens $\mathbf{x}_t,\mathbf{x}_{t'}\in\mathbb{R}^{64}$ have independent elements with mean $0$ and variance $\sigma^2=2$. What is the variance of the scaled score $\mathbf{x}_t^\top\mathbf{x}_{t'}/\sqrt{D}$?

<QuizInput id="7-q2" kind="number" :expected="4" :tolerance="0" solution="$4$">
<template #explanation>

Each product $x_{t,i}x_{t',i}$ has mean $0$ and variance $\sigma^2\cdot\sigma^2=\sigma^4$, so the dot product has variance $D\sigma^4=256$. Dividing by $\sqrt{D}=8$ divides the variance by $D$, leaving $\sigma^4=4$ for any $D$. See [Dot-product attention](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=15).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="3 · Shapes in cross-attention  ★">

A mini-batch of $8$ sentences $\mathbf{X}\sim(8,10,64)$ attends with cross-attention to $8$ sequences of image patches $\mathbf{Z}\sim(8,50,32)$, with $D_k=16$ and $D_v=24$. What is the shape of the attention matrices $\mathbf{A}$, for the whole mini-batch?

<QuizInput id="7-q3" kind="shape" :expected="[8, 10, 50]" solution="$(8, 10, 50)$">
<template #explanation>

The queries come from $\mathbf{X}$ and the keys from $\mathbf{Z}$, so each of the $10$ tokens gets one row of weights over the $50$ patches: $\mathbf{A}$ is not square. The output has shape $(8,10,24)$. See [Cross-attention](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=52) and [Visualizing cross-attention](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=53).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`Row $t$ of $\mathbf{A}$ is zero on every token $t'>t$.`, correct: true },
  { text: String.raw`The first token attends only to itself.`, correct: true },
  { text: String.raw`Multiplying the scores by a 0/1 lower-triangular mask gives the same result.` },
  { text: String.raw`Zeroing $\mathbf{A}$ above the diagonal after the softmax gives the same result.` },
  { text: String.raw`Every row of $\mathbf{A}$ still sums to one.`, correct: true },
  { text: String.raw`Removing the mask turns the layer into the self-attention of an encoder.`, correct: true },
]
</script>

<BeamerFrame title="4 · Causal self-attention  ★">

We add the causal mask $\mathbf{M}$ (zero on and below the diagonal, $-\infty$ above it) to the scores before the softmax. Which statements are true?

<QuizChoice id="7-q4" :options="options" multiple :columns="2">
<template #explanation>

Since $\exp(-\infty)=0$, future tokens get zero weight, and the softmax normalizes over the remaining ones. Multiplying the scores by $0$ leaves $\exp(0)=1$, and zeroing after the softmax breaks the sum to one. See [Causal self-attention](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=22) and [Visualizing the causal mask](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=23).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`Hard attention returns the value of the key most similar to the query.`, correct: true },
  { text: String.raw`Hard attention has a gradient of zero almost everywhere.`, correct: true },
  { text: String.raw`With different $\mathbf{W}_q$ and $\mathbf{W}_k$, the score of $t$ on $t'$ always equals the score of $t'$ on $t$.` },
  { text: String.raw`$\text{softmax}(\mathbf{X}\mathbf{K}^\top)\mathbf{V}$ with trainable $\mathbf{K},\mathbf{V}$ is a two-layer MLP with a softmax activation.`, correct: true },
  { text: String.raw`Hard attention can be trained by gradient descent as well as soft attention.` },
  { text: String.raw`In self-attention, every token writes one (key, value) pair and reads with its query.`, correct: true },
]
</script>

<BeamerFrame title="5 · Queries, keys and values  ★★">

Which statements are true?

<QuizChoice id="7-q5" :options="options" multiple :columns="2">
<template #explanation>

The softmax replaces the argmax of hard attention with a blend of all values. With separate projections, $\mathbf{q}_t^\top\mathbf{k}_{t'}$ and $\mathbf{q}_{t'}^\top\mathbf{k}_t$ differ in general. Small changes to the scores leave the argmax unchanged, so hard attention gives no gradient to train on. See [Queries, keys and values](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=16), [The dictionary analogy](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=19), [Hard attention as a dictionary](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=20) and [Trainable keys and values](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=21).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`The MHA layer mixes tokens; the MLP mixes the features of each token, with the same weights for every token.`, correct: true },
  { text: String.raw`The hidden layer of the original MLP has size $4D$.`, correct: true },
  { text: String.raw`A pre-norm block computes $\mathbf{H}=\text{LayerNorm}(\mathbf{X}+\text{MHA}(\mathbf{X}))$.` },
  { text: String.raw`In a pre-norm model, the skip path carries $\mathbf{X}$ unchanged through all blocks.`, correct: true },
  { text: String.raw`Post-norm blocks usually need a learning-rate warmup.`, correct: true },
  { text: String.raw`A decoder with pre-norm blocks needs no LayerNorm before the classifier.` },
]
</script>

<BeamerFrame title="6 · The transformer block  ★★">

Which statements about the transformer block are true?

<QuizChoice id="7-q6" :options="options" multiple :columns="2">
<template #explanation>

$\text{LayerNorm}(\mathbf{X}+\text{MHA}(\mathbf{X}))$ is the original post-norm block; pre-norm computes $\mathbf{X}+\text{MHA}(\text{LayerNorm}(\mathbf{X}))$. Since the residual path of a pre-norm model is never normalized, a final LayerNorm comes before the classifier. See [The transformer block](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=30), [Design of the block](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=31), [Pre- and post-normalized blocks](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=32) and [Putting everything together](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=45).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`For a permutation matrix, $\mathbf{P}^\top\mathbf{P}=\mathbf{I}$.`, correct: true },
  { text: String.raw`Without a mask, $\text{MHA}(\mathbf{P}\mathbf{X})=\mathbf{P}\,\text{MHA}(\mathbf{X})$.`, correct: true },
  { text: String.raw`The MLP and LayerNorm break the equivariance of the block.` },
  { text: String.raw`With the causal mask, the MHA layer is still equivariant.` },
  { text: String.raw`In an encoder without positions, “dog” gets the same output in “the dog bit the man” and “the man bit the dog”.`, correct: true },
  { text: String.raw`Adding positional embeddings $\mathbf{E}$ to $\mathbf{X}$ breaks the equivariance.`, correct: true },
]
</script>

<BeamerFrame title="7 · Permutation equivariance  ★★">

Which statements are true?

<QuizChoice id="7-q7" :options="options" multiple :columns="2">
<template #explanation>

The scores become $\mathbf{P}\mathbf{Q}\mathbf{K}^\top\mathbf{P}^\top$, and a row-wise softmax commutes with the reordering. The MLP and LayerNorm act on each row, so they keep the equivariance. With the mask, token $t$ sees exactly $t+1$ tokens, so reordering changes what it sees. See [Permutation matrices](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=34), [The MHA layer is equivariant to permutations](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=35), [Visualizing permutation equivariance](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=36) and [Positional embeddings](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=37).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="8 · The hands of the clock  ★★">

A sinusoidal embedding has $D=8$ and base $b=10^4$, so $\omega_j=1/b^{2j/D}$ for $j=0,\ldots,3$. After how many positions does hand $j=2$ come back to the same point (its period)?

<QuizInput id="7-q8" kind="number" :expected="628.3185" :tolerance="0.01" solution="$200\pi\approx628.3$">
<template #explanation>

$\omega_2=1/10^{4\cdot4/8}=1/100$, and the period is $2\pi/\omega_2=200\pi\approx628$ tokens. The four hands have periods $2\pi$, $20\pi$, $200\pi$ and $2000\pi$: each is $10$ times slower than the previous one. See [A clock with one hand](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=39) and [A clock with many hands](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=40).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`$\mathbf{T}(p)$ depends on $p$ but not on $t$.`, correct: true },
  { text: String.raw`$\mathbf{T}(p)\,\mathbf{T}(q)=\mathbf{T}(p+q)$.`, correct: true },
  { text: String.raw`$\mathbf{T}(p)^\top=\mathbf{T}(-p)$.`, correct: true },
  { text: String.raw`The dot product of rows $t$ and $t+p$ of $\mathbf{E}$ depends only on $p$.`, correct: true },
  { text: String.raw`$[\mathbf{E}]_{t+p,:}=[\mathbf{E}]_{t,:}+[\mathbf{E}]_{p,:}$.` },
  { text: String.raw`Trainable positional embeddings satisfy the same rule with a fixed $\mathbf{T}(p)$.` },
]
</script>

<BeamerFrame title="9 · Shifts as rotations  ★★★">

For sinusoidal embeddings, $[\mathbf{E}]_{t+p,:}=[\mathbf{E}]_{t,:}\mathbf{T}(p)$, where $\mathbf{T}(p)$ is block-diagonal with the rotations $\mathbf{R}(\omega_j p)$. Which statements are true?

<QuizChoice id="7-q9" :options="options" multiple :columns="2">
<template #explanation>

Rotations by $\omega_j p$ and $\omega_j q$ compose into a rotation by $\omega_j(p+q)$, and the inverse of a rotation is its transpose. For the dot product, each pair contributes $\sin(\omega_j t)\sin(\omega_j(t+p))+\cos(\omega_j t)\cos(\omega_j(t+p))=\cos(\omega_j p)$, so the sum is $\sum_j\cos(\omega_j p)$. Trainable embeddings are free vectors, with no such structure. See [Trainable positional embeddings](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=38), [Shifting the position rotates the hands](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=42) and [Shifts as a linear map](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=43).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="10 · Counting parameters  ★★">

A decoder has $N=6$ blocks, $D=512$, an MLP with hidden size $4D$, and a vocabulary of $V=32{,}000$ tokens, with the classifier tied to the embedding matrix. Ignoring biases, normalization and positional embeddings, how many parameters does it have, **in millions**?

<QuizInput id="7-q10" kind="number" :expected="35.258368" :tolerance="0.01" solution="$\approx35.3$ million">
<template #explanation>

Each block has $4D^2$ in the MHA layer and $8D^2$ in the MLP, so the blocks hold $6\cdot12\cdot512^2\approx18.9$M. The tied embeddings add $VD\approx16.4$M, for a total of about $35.3$M. See [Where do the parameters go?](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=58)

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="11 · One row of causal attention  ★★">

In a causal self-attention layer with $D_v=1$, token $t=2$ has scaled scores $\mathbf{q}_2^\top\mathbf{k}_{t'}/\sqrt{D_k}$ equal to $\ln2$, $0$, $\ln5$ and $10$ for $t'=0,1,2,3$. The values are $v_0=4$, $v_1=8$, $v_2=0$ and $v_3=100$. What is the output $h_2$?

<QuizInput id="7-q11b" kind="number" :expected="2" :tolerance="0.001" solution="$2$">
<template #explanation>

The mask removes token $3$, whatever its score. The exponentials of the other scores are $2$, $1$ and $5$, so the attention weights are $\frac{2}{8}$, $\frac{1}{8}$ and $\frac{5}{8}$, and $h_2=\frac{2\cdot4+1\cdot8+5\cdot0}{8}=2$. See [Choosing the weighting function](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=14), [Queries, keys and values](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=16) and [Causal self-attention](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=22).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`After $L$ convolutions with kernel size $s$, an output sees $L(s-1)+1$ tokens.`, correct: true },
  { text: String.raw`With $D_k=D_v=D/h$, an MHA layer has $4D^2$ parameters for any $h$ and $T$.`, correct: true },
  { text: String.raw`The $O(T^2D)$ term of MHA comes from the projections.` },
  { text: String.raw`The quadratic term dominates once $T$ is larger than (a small multiple of) $D$.`, correct: true },
  { text: String.raw`Training costs about $2$ FLOPs per parameter and token.` },
  { text: String.raw`PyTorch's fused attention function stores the full $(B,h,T,T)$ attention tensor.` },
]
</script>

<BeamerFrame title="12 · Computational cost  ★★">

Which statements about the cost of convolutions and attention are true?

<QuizChoice id="7-q12" :options="options" multiple :columns="2">
<template #explanation>

The projections cost $O(TD^2)$; the $O(T^2D)$ term comes from $\mathbf{Q}\mathbf{K}^\top$ and $\mathbf{A}\mathbf{V}$. A forward pass costs about $2$ FLOPs per parameter and token, training about three times more. The fused PyTorch function computes $\mathbf{A}$ block by block, without storing it. See [Combining the heads](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=26), [Attention in code](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=28), [Convolutions and attention](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=56), [Computational cost](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=57) and [Where do the parameters go?](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=58)

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="13 · Tokens of a ViT  ★">

A ViT with patch size $P=16$ and a class token receives a $384\times384$ image. How many tokens enter the first transformer block?

<QuizInput id="7-q13" kind="number" :expected="577" :tolerance="0" solution="$577$">
<template #explanation>

The image becomes $T=HW/P^2=24\cdot24=576$ patches, plus the class token. With $P=8$ we would get $2305$ tokens, and about $16$ times more attention weights. See [Applying transformers to images](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=66), [Vision transformer (ViT)](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=67) and [Patches as a strided convolution](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=68).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`BERT hides 15% of the tokens and predicts them from both sides.`, correct: true },
  { text: String.raw`Cross-attention needs a causal mask on the encoder output $\mathbf{Z}$.` },
  { text: String.raw`In a decoder, the last token can play the role of the class token.`, correct: true },
  { text: String.raw`In post-training, the loss is computed on the prompt and on the answer.` },
  { text: String.raw`Registers are extra trainable tokens, discarded at the output.`, correct: true },
  { text: String.raw`Most vision-language models train their image encoder from scratch with the language model.` },
]
</script>

<BeamerFrame title="14 · Transformers in practice  ★">

Which statements are true?

<QuizChoice id="7-q14" :options="options" multiple :columns="2">
<template #explanation>

The encoder output is known in full, so cross-attention needs no mask on it. In post-training, the loss covers only the answer. Vision-language models usually take the image tokens from a pre-trained ViT (e.g., SigLIP) with a small projection. See [Classification with an encoder](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=50), [Attention sinks and registers](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=51), [Cross-attention](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=52), [Transformers for text](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=61), [Prompt and answer in a single decoder](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=63) and [Multimodal models](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=72).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
const initialCode = [
  'import numpy as np',
  'def causal_attention(X, Wq, Wk, Wv):',
  '    # X: (T, D); Wq, Wk: (D, Dk); Wv: (D, Dv)',
  '    # returns H: (T, Dv)',
  '    ...',
].join('\n')
const tests = String.raw`
import numpy as np
_rng = np.random.default_rng(0)
def _ref(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    T, Dk = K.shape
    H = np.zeros((T, V.shape[1]))
    for t in range(T):
        s = np.array([Q[t] @ K[r] / Dk ** 0.5 for r in range(t + 1)])
        w = np.exp(s - s.max())
        w = w / w.sum()
        for r in range(t + 1):
            H[t] += w[r] * V[r]
    return H
for _T, _D, _Dk, _Dv, _scale in [(5, 8, 4, 3, 1.0), (1, 4, 2, 2, 1.0), (12, 16, 8, 5, 1.0), (6, 8, 4, 4, 30.0)]:
    _X = _scale * _rng.normal(size=(_T, _D))
    _Wq, _Wk = _rng.normal(size=(_D, _Dk)), _rng.normal(size=(_D, _Dk))
    _Wv = _rng.normal(size=(_D, _Dv))
    _H = causal_attention(_X, _Wq, _Wk, _Wv)
    assert _H is not None, "the function returns None"
    assert np.shape(_H) == (_T, _Dv), f"for T={_T}, Dv={_Dv}: expected H of shape ({_T}, {_Dv}), got {np.shape(_H)}"
    assert np.all(np.isfinite(_H)), f"for T={_T}: H contains nan or inf (with large scores, subtract the row maximum before the exponential)"
    assert np.allclose(_H[0], _X[0] @ _Wv), "the first token must attend only to itself"
    _rH = _ref(_X, _Wq, _Wk, _Wv)
    assert np.allclose(_H, _rH), f"for T={_T}, Dk={_Dk}: H differs from causal self-attention (check the mask and the scaling)"
`
const solution = [
  'def causal_attention(X, Wq, Wk, Wv):',
  '    Q, K, V = X @ Wq, X @ Wk, X @ Wv',
  '    S = Q @ K.T / np.sqrt(K.shape[1])',
  '    S[np.triu_indices(len(X), 1)] = -np.inf',
  '    A = np.exp(S - S.max(axis=1, keepdims=True))',
  '    return (A / A.sum(axis=1, keepdims=True)) @ V',
].join('\n')
</script>

<BeamerFrame title="15 · Causal self-attention in NumPy  ★★★">

Complete a single-head causal self-attention layer with NumPy, using a numerically stable softmax on each row.

<QuizCode id="7-q15" :initial-code="initialCode" :tests="tests" :solution="solution" :code-rows="5">
<template #explanation>

The scores $\mathbf{Q}\mathbf{K}^\top/\sqrt{D_k}$ get $-\infty$ above the diagonal. Subtracting the maximum of each row before the exponential does not change the softmax, and avoids overflow when the scores are large; the diagonal is never masked, so every row has a finite maximum. See [Self-attention in matrix form](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=17) and [Causal self-attention](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_transformers.pdf#page=22).

</template>
</QuizCode>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
const items = [
  { id: '7-q1', title: 'From convolutions to attention', stars: 1, slide: 3 },
  { id: '7-q2', title: 'Why we divide by √D', stars: 2, slide: 4 },
  { id: '7-q3', title: 'Shapes in cross-attention', stars: 1, slide: 5 },
  { id: '7-q4', title: 'Causal self-attention', stars: 1, slide: 6 },
  { id: '7-q5', title: 'Queries, keys and values', stars: 2, slide: 7 },
  { id: '7-q6', title: 'The transformer block', stars: 2, slide: 8 },
  { id: '7-q7', title: 'Permutation equivariance', stars: 2, slide: 9 },
  { id: '7-q8', title: 'The hands of the clock', stars: 2, slide: 10 },
  { id: '7-q9', title: 'Shifts as rotations', stars: 3, slide: 11 },
  { id: '7-q10', title: 'Counting parameters', stars: 2, slide: 12 },
  { id: '7-q11b', title: 'One row of causal attention', stars: 2, slide: 13 },
  { id: '7-q12', title: 'Computational cost', stars: 2, slide: 14 },
  { id: '7-q13', title: 'Tokens of a ViT', stars: 1, slide: 15 },
  { id: '7-q14', title: 'Transformers in practice', stars: 1, slide: 16 },
  { id: '7-q15', title: 'Causal self-attention in NumPy', stars: 3, slide: 17 },
]
</script>

<BeamerFrame title="Your answers">

<div style="font-size: 0.82em">

<QuizSummary prefix="7-" :items="items" />

</div>

</BeamerFrame>
