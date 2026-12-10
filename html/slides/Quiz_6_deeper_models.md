---
theme: default
layout: full
title: "NNDS 2026 — Self-evaluation quiz 6: Building deeper models"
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

<!-- Written by Claude (2026-12-10): self-evaluation quiz for
     Lecture_deeper_models.tex, following Quiz_5_cnns.md. Every question comes
     from the lecture slides. -->

<BeamerTitle lecture="Self-evaluation quiz" subtitle="6. Building deeper models" />

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="How this quiz works">

There are 15 questions in total, each graded 1 to 3 stars based on expected difficulty. Questions 6 and 7 are optional: they cover scale invariance and the interaction between weight decay and normalization.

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
  { text: String.raw`BN has $2D$ trainable parameters.`, correct: true },
  { text: String.raw`Each column of $\mathbf{Z}$ is standardized with its own mean and variance.`, correct: true },
  { text: String.raw`During training, the output for example $b$ depends only on row $b$ of $\mathbf{Z}$.` },
  { text: String.raw`The bias of the preceding linear layer becomes redundant.`, correct: true },
  { text: String.raw`At inference, BN uses the statistics of the current mini-batch.` },
  { text: String.raw`Forgetting $\texttt{model.eval()}$ keeps BN on mini-batch statistics.`, correct: true },
]
</script>

<BeamerFrame title="1 · Batch normalization  ★">

A BN layer receives the outputs $\mathbf{Z}\sim(B,D)$ of a linear layer on a mini-batch. Which statements are true?

<QuizChoice id="6-q1" :options="options" multiple :columns="2">
<template #explanation>

During training, the mean and variance of each column come from the whole mini-batch, so each output depends on the other examples. At inference, BN switches to the running averages. See [Batch normalization](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=11) and [Batch normalization at inference](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=13).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="2 · Batch normalization in CNNs  ★">

A BN layer follows a convolutional layer with $C=64$ channels, on a mini-batch of $B=128$ images of size $32\times32$. How many values does BN average to compute one mean $\widetilde{\mu}_c$?

<QuizInput id="6-q2" kind="number" :expected="131072" :tolerance="0" solution="$131072$">
<template #explanation>

Every position of every image is one more sample of the channel: $BHW=128\cdot32\cdot32=131072$. The layer computes $64$ means and has $2C=128$ parameters. See [Batch normalization in CNNs](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=12).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="3 · The running average  ★★">

BN updates its running mean as $\mu_j\leftarrow(1-m)\,\mu_j+m\,\widetilde{\mu}_j$ with $m=0.1$. We start from $\mu_j=0$, and every mini-batch gives $\widetilde{\mu}_j=1$. What is $\mu_j$ after $20$ mini-batches?

<QuizInput id="6-q3" kind="number" :expected="0.8784" :tolerance="0.01" solution="$1-0.9^{20}\approx0.878$">
<template #explanation>

Unrolling the update, $\mu_j=0.1\sum_{k=0}^{19}0.9^k=1-0.9^{20}\approx0.878$. The slide's example gives $0.65$ after $10$ steps and $0.99$ after $50$. See [Batch normalization at inference](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=13) and [How the running average works](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=14).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="4 · Fusing batch normalization  ★★">

A unit computes $z=2x+1$, followed by BN with $\gamma=1.5$, $\beta=0.5$, and running statistics $\mu=2$, $\sigma^2=0.25$ (neglect $\varepsilon$). At inference we fold the two into $w'x+b'$. What is $b'$?

<QuizInput id="6-q4" kind="number" :expected="-2.5" :tolerance="0" solution="$-2.5$">
<template #explanation>

BN is the affine map $az+c$ with $a=\gamma/\sigma=1.5/0.5=3$ and $c=\beta-a\mu=0.5-6=-5.5$. Then $w'=a\cdot2=6$ and $b'=a\cdot1+c=-2.5$. Check at $x=0$: $z=1$ and $\text{BN}(1)=1.5\cdot(1-2)/0.5+0.5=-2.5$. See [Fusing batch normalization at inference](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=15).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`LN computes one mean per example, over its $D$ features.`, correct: true },
  { text: String.raw`LN does the same computation in training and inference.`, correct: true },
  { text: String.raw`LN needs a mini-batch with $B>1$.` },
  { text: String.raw`LN has one pair $\gamma,\beta$ per example.` },
  { text: String.raw`RMSNorm divides by the root mean square without subtracting the mean.`, correct: true },
  { text: String.raw`When LN follows a linear layer, the centering can be folded into that layer.`, correct: true },
]
</script>

<BeamerFrame title="5 · Layer normalization and RMSNorm  ★">

Which statements about LN and RMSNorm on $\mathbf{Z}\sim(B,D)$ are true?

<QuizChoice id="6-q5" :options="options" multiple :columns="2">
<template #explanation>

LN normalizes each example on its own, with one $\gamma_j,\beta_j$ per feature as in BN. Centering is the linear map $\mathbf{P}=\mathbf{I}-\frac{1}{D}\mathbf{1}\mathbf{1}^\top$, which the previous layer can absorb, so RMSNorm drops it. See [Layer normalization](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=16) and [RMSNorm: dropping the mean](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=19).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`$\mathcal{L}(3\mathbf{w})=\mathcal{L}(\mathbf{w})$.`, correct: true },
  { text: String.raw`$\mathbf{w}^\top\mathbf{g}(\mathbf{w})=0$.`, correct: true },
  { text: String.raw`$\mathbf{g}(3\mathbf{w})=3\,\mathbf{g}(\mathbf{w})$.` },
  { text: String.raw`Plain gradient steps make $\lVert\mathbf{w}\rVert$ grow.`, correct: true },
  { text: String.raw`Doubling $\lVert\mathbf{w}\rVert$ halves the effective learning rate.` },
  { text: String.raw`With LN, scaling the weights of a single unit leaves the output unchanged.` },
]
</script>

<BeamerFrame title="6 · Scale invariance (optional)  ★★">

A unit computes $\mathbf{z}=\mathbf{X}\mathbf{w}$, followed by BN with fixed $\gamma,\beta$ (neglect $\varepsilon$). Write $\mathbf{g}(\mathbf{w})=\nabla\mathcal{L}(\mathbf{w})$. Which statements are true?

<QuizChoice id="6-q6" :options="options" multiple :columns="2">
<template #explanation>

The gradient is orthogonal to $\mathbf{w}$ and scales as $\mathbf{g}(a\mathbf{w})=\mathbf{g}(\mathbf{w})/a$, so $\eta_{\mathrm{eff}}=\eta/\lVert\mathbf{w}\rVert^2$: doubling the norm divides it by four. Since $\mathbf{w}\perp\mathbf{g}$, each step adds $\eta^2\lVert\mathbf{g}\rVert^2$ to $\lVert\mathbf{w}\rVert^2$. LN is invariant only to scaling the whole layer. See [Normalized layers ignore the scale of their weights](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=23), [Scale invariance determines the gradient](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=24) and [The weight norm sets the effective learning rate](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=25).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="7 · Weight decay as a learning rate (optional)  ★★">

We train weights followed by BN with SGD, $\eta=0.1$ and weight decay $\lambda=5\cdot10^{-4}$. Once the decay and the gradient steps balance the norm, by about how many radians does the direction $\mathbf{u}$ turn at each step?

<QuizInput id="6-q7" kind="number" :expected="0.01" :tolerance="0.05" solution="$\sqrt{2\eta\lambda}=0.01$">
<template #explanation>

At equilibrium each step turns $\mathbf{u}$ by about $\sqrt{2\eta\lambda}=\sqrt{10^{-4}}=0.01$. The function does not depend on $\lVert\mathbf{w}\rVert$, so here the decay acts only through $\eta\lambda$. See [Weight decay as a learning rate](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=26).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`BN cancels the bias of the previous layer.`, correct: true },
  { text: String.raw`Without $\gamma$ and $\beta$, the activation after BN always sees inputs with mean $0$ and variance $1$.`, correct: true },
  { text: String.raw`With $\gamma=1$, $\beta=-1.28$ makes a ReLU active on about $90\%$ of the mini-batch.` },
  { text: String.raw`In BN $\to$ ReLU $\to$ linear, a $\gamma>0$ can be absorbed by the next layer.`, correct: true },
  { text: String.raw`Before tanh, a larger $\gamma$ saturates more inputs.`, correct: true },
  { text: String.raw`When LN feeds a linear layer, $\gamma$ and $\beta$ let the network compute new functions.` },
]
</script>

<BeamerFrame title="8 · Why we keep γ and β  ★★">

Which statements are true?

<QuizChoice id="6-q8" :options="options" multiple :columns="2">
<template #explanation>

With $\beta=-1.28$ only about $10\%$ of the standardized inputs stay positive. $\text{ReLU}(\gamma x)=\gamma\,\text{ReLU}(x)$ for $\gamma>0$, so $\gamma$ matters only before activations such as tanh, GELU or SiLU. In front of a linear layer, $\gamma$ and $\beta$ fold into its weights and bias. See [γ and β in LN](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=17) and [Why BN needs γ and β](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=28).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`With $f=0$, the block is the identity.`, correct: true },
  { text: String.raw`The Jacobian of the block is $\partial f(\mathbf{x})+\mathbf{I}$.`, correct: true },
  { text: String.raw`In the backward pass, the incoming gradient $\mathbf{v}$ is added back unchanged to the VJP of $f$.`, correct: true },
  { text: String.raw`In a ResNet block, the last ReLU is applied inside $f$, before the sum.` },
  { text: String.raw`If $f(\mathbf{x})$ has more channels than $\mathbf{x}$, we cannot use a skip connection.` },
  { text: String.raw`Deleting one block of a trained ResNet barely changes its accuracy.`, correct: true },
]
</script>

<BeamerFrame title="9 · Residual blocks  ★">

A residual block computes $r(\mathbf{x})=f(\mathbf{x})+\mathbf{x}$. Which statements are true?

<QuizChoice id="6-q9" :options="options" multiple :columns="2">
<template #explanation>

The last ReLU comes after the sum, otherwise every block could only add a positive change. When the shapes differ, the skip path becomes a $1\times1$ convolution. In our lesion test, the residual network loses under $1$ point (median), the plain one falls to $7$–$32\%$. See [The residual block in practice](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=35), [Differentiating residual connections](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=37) and [Removing one block](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=40).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="10 · Counting blocks  ★">

Our CIFAR-10 ResNet has a first convolution, three stages of $n$ residual blocks with two $3\times3$ convolutions each, and a final linear layer. How many residual blocks does the $110$-layer version have?

<QuizInput id="6-q10" kind="number" :expected="54" :tolerance="0" solution="$54$">
<template #explanation>

The network has $6n+2$ layers, so $n=18$ and there are $3n=54$ blocks. Seen as an ensemble, they create $2^{54}$ paths from input to output. See [The residual block in practice](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=35) and [ResNets as ensembles](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=39).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="11 · Residuals without normalization  ★★">

With He initialization and no BN, each residual block roughly doubles the variance of its input. Starting from unit variance, after how many blocks does the variance first exceed $10^6$?

<QuizInput id="6-q11" kind="number" :expected="20" :tolerance="0" solution="$20$">
<template #explanation>

$2^{19}\approx5.2\cdot10^5$ and $2^{20}\approx1.05\cdot10^6$. Our 56-layer network has $27$ blocks, a factor of about $10^8$. BN in the branch, or a zero last layer in each branch, keeps every block small. See [Residuals without normalization](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=38).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`Early stopping monitors the training loss.` },
  { text: String.raw`The patience is the number of epochs without a validation improvement before we stop.`, correct: true },
  { text: String.raw`A CNN can fit CIFAR-10 perfectly even with random labels.`, correct: true },
  { text: String.raw`An $\ell_1$ penalty tends to set many weights exactly to zero.`, correct: true },
  { text: String.raw`AdamW adds $\lambda\mathbf{w}$ to the gradient before Adam rescales it.` },
  { text: String.raw`With $\mathbf{w}=\mathbf{a}\odot\mathbf{b}$ and weight decay on $\mathbf{a},\mathbf{b}$, the minima are those of the $\ell_1$ penalty.`, correct: true },
]
</script>

<BeamerFrame title="12 · Overfitting and penalties  ★">

Which statements are true?

<QuizChoice id="6-q12" :options="options" multiple :columns="2">
<template #explanation>

Early stopping watches a validation set and keeps the best checkpoint. AdamW applies the decay directly to the weights, not through the gradient. The reparameterization works because $\frac12(a^2+b^2)\ge\lvert ab\rvert$. See [Can deep networks overfit?](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=45), [Early stopping](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=46), [Weight decay, again](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=48) and [On weight reparameterization](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=50).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="13 · CutMix labels  ★">

CutMix pastes an $8\times8$ patch of a dog image onto a $32\times32$ cat image. What weight does the class cat get in the mixed label?

<QuizInput id="6-q13" kind="number" :expected="0.9375" :tolerance="0.01" solution="$1-64/1024=0.9375$">
<template #explanation>

The label weight $\lambda$ is the fraction of the image left to the cat: $1-\frac{8\cdot8}{32\cdot32}=0.9375$. MixUp would instead blend the two whole images with the same $\lambda$ for the pixels and the label. See [Mixing examples: MixUp and CutMix](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=52).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`Each example in the mini-batch gets its own mask.`, correct: true },
  { text: String.raw`With inverted dropout, the kept values are divided by $1-p$ during training.`, correct: true },
  { text: String.raw`Without rescaling during training, at inference we multiply $\mathbf{H}$ by $p$.` },
  { text: String.raw`Monte Carlo dropout keeps dropout active at inference and averages several passes.`, correct: true },
  { text: String.raw`Spatial dropout drops single pixels of single channels.` },
  { text: String.raw`Stochastic depth drops whole residual branches.`, correct: true },
]
</script>

<BeamerFrame title="14 · Dropout  ★★">

Dropout with probability $p$ is applied to the outputs $\mathbf{H}\sim(B,D)$ of a layer. Which statements are true?

<QuizChoice id="6-q14" :options="options" multiple :columns="2">
<template #explanation>

The expected value of the dropped layer is $(1-p)\mathbf{H}$, which inverted dropout moves to training time. Spatial dropout drops entire channels, because neighboring pixels easily replace a single value. See [Dropout regularization](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=57), [Dropout at inference time](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=58), [Monte Carlo dropout](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=59) and [Variants of dropout](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=60).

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
  'def batchnorm_train(Z, gamma, beta, mu, var, m=0.1, eps=1e-5):',
  '    # Z: (B, D); gamma, beta: (D,); mu, var: running averages (D,)',
  '    # returns Y: (B, D) and the updated mu and var',
  '    ...',
].join('\n')
const tests = String.raw`
import numpy as np
_rng = np.random.default_rng(0)
def _ref(Z, gamma, beta, mu, var, m, eps):
    B, D = Z.shape
    Y = np.zeros((B, D))
    new_mu, new_var = np.zeros(D), np.zeros(D)
    for j in range(D):
        mean = sum(Z[b, j] for b in range(B)) / B
        v = sum((Z[b, j] - mean) ** 2 for b in range(B)) / B
        for b in range(B):
            Y[b, j] = gamma[j] * (Z[b, j] - mean) / (v + eps) ** 0.5 + beta[j]
        new_mu[j] = (1 - m) * mu[j] + m * mean
        new_var[j] = (1 - m) * var[j] + m * v * B / (B - 1)
    return Y, new_mu, new_var
for _B, _D, _m in [(8, 3, 0.1), (2, 1, 0.1), (5, 4, 0.5), (16, 2, 0.01)]:
    _Z = _rng.normal(2.0, 3.0, size=(_B, _D))
    _g, _b = _rng.normal(size=_D), _rng.normal(size=_D)
    _mu, _var = _rng.normal(size=_D), _rng.uniform(0.5, 2, size=_D)
    _out = batchnorm_train(_Z, _g, _b, _mu.copy(), _var.copy(), m=_m)
    assert _out is not None, "the function returns None"
    assert len(_out) == 3, "return three values: Y, mu and var"
    _Y, _nm, _nv = _out
    _rY, _rm, _rv = _ref(_Z, _g, _b, _mu, _var, _m, 1e-5)
    assert np.shape(_Y) == (_B, _D), f"for B={_B}, D={_D}: expected Y of shape ({_B}, {_D}), got {np.shape(_Y)}"
    assert np.allclose(_Y, _rY), f"for B={_B}, D={_D}: Y differs from the definition"
    assert np.allclose(_nm, _rm), f"for B={_B}, D={_D}, m={_m}: the running mean differs"
    assert np.allclose(_nv, _rv), f"for B={_B}, D={_D}, m={_m}: the running variance differs (did you use B/(B-1)?)"
`
const solution = [
  'def batchnorm_train(Z, gamma, beta, mu, var, m=0.1, eps=1e-5):',
  '    B = len(Z)',
  '    mean, v = Z.mean(axis=0), Z.var(axis=0)',
  '    Y = gamma * (Z - mean) / np.sqrt(v + eps) + beta',
  '    return Y, (1 - m) * mu + m * mean, (1 - m) * var + m * v * B / (B - 1)',
].join('\n')
</script>

<BeamerFrame title="15 · Batch normalization in training mode  ★★★">

Complete one training step of a BN layer with NumPy: normalize $\mathbf{Z}$ with the mini-batch statistics and update the running averages as PyTorch does ($m=0.1$, unbiased variance).

<QuizCode id="6-q15" :initial-code="initialCode" :tests="tests" :solution="solution" :code-rows="5">
<template #explanation>

The output uses the biased variance $\widetilde{\sigma}_j^2$ of the mini-batch, the running average the unbiased $\frac{B}{B-1}\widetilde{\sigma}_j^2$. At inference, `mu` and `var` replace the mini-batch statistics. See [Batch normalization](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=11) and [Batch normalization at inference](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_deeper_models.pdf#page=13).

</template>
</QuizCode>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
const items = [
  { id: '6-q1', title: 'Batch normalization', stars: 1, slide: 3 },
  { id: '6-q2', title: 'Batch normalization in CNNs', stars: 1, slide: 4 },
  { id: '6-q3', title: 'The running average', stars: 2, slide: 5 },
  { id: '6-q4', title: 'Fusing batch normalization', stars: 2, slide: 6 },
  { id: '6-q5', title: 'Layer normalization and RMSNorm', stars: 1, slide: 7 },
  { id: '6-q6', title: 'Scale invariance (optional)', stars: 2, slide: 8 },
  { id: '6-q7', title: 'Weight decay as a learning rate (optional)', stars: 2, slide: 9 },
  { id: '6-q8', title: 'Why we keep γ and β', stars: 2, slide: 10 },
  { id: '6-q9', title: 'Residual blocks', stars: 1, slide: 11 },
  { id: '6-q10', title: 'Counting blocks', stars: 1, slide: 12 },
  { id: '6-q11', title: 'Residuals without normalization', stars: 2, slide: 13 },
  { id: '6-q12', title: 'Overfitting and penalties', stars: 1, slide: 14 },
  { id: '6-q13', title: 'CutMix labels', stars: 1, slide: 15 },
  { id: '6-q14', title: 'Dropout', stars: 2, slide: 16 },
  { id: '6-q15', title: 'Batch normalization in training mode', stars: 3, slide: 17 },
]
</script>

<BeamerFrame title="Your answers">

<div style="font-size: 0.82em">

<QuizSummary prefix="6-" :items="items" />

</div>

</BeamerFrame>
