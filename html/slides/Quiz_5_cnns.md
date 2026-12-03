---
theme: default
layout: full
title: "NNDS 2026 — Self-evaluation quiz 5: Convolutional models"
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

<!-- Written by Claude (2026-12-03): self-evaluation quiz for Lecture_CNNs.tex,
     following Quiz_2a_tensors.md. Every question comes from the lecture slides. -->

<BeamerTitle lecture="Self-evaluation quiz" subtitle="5. Convolutional models" />

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="How this quiz works">

There are 13 questions in total, each graded 1 to 3 stars based on expected difficulty.

<p>You can retry a question as many times as you like, or ask for the solution. Every solution comes with an explanation.</p>

<div class="definition-box">

The quiz is **not graded**. Your answers are stored only in this browser, and the last slide summarizes them. Question 13 runs Python inside the page, so its first run needs a network connection.

</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`A fully-connected layer has $HWC\cdot HWC'$ weights.`, correct: true },
  { text: String.raw`A locally connected layer shares its weights.` },
  { text: String.raw`A convolution has $s^2CC'+C'$ parameters for any $H,W$.`, correct: true },
  { text: String.raw`Each column of $\mathbf{W}$ is a filter for one output channel.`, correct: true },
  { text: String.raw`A convolution mixes only the channels of the central pixel.` },
  { text: String.raw`A $1\times1$ convolution is a positionwise MLP layer.`, correct: true },
]
</script>

<BeamerFrame title="1 · From fully connected to convolutional  ★">

A layer maps an image $X\sim(H,W,C)$ to $Y\sim(H,W,C')$. A convolutional layer uses kernel size $s$ and zero padding. Which statements are true?

<QuizChoice id="5-q1" :options="options" multiple :columns="2">
<template #explanation>

Locality removes connections and weight sharing ties the remaining ones. A convolution mixes all $C$ channels of the whole $s\times s$ neighborhood. See [Locally connected layer](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=10) and [From fully connected to convolutional](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=16).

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

A convolutional layer with kernel size $s=3$ maps a feature map with $C=64$ channels to $C'=128$ channels. How many parameters does it have, biases included?

<QuizInput id="5-q2" kind="number" :expected="73856" :tolerance="0" solution="$73856$">
<template #explanation>

$s^2CC'+C'=9\cdot64\cdot128+128=73856$, for any image size. On a $32\times32$ image, a fully-connected layer with the same input and output shapes would have $(32\cdot32\cdot64)(32\cdot32\cdot128)\approx8.6$ billion weights. See [Convolutional layer](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=11).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`A stride-1 convolution is translation equivariant away from the boundaries.`, correct: true },
  { text: String.raw`Zero padding can change the response near the edges.`, correct: true },
  { text: String.raw`Global average pooling makes the output roughly translation invariant.`, correct: true },
  { text: String.raw`Flattening the last map gives the same invariance as global pooling.` },
  { text: String.raw`Random horizontal flips are safe for any classification task.` },
  { text: String.raw`Downsampling can break exact invariance.`, correct: true },
]
</script>

<BeamerFrame title="3 · Equivariance and invariance  ★★">

Which statements are true?

<QuizChoice id="5-q3" :options="options" multiple :columns="2">
<template #explanation>

Global pooling discards the positions, while flattening keeps them. An augmentation must not change the label: a flip turns a "b" into a "d". See [Translation equivariance](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=17) and [Data augmentation](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=28).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="4 · Receptive field  ★★">

We stack $3\times3$ convolutional layers with stride $1$ and no pooling. Away from the boundaries, what is the smallest number of layers for which the receptive field of an output pixel is at least $32$ pixels wide?

<QuizInput id="5-q4" kind="number" :expected="16" :tolerance="0" solution="$16$">
<template #explanation>

$R_L=1+L(s-1)=1+2L\ge32$ gives $L=16$ ($R_{16}=33$, while $R_{15}=31$). Halving the resolution between blocks is faster: every later layer then adds $2(s-1)$ input pixels instead of $s-1$. See [Receptive field](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=18) and [Reducing dimensionality](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=21).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`With $s=5$, we pad each border with $2$ zeros to keep $H$ and $W$.`, correct: true },
  { text: String.raw`With padding and stride $2$, a $32\times32$ input gives a $16\times16$ output.`, correct: true },
  { text: String.raw`Max-pooling with $2\times2$ blocks has $4$ parameters per channel.` },
  { text: String.raw`Max-pooling acts on each channel separately.`, correct: true },
  { text: String.raw`Average pooling keeps an isolated strong detection unchanged.` },
  { text: String.raw`After halving the resolution, each $3\times3$ layer adds $4$ input pixels to the receptive field.`, correct: true },
]
</script>

<BeamerFrame title="5 · Padding, stride and pooling  ★">

Which statements are true?

<QuizChoice id="5-q5" :options="options" multiple :columns="2">
<template #explanation>

An odd kernel needs $k=(s-1)/2$ zeros per border. Pooling has no parameters: max-pooling keeps the strongest response of each block, while the mean dilutes it with its neighbors. After halving, a layer grows the receptive field by $2(s-1)=4$ pixels. See [Zero-padding](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=14), [Stride](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=22) and [Max-pooling](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=24).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`Global average pooling outputs $C'$ values for any $H',W'$.`, correct: true },
  { text: String.raw`The same CNN can classify images of different sizes.`, correct: true },
  { text: String.raw`The gradient of the average reaches only the maximum.` },
  { text: String.raw`A global max separates an isolated spike from a widespread pattern.` },
  { text: String.raw`Max pooling inside keeps where features are, up to the block size.`, correct: true },
  { text: String.raw`We usually pool globally after the first layer.` },
]
</script>

<BeamerFrame title="6 · Building a CNN  ★★">

A CNN classifier has a backbone producing $Z\sim(H',W',C')$, global average pooling, and a head. Which statements are true?

<QuizChoice id="5-q6" :options="options" multiple :columns="2">
<template #explanation>

The head only sees $C'$ values. The average measures how much of the image shows a pattern, and we apply it only when the receptive field covers the image. See [Why max pooling inside the network](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=26) and [Why global average pooling at the end](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=27).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="7 · Depthwise-separable convolutions  ★★">

We replace a $3\times3$ convolution with $C=C'=256$ channels by a depthwise convolution followed by a pointwise convolution. Ignoring biases, how many weights does the depthwise-separable version have?

<QuizInput id="5-q7" kind="number" :expected="67840" :tolerance="0" solution="$67840$">
<template #explanation>

The depthwise part has $s^2C=9\cdot256=2304$ weights and the pointwise part $CC'=65536$, for a total of $67840$. The standard convolution has $s^2CC'=589824$, about $8.7$ times more. See [Depthwise-separable convolution](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=33).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`In a depthwise convolution, output channel $a$ depends only on input channel $a$.`, correct: true },
  { text: String.raw`A depthwise convolution can change the number of channels.` },
  { text: String.raw`A $1\times1$ convolution mixes channels but not positions.`, correct: true },
  { text: String.raw`Stacking $1\times1$ convolutions grows the receptive field.` },
  { text: String.raw`A depthwise-separable convolution separates spatial and channel mixing.`, correct: true },
  { text: String.raw`A group convolution processes groups of channels independently.`, correct: true },
]
</script>

<BeamerFrame title="8 · Spatial and channel mixing  ★★">

A convolution sums over the positions of the neighborhood (spatial mixing) and over the input channels (channel mixing). Which statements are true?

<QuizChoice id="5-q8" :options="options" multiple :columns="2">
<template #explanation>

A pointwise convolution keeps only the channel sum, so its receptive field stays one pixel. A depthwise convolution keeps only the spatial sums, one filter per channel, so $C'=C$. See [Spatial mixing and channel mixing](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=32) and [Depthwise-separable convolution](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=33).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`Larger tokens give shorter sequences, but need a larger vocabulary.`, correct: true },
  { text: String.raw`Embedding token $z_t$ is the row lookup $\mathbf{E}_{z_t,:}$, with $\mathbf{E}\sim(V,D)$.`, correct: true },
  { text: String.raw`Byte-level BPE needs an unknown token for rare characters.` },
  { text: String.raw`With a word vocabulary, a typo becomes the unknown token.`, correct: true },
  { text: String.raw`A validity mask keeps padded positions out of pooling and the loss.`, correct: true },
  { text: String.raw`The embedding matrix must come from a pre-trained model.` },
]
</script>

<BeamerFrame title="9 · From text to a matrix  ★">

We turn a text into $\mathbf{X}\sim(T,D)$ by tokenizing it, mapping each token to an ID in $\{0,\ldots,V-1\}$, and embedding the IDs. Which statements are true?

<QuizChoice id="5-q9" :options="options" multiple :columns="2">
<template #explanation>

Byte-level BPE starts from the $256$ byte values, so it can represent any UTF-8 text. We can initialize $\mathbf{E}$ randomly and train it with the network, or take it from a model such as GloVe. See [Step 1: choosing the tokens](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=39), [Step 3: dense embeddings](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=44) and [Sequence padding](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=46).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`$\texttt{ed}$, then $\texttt{bed}$`, correct: true },
  { text: String.raw`$\texttt{be}$, then $\texttt{bed}$` },
  { text: String.raw`$\texttt{ed}$, then $\texttt{red}$` },
  { text: String.raw`$\texttt{ad}$, then $\texttt{bad}$` },
]
</script>

<BeamerFrame title="10 · Byte pair encoding  ★★">

We run BPE on the corpus $\texttt{bed}\times4$, $\texttt{red}\times3$, $\texttt{bad}\times2$, starting from single characters and counting pairs within words. Which two tokens are added to the vocabulary first?

<QuizChoice id="5-q10" :options="options" :columns="2">
<template #explanation>

The pair counts are $(\texttt{e},\texttt{d})$: $4+3=7$, $(\texttt{b},\texttt{e})$: $4$, $(\texttt{r},\texttt{e})$: $3$, $(\texttt{b},\texttt{a})$ and $(\texttt{a},\texttt{d})$: $2$. After merging $\texttt{ed}$, the most frequent pair is $(\texttt{b},\texttt{ed})$ with $4$, against $3$ for $(\texttt{r},\texttt{ed})$. See [Byte pair encoding](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=42).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`A causal layer with kernel size $s$ pads $s-1$ zeros on the left only.`, correct: true },
  { text: String.raw`Causality lets us compute all $T$ next-token predictions in one forward pass.`, correct: true },
  { text: String.raw`A centered kernel becomes causal if we zero the weights that read the future.`, correct: true },
  { text: String.raw`With $s=2$ and dilations $1,2,4,8$, four layers see $16$ positions.`, correct: true },
  { text: String.raw`$L$ causal layers with $s=3$ and no dilation see $3L$ positions.` },
  { text: String.raw`Dilation increases the number of weights of a layer.` },
]
</script>

<BeamerFrame title="11 · Causal and dilated convolutions  ★★">

A 1D convolutional network maps $\mathbf{X}\sim(T,C)$ to $\mathbf{Y}\sim(T,C')$, and we want $\mathbf{Y}_{t,:}$ to depend only on positions $t'\le t$. Which statements are true?

<QuizChoice id="5-q11" :options="options" multiple :columns="2">
<template #explanation>

Each causal layer extends the receptive field by $s-1$ positions, so $L$ layers see $1+2L$. A dilated window covers $s$ positions spaced by $d$ with the same $s$ weights: the receptive field is $1+(1+2+4+8)=16=2^4$. See [Causal convolutions](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=49) and [Dilated convolutions](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=50).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`A text of $T+1$ tokens gives $T$ next-token examples.`, correct: true },
  { text: String.raw`Next-token prediction needs a human label for each position.` },
  { text: String.raw`Minimizing the loss maximizes the likelihood $p(\mathbf{z})$ of the training texts.`, correct: true },
  { text: String.raw`Greedy decoding always finds the most probable sequence.` },
  { text: String.raw`Sampling with temperature $\tau\to0$ recovers greedy decoding.`, correct: true },
  { text: String.raw`Generation, like training, computes all positions in parallel.` },
]
</script>

<BeamerFrame title="12 · Language models and decoding  ★★">

A causal model predicts $\mathbf{p}_t\sim(V)$ for the token after position $t$, trained with $\mathcal{L}=-\frac{1}{T}\sum_{t=0}^{T-1}\log[\mathbf{p}_t]_{z_{t+1}}$. Which statements are true?

<QuizChoice id="5-q12" :options="options" multiple :columns="2">
<template #explanation>

The targets come from the text itself, and $\mathcal{L}=-\frac{1}{T}\log p(\mathbf{z})$. A likely token now can lead to an unlikely sequence later, which beam search partly addresses. Generation must wait for each sampled token. See [A probabilistic view](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=52) and [Decoding strategies](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=55).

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
  'def conv1d(X, W, b):',
  '    # X: (T, C); W: (s*C, C\') with odd s; b: (C\',); returns Y: (T, C\')',
  '    # zero padding, stride 1, no activation; vect flattens (s, C) row by row',
  '    ...',
].join('\n')
const tests = String.raw`
import numpy as np
_rng = np.random.default_rng(0)
def _ref(X, W, b):
    T, C = X.shape
    s = W.shape[0] // C
    k = (s - 1) // 2
    Y = np.zeros((T, W.shape[1]))
    for t in range(T):
        for a in range(W.shape[1]):
            y = b[a]
            for u in range(-k, k + 1):
                for c in range(C):
                    if 0 <= t + u < T:
                        y += W[(u + k) * C + c, a] * X[t + u, c]
            Y[t, a] = y
    return Y
for _T, _C, _Cp, _s in [(6, 2, 3, 3), (5, 1, 1, 3), (8, 3, 4, 5), (4, 2, 2, 1), (3, 2, 5, 5)]:
    _X = _rng.normal(size=(_T, _C))
    _W = _rng.normal(size=(_s * _C, _Cp))
    _b = _rng.normal(size=_Cp)
    _Y = conv1d(_X, _W, _b)
    assert _Y is not None, "the function returns None"
    assert np.shape(_Y) == (_T, _Cp), f"for T={_T}, C={_C}, C'={_Cp}, s={_s}: expected shape ({_T}, {_Cp}), got {np.shape(_Y)}"
    assert np.allclose(_Y, _ref(_X, _W, _b)), f"for T={_T}, C={_C}, C'={_Cp}, s={_s}: the outputs differ from the definition"
`
const solution = [
  'def conv1d(X, W, b):',
  '    k = (W.shape[0] // X.shape[1] - 1) // 2',
  '    Xp = np.pad(X, ((k, k), (0, 0)))',
  '    P = np.stack([Xp[t:t + 2 * k + 1].reshape(-1) for t in range(len(X))])',
  '    return P @ W + b',
].join('\n')
</script>

<BeamerFrame title="13 · A 1D convolution  ★★★">

Complete the 1D convolutional layer $\mathbf{Y}_{t,:}=\mathbf{W}^\top\operatorname{vect}(\mathbf{P}_k(t))+\mathbf{b}$ with NumPy.

<QuizCode id="5-q13" :initial-code="initialCode" :tests="tests" :solution="solution" :code-rows="5">
<template #explanation>

The rows of `P` are the flattened windows. See [1D convolutional layers](https://sscardapane.github.io/teaching-materials/pdf/nnds/Lecture_CNNs.pdf#page=36).

</template>
</QuizCode>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
const items = [
  { id: '5-q1', title: 'From fully connected to convolutional', stars: 1, slide: 3 },
  { id: '5-q2', title: 'Counting parameters', stars: 1, slide: 4 },
  { id: '5-q3', title: 'Equivariance and invariance', stars: 2, slide: 5 },
  { id: '5-q4', title: 'Receptive field', stars: 2, slide: 6 },
  { id: '5-q5', title: 'Padding, stride and pooling', stars: 1, slide: 7 },
  { id: '5-q6', title: 'Building a CNN', stars: 2, slide: 8 },
  { id: '5-q7', title: 'Depthwise-separable convolutions', stars: 2, slide: 9 },
  { id: '5-q8', title: 'Spatial and channel mixing', stars: 2, slide: 10 },
  { id: '5-q9', title: 'From text to a matrix', stars: 1, slide: 11 },
  { id: '5-q10', title: 'Byte pair encoding', stars: 2, slide: 12 },
  { id: '5-q11', title: 'Causal and dilated convolutions', stars: 2, slide: 13 },
  { id: '5-q12', title: 'Language models and decoding', stars: 2, slide: 14 },
  { id: '5-q13', title: 'A 1D convolution', stars: 2, slide: 15 },
]
</script>

<BeamerFrame title="Your answers">

<QuizSummary prefix="5-" :items="items" />

</BeamerFrame>
