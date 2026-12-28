---
theme: default
layout: full
title: "NNDS 2026 — Self-evaluation quiz 8: Automatic differentiation"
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

<!-- Written by Claude (2026-12-28): self-evaluation quiz for the L8 Google
     Slides deck (slides 1-79 only: "Beyond forward- and backward-mode" was
     excluded at Simone's request), following Quiz_7_transformers.md.
     Explanations link to the individual slides by their id. -->

<BeamerTitle lecture="Self-evaluation quiz" subtitle="8. Automatic differentiation" />

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="How this quiz works">

There are 15 questions in total, each graded 1 to 3 stars based on expected difficulty. Questions 7, 8 and 12 are optional: they ask you to work with inner products and to compute gradients on your own.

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
  { text: String.raw`Numeric differentiation applies the definition of derivative with a small, finite displacement.`, correct: true },
  { text: String.raw`Numeric differentiation is exact if the displacement is small enough.` },
  { text: String.raw`Autodiff combines the derivatives of the primitives in a program.`, correct: true },
  { text: String.raw`Autodiff first builds a symbolic formula for the whole gradient.` },
  { text: String.raw`To add a new primitive to an autodiff framework, we also need its JVP or VJP.`, correct: true },
  { text: String.raw`Autodiff approximates derivatives with a 1st-order expansion.` },
]
</script>

<BeamerFrame title="1 · Three ways to compute derivatives  ★">

Which statements are true?

<QuizChoice id="8-q1" :options="options" multiple :columns="2">
<template #explanation>

A finite displacement leaves an approximation error, and a very small one amplifies the rounding errors. Autodiff applies the chain rule to the exact derivative of each primitive, so its only error is the floating-point rounding. See [Symbolic and numeric differentiation](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4760), [Automatic differentiation is about computer programs](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4769) and [Multiple primitives](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5162).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="2 · A directional derivative  ★">

Consider $f(x)=x_1^2+3x_1x_2$. What is the directional derivative $\partial f(x)[u]$ at $x=(1,2)$, in the direction $u=(2,-1)$?

<QuizInput id="8-q2" kind="number" :expected="13" :tolerance="0" solution="$13$">
<template #explanation>

The gradient is $\nabla f(x)=(2x_1+3x_2,\;3x_1)=(8,3)$, and $\partial f(x)[u]=\langle\nabla f(x),u\rangle=8\cdot2-3\cdot1=13$. Note that the result depends on the length of $u$, which is not normalized here: with the unit vector $u/\lVert u\rVert=(2,-1)/\sqrt{5}$ we would get $13/\sqrt{5}\approx5.81$, the slope of $f$ in that direction. See [Directional derivatives](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4883) and [Gradients are all we need](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4892).

</template>
</QuizInput>

<div class="quiz-footnote">As in the slides, we assume that the rows of the Jacobian correspond to the outputs, and its columns to the inputs.</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="3 · Shape of a Jacobian  ★">

A network computes $f(x)=A\,\phi(Bx)$, with $x\in\mathbb{R}^{10}$, $B\sim(64,10)$, $A\sim(3,64)$ and $\phi$ an elementwise activation function. What is the shape of the Jacobian $\partial f(x)$?

<QuizInput id="8-q3" kind="shape" :expected="[3, 10]" solution="$(3, 10)$">
<template #explanation>

The Jacobian has one row per output and one column per input. By the chain rule it is $A\,\text{diag}(\phi^\prime(Bx))\,B$, with shapes $(3,64)$, $(64,64)$ and $(64,10)$. The hidden size disappears in the product. See [Jacobians](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4902), [Chain rule for Jacobians](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4911) and [Another example](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4948).

</template>
</QuizInput>

<div class="quiz-footnote">As in the slides, we assume that the rows of the Jacobian correspond to the outputs, and its columns to the inputs.</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`$\partial f(x)[e_i]$ is the $i$-th row of the Jacobian.` },
  { text: String.raw`$\partial f(x)^*[e_j]$ contains the $j$-th row of the Jacobian.`, correct: true },
  { text: String.raw`$\langle\partial f(x)[u],v\rangle=\langle u,\partial f(x)^*[v]\rangle$.`, correct: true },
  { text: String.raw`If $m=1$, the VJP with $v=1$ is $\nabla f(x)$.`, correct: true },
  { text: String.raw`If $f$ is not linear, the JVP is not linear in $u$.` },
  { text: String.raw`In the VJP, $v$ has the same shape as the input $x$.` },
]
</script>

<BeamerFrame title="4 · JVPs and VJPs  ★★">

Let $f:\mathbb{R}^p\to\mathbb{R}^m$ be differentiable, with $\partial f(x)$ its Jacobian matrix, and $u,v$ any two directions. Which statements are true?

<QuizChoice id="8-q4" :options="options" multiple :columns="2">
<template #explanation>

The JVP is $\partial f(x)u$ with $u\in\mathbb{R}^p$, so $e_i$ selects a column. The VJP is $\partial f(x)^\top v$ with $v\in\mathbb{R}^m$, so $e_j$ selects a row. Both are linear in the direction for any fixed $x$, even when $f$ is not. See [Jacobian-vector product](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4921), [Derivatives as linear maps](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4963) and [What about VJPs?](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5123).

</template>
</QuizChoice>

<div class="quiz-footnote">As in the slides, we assume that the rows of the Jacobian correspond to the outputs, and its columns to the inputs.</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="5 · A VJP by hand  ★★">

Consider $f(x)=\text{ReLU}(Wx)$ with $W=\begin{bmatrix}1&2\\1&-3\end{bmatrix}$ and $x=(1,1)$. The VJP with $v=(2,5)$ is a vector with two elements: what is the **second** one?

<QuizInput id="8-q5" kind="number" :expected="4" :tolerance="0" solution="$4$">
<template #explanation>

We have $Wx=(3,-2)$, so $\phi^\prime(Wx)=(1,0)$. Going from the output to the input, the VJP of the ReLU gives $\phi^\prime(Wx)\odot v=(2,0)$, and the VJP of the matrix product gives $W^\top(2,0)=(2,4)$. No Jacobian of the ReLU is needed. See [Jacobian-vector product](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4921), [Finally… an example!](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4934) and [Another example](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4948).

</template>
</QuizInput>

<div class="quiz-footnote">As in the slides, we assume that the rows of the Jacobian correspond to the outputs, and its columns to the inputs.</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="6 · A sparse Jacobian  ★★">

Consider $f(W)=Wx$ as a function of $W\sim(3,4)$, for a fixed $x\in\mathbb{R}^4$ with no zeros. If we materialize its derivative as a hyper-matrix with $3\cdot3\cdot4=36$ entries, how many of them are different from zero?

<QuizInput id="8-q6" kind="number" :expected="12" :tolerance="0" solution="$12$">
<template #explanation>

Output $i$ is $\sum_k W_{ik}x_k$: it depends only on row $i$ of $W$, with partial derivatives $x_1,\ldots,x_4$. This gives $4$ nonzero entries for each of the $3$ outputs. The JVP $\partial f(W)[V]=Vx$ computes the same map without storing any of the zeros. See [The example broke](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4995) and [Back to our example](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5146).

</template>
</QuizInput>

<div class="quiz-footnote">As in the slides, we assume that the rows of the Jacobian correspond to the outputs, and its columns to the inputs.</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`$\langle X,Y\rangle=\text{Tr}(X^\top Y)$ is the sum of the elementwise products of $X$ and $Y$.`, correct: true },
  { text: String.raw`The functional $f(A)=\text{Tr}(A)$ can be written as $\langle B,A\rangle$ with $B=I$.`, correct: true },
  { text: String.raw`With $\langle X,Y\rangle=\text{Tr}(X^\top Y)$, the gradient of $f(X)=\langle B,X\rangle$ is $B^\top$.` },
  { text: String.raw`Changing the inner product changes the directional derivative $\partial f(x)[u]$.` },
  { text: String.raw`Changing the inner product can change the gradient.`, correct: true },
  { text: String.raw`Linear functionals on matrices cannot be written as inner products.` },
]
</script>

<BeamerFrame title="7 · Inner products and gradients (optional)  ★★">

Which statements are true?

<QuizChoice id="8-q7" :options="options" multiple :columns="2">
<template #explanation>

The directional derivative is a limit that involves no inner product. The gradient is defined by $\partial f(x)[u]=\langle\nabla f(x),u\rangle$, so it changes with the inner product to keep the left side fixed. For $f(X)=\langle B,X\rangle$ we have $\partial f(X)[U]=\langle B,U\rangle$, so the gradient is $B$, with the same shape as $X$. See [Inner product spaces](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5025), [Linear functionals](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5041), [Examples of linear functionals](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5053), [Defining the gradients](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5077) and [Side note](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5085).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`$\partial f(X)[U]=2XU$ for all $X,U$.` },
  { text: String.raw`$\partial f(X)^*[V]=VX^\top+X^\top V$.`, correct: true },
  { text: String.raw`$\partial f(X)^*[V]=VX+XV$ for all $X,V$.` },
  { text: String.raw`$\partial g(W)^*[y]=yx^\top$, shaped like $W$.`, correct: true },
  { text: String.raw`Materializing $\partial f(X)$ gives a hyper-matrix with $n^4$ entries.`, correct: true },
  { text: String.raw`$\partial g(W)^*[y]=W^\top y$.` },
]
</script>

<BeamerFrame title="8 · Derivatives with matrices (optional)  ★★★">

Consider $f(X)=X^2$ with $X\sim(n,n)$, whose JVP is $\partial f(X)[U]=UX+XU$, and $g(W)=Wx$. We use $\langle X,Y\rangle=\text{Tr}(X^\top Y)$. Which statements are true?

<QuizChoice id="8-q8" :options="options" multiple :columns="2">
<template #explanation>

Matrices do not commute in general, so $UX+XU$ is not $2XU$. For the adjoint, $\text{Tr}((UX+XU)^\top V)=\text{Tr}(U^\top VX^\top)+\text{Tr}(U^\top X^\top V)=\langle U,VX^\top+X^\top V\rangle$. In the same way, $\langle Vx,y\rangle=\langle V,yx^\top\rangle$; $W^\top y$ is the VJP with respect to $x$, not $W$. See [Materializing the maps (2)](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5102), [Materializing the maps (3)](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5113), [What about VJPs?](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5123) and [Back to our example](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5146).

</template>
</QuizChoice>

<div class="quiz-footnote">As in the slides, we assume that the rows of the Jacobian correspond to the outputs, and its columns to the inputs.</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="9 · Counting reverse-mode calls  ★">

We need the complete Jacobian of a program $f:\mathbb{R}^{1000}\to\mathbb{R}^{10}$. How many times do we call reverse-mode autodiff, with one direction $v$ per call?

<QuizInput id="8-q9" kind="number" :expected="10" :tolerance="0" solution="$10$">
<template #explanation>

Each reverse-mode call with $v=e_j$ returns one row, and the Jacobian has $10$ rows. Forward-mode returns one column per call, so it would need $1000$ calls. For a scalar loss, a single reverse-mode call gives the whole gradient. See [Forward-mode](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5277) and [Reverse-mode and the complete Jacobian](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5347).

</template>
</QuizInput>

<div class="quiz-footnote">As in the slides, we assume that the rows of the Jacobian correspond to the outputs, and its columns to the inputs.</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`Forward-mode computes the derivatives while the original program runs.`, correct: true },
  { text: String.raw`Reverse-mode stores the intermediate values needed by the VJPs.`, correct: true },
  { text: String.raw`Forward-mode must also store all the intermediate values.` },
  { text: String.raw`For $f:\mathbb{R}\to\mathbb{R}^{1000}$, forward-mode gives the complete Jacobian in one call.`, correct: true },
  { text: String.raw`We train with reverse-mode because it needs less memory than forward-mode.` },
  { text: String.raw`In reverse-mode, a primitive can return its output and its VJP function.`, correct: true },
]
</script>

<BeamerFrame title="10 · Forward-mode and reverse-mode  ★★">

Which statements are true?

<QuizChoice id="8-q10" :options="options" multiple :columns="2">
<template #explanation>

Forward-mode can discard the previous values, but it needs one call per input. Reverse-mode uses more memory; we choose it because the loss is a single output, so one call is enough. See [Forward-mode autodiff](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5319), [Reverse-mode](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5325), [Reverse-mode as a closure](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5370) and [Reverse-mode autodiff](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5405).

</template>
</QuizChoice>

<div class="quiz-footnote">As in the slides, we assume that the rows of the Jacobian correspond to the outputs, and its columns to the inputs.</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`<code>grad_fn</code> points to the backward node of the operation that produced the tensor.`, correct: true },
  { text: String.raw`Each call to <code>backward()</code> overwrites the <code>grad</code> of the parameters.` },
  { text: String.raw`<code>requires_grad=True</code> marks a tensor whose gradient we need.`, correct: true },
  { text: String.raw`The <code>backward</code> method of a <code>torch.autograd.Function</code> computes a JVP.` },
  { text: String.raw`A parameter created by the user has no <code>grad_fn</code>.`, correct: true },
  { text: String.raw`<code>grad</code> stores the complete Jacobian of the tensor.` },
]
</script>

<BeamerFrame title="11 · Inside a PyTorch tensor  ★">

Which statements about PyTorch are true?

<QuizChoice id="8-q11" :options="options" multiple :columns="2">
<template #explanation>

Gradients are accumulated in <code>grad</code>, which is why we reset them at every training step. The method <code>backward(ctx, v)</code> receives a direction $v$ in the output space and returns the VJP. A parameter is a leaf: no operation produced it. See [Unpacking the PyTorch tensor](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5182).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="12 · A value used twice (optional)  ★★">

A program computes $u=2x$, then $a=3u$ and $b=u^2$, and returns $y=ab$. Run reverse-mode autodiff by hand at $x=1$, starting from $v=1$. What is the derivative of $y$ with respect to $x$?

<QuizInput id="8-q12" kind="number" :expected="72" :tolerance="0" solution="$72$">
<template #explanation>

The forward sweep gives $u=2$, $a=6$, $b=4$. In the backward sweep, $a$ receives $b=4$ and $b$ receives $a=6$. Then $u$ receives $4\cdot3=12$ from $a$ and $6\cdot2u=24$ from $b$, and we sum them: $36$. Finally, $x$ receives $36\cdot2=72$. As a check, $y=24x^3$, whose derivative at $1$ is $72$. See [Computational graphs (fan-in)](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5428) and [Computational graphs (fan-out)](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5454).

</template>
</QuizInput>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'

const options = [
  { text: String.raw`A primitive with two inputs has one VJP for each input.`, correct: true },
  { text: String.raw`If the output of a node is used by two nodes, the two VJPs are summed.`, correct: true },
  { text: String.raw`Since the contributions are summed, we can visit the nodes in any order.` },
  { text: String.raw`A node is processed only after all the nodes that use its output.`, correct: true },
  { text: String.raw`Visiting the nodes in the opposite order of their execution is always valid.`, correct: true },
  { text: String.raw`For $y=x\cdot x$, the gradient of $x$ receives a single contribution.` },
]
</script>

<BeamerFrame title="13 · Backward on a graph  ★★">

Which statements about reverse-mode on a computational graph are true?

<QuizChoice id="8-q13" :options="options" multiple :columns="2">
<template #explanation>

If we process a node too early, it propagates a sum that is still incomplete. A program can only use values it has already computed, so its execution order is a topological order, and the opposite order is a valid one for the backward pass. In $y=x\cdot x$, the two inputs contribute $x$ each, giving $2x$. See [Computational graphs (fan-in)](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5428) and [Computational graphs (fan-out)](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5454).

</template>
</QuizChoice>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
</script>

<BeamerFrame title="14 · Gradient checkpointing  ★★">

A network has $12$ blocks. In the forward pass we only store the outputs of blocks $4$, $8$ and $12$. During the backward pass, the outputs we did not store are recomputed once, starting from the closest checkpoint. How many times do we run a block forward **in total**, over the forward and backward passes?

<QuizInput id="8-q14" kind="number" :expected="21" :tolerance="0" solution="$21$">
<template #explanation>

The forward pass runs $12$ blocks. The outputs of $12-3=9$ blocks were not stored, and each is recomputed once, for a total of $12+9=21$, or $1.75$ times the forward computation. In the example of the slides, one block out of four is recomputed: $5/4=1.25$ times. See [Gradient checkpointing](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5418) and [An example of checkpointing](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5423).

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
  'def softmax_vjp(x):',
  '    # x: (n,). Returns y and a function vjp, where vjp(v) has shape (n,)',
  '    ...',
].join('\n')
const tests = String.raw`
import numpy as np
_rng = np.random.default_rng(0)
for _n in [1, 4, 7]:
    _x = _rng.normal(size=_n)
    _out = softmax_vjp(_x.copy())
    assert isinstance(_out, tuple) and len(_out) == 2, "return two values: y and the function vjp"
    _y, _vjp = _out
    assert callable(_vjp), "the second value must be a function"
    _ry = np.exp(_x) / np.exp(_x).sum()
    assert np.shape(_y) == (_n,) and np.allclose(_y, _ry), f"for n={_n}: y is not the softmax of x"
    _J = np.diag(_ry) - np.outer(_ry, _ry)
    for _ in range(2):
        _v = _rng.normal(size=_n)
        _g = _vjp(_v.copy())
        assert _g is not None, "vjp returns None"
        assert np.shape(_g) == (_n,), f"for n={_n}: expected vjp(v) of shape ({_n},), got {np.shape(_g)}"
        assert np.allclose(_g, _J.T @ _v), f"for n={_n}: vjp(v) differs from the transposed Jacobian times v"
_n = 1000000
_x, _v = _rng.normal(size=_n), _rng.normal(size=_n)
_ry = np.exp(_x) / np.exp(_x).sum()
try:
    _y, _vjp = softmax_vjp(_x.copy())
    _g = _vjp(_v.copy())
except (MemoryError, ValueError):
    _g = None
assert _g is not None, "with n = 1000000 the Jacobian does not fit in memory: compute the VJP without building it"
assert np.allclose(_g, _ry * _v - _ry * (_ry @ _v), rtol=1e-6, atol=1e-12), "for n=1000000: wrong VJP"
`
const solution = [
  'def softmax_vjp(x):',
  '    y = np.exp(x - x.max())',
  '    y = y / y.sum()',
  '    def vjp(v):',
  '        return y * (v - y @ v)',
  '    return y, vjp',
].join('\n')
</script>

<BeamerFrame title="15 · A VJP without the Jacobian  ★★★">

The softmax $y=\text{softmax}(x)$ has Jacobian $\text{diag}(y)-yy^\top$. Complete a function that returns $y$ and its VJP, as in reverse-mode autodiff. The VJP must work for $n=10^6$, without building the Jacobian.

<QuizCode id="8-q15" :initial-code="initialCode" :tests="tests" :solution="solution" :code-rows="5">
<template #explanation>

The Jacobian is symmetric, so the VJP is $(\text{diag}(y)-yy^\top)v=y\odot v-y\,(y^\top v)$: one inner product and elementwise operations, with a cost linear in $n$. The function <code>vjp</code> is a closure: it keeps $y$ from the forward pass until the backward sweep calls it. See [Derivatives as linear maps](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4963), [Gradients as computer programs](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_4987) and [Reverse-mode as a closure](https://docs.google.com/presentation/d/1RV6QapVTqQkmM1RO2OfYFU6XjqvxdLVSnTPT65gsISQ/edit#slide=id.h36fc6b1639c6d296_1_5370).

</template>
</QuizCode>

<div class="quiz-footnote">As in the slides, we assume that the rows of the Jacobian correspond to the outputs, and its columns to the inputs.</div>

</BeamerFrame>

---
layout: full
---

<script setup>
import BeamerFrame from '../components/BeamerFrame.vue'
const items = [
  { id: '8-q1', title: 'Three ways to compute derivatives', stars: 1, slide: 3 },
  { id: '8-q2', title: 'A directional derivative', stars: 1, slide: 4 },
  { id: '8-q3', title: 'Shape of a Jacobian', stars: 1, slide: 5 },
  { id: '8-q4', title: 'JVPs and VJPs', stars: 2, slide: 6 },
  { id: '8-q5', title: 'A VJP by hand', stars: 2, slide: 7 },
  { id: '8-q6', title: 'A sparse Jacobian', stars: 2, slide: 8 },
  { id: '8-q7', title: 'Inner products and gradients (optional)', stars: 2, slide: 9 },
  { id: '8-q8', title: 'Derivatives with matrices (optional)', stars: 3, slide: 10 },
  { id: '8-q9', title: 'Counting reverse-mode calls', stars: 1, slide: 11 },
  { id: '8-q10', title: 'Forward-mode and reverse-mode', stars: 2, slide: 12 },
  { id: '8-q11', title: 'Inside a PyTorch tensor', stars: 1, slide: 13 },
  { id: '8-q12', title: 'A value used twice (optional)', stars: 2, slide: 14 },
  { id: '8-q13', title: 'Backward on a graph', stars: 2, slide: 15 },
  { id: '8-q14', title: 'Gradient checkpointing', stars: 2, slide: 16 },
  { id: '8-q15', title: 'A VJP without the Jacobian', stars: 3, slide: 17 },
]
</script>

<BeamerFrame title="Your answers">

<div style="font-size: 0.82em">

<QuizSummary prefix="8-" :items="items" />

</div>

</BeamerFrame>
