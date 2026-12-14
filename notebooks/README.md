# Shared course notebooks

> [!note] Written by Codex (2026-09-14), restructured by Claude (2026-11-20)

PT01 to PT06 are maintained here as one shared set for all courses, including
NN and NNDS (Simone's decision, October 1, 2026). Lectures can select different
sections from the same notebooks; additions do not require course-specific copies.
The canonical directory is `teaching-materials/notebooks/`. The former dated
draft directory remains available in the old repository for existing links.
The original Colab notebooks and Notion page were not modified. This choice does not establish a
course-wide policy on agent use.

## Open the notebooks

These links open the current GitHub notebooks directly in Colab, without a
download/upload step. A solutions notebook is published only after its lab has
taken place (see `RELEASED` in `make_student_notebook.py`).

| Notebook | Run online | Local copy |
|---|---|---|
| PT01 · lab | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT01_Introduction_to_PyTorch.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT01_Introduction_to_PyTorch.ipynb) |
| PT01 · solutions | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT01_Introduction_to_PyTorch_solutions.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT01_Introduction_to_PyTorch_solutions.ipynb) |
| PT02 · lab | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT02_Logistic_regression.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT02_Logistic_regression.ipynb) |
| PT02 · solutions | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT02_Logistic_regression_solutions.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT02_Logistic_regression_solutions.ipynb) |
| PT03 · lab | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT03_Automatic_differentiation.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT03_Automatic_differentiation.ipynb) |
| PT03 · solutions | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT03_Automatic_differentiation_solutions.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT03_Automatic_differentiation_solutions.ipynb) |
| PT04 · lab | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT04_Convolutional_neural_networks.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT04_Convolutional_neural_networks.ipynb) |
| PT04 · solutions | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT04_Convolutional_neural_networks_solutions.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT04_Convolutional_neural_networks_solutions.ipynb) |
| PT05 · lab | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT05_Training_deeper_networks.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT05_Training_deeper_networks.ipynb) |
| PT05 · solutions | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT05_Training_deeper_networks_solutions.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT05_Training_deeper_networks_solutions.ipynb) |
| PT06 · lab | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT06_Vision_transformers.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT06_Vision_transformers.ipynb) |
| PT06 · solutions | [Open in Colab](https://colab.research.google.com/github/sscardapane/teaching-materials/blob/main/notebooks/PT06_Vision_transformers_solutions.ipynb) | [Download](https://raw.githubusercontent.com/sscardapane/teaching-materials/main/notebooks/PT06_Vision_transformers_solutions.ipynb) |

## Lab format (November 2026 redesign)

Simone asked on November 20, 2026 for labs that fit a 2–3 hour session. The
plan is in the vault note "NN and NNDS - Lab notebooks redesign (plan 2026-11-20)".

- **Core and optional parts.** Each lab has a core of a few activities, about two
  hours of work, followed by optional sections (Optional A, B, ...). Students write
  the idea from the lecture; the surrounding code is given.
- **One-line checks.** Each activity ends with a call such as `check_conv(MyConv2d)`.
  It compares the student's code with PyTorch (or with finite differences) on one or
  two realistic inputs and stops with one readable message. The check functions are
  in a collapsed Colab cell near the top ("Checks for the activities"). There are
  no checks on what PyTorch already guarantees, such as gradients of a correct
  forward pass or initialization constants.
- **Solutions notebooks.** `PTxx_..._solutions.ipynb` contains only the solutions:
  for each exercise, the lab's heading, a short explanation and the solution code,
  in the order of the lab. It is meant for reading, or for pasting a solution into
  the lab notebook to catch up. The lab notebooks have no hidden fallbacks.
- **PT04 split.** The old PT04 had two parts; Part 2 is now PT05 (training deeper
  networks), which does not depend on the student's PT04 code.

| Lab | Core activities | Optional sections |
|---|---|---|
| PT01 | Read and run Sections 1–5, short check | Tensor semantics, closer look at autograd, autograd detective, views and strides, three array functions |
| PT02 | Forward pass, loss, training step; learning-rate comparison, standard components, mini-batches and test evaluation are given | A why the largest rate wins, B a faulty training step, C a full-size mini-batch, D the same loop with an MLP, E per-example gradients, F an MLP that stores an image |
| PT03 | VJPs of `+`, `*`, `@` (matrices only), `tanh`, `relu`; `backward`; the classifier step | A an MLP with the engine, B `grad`, C Jacobians from VJPs, D JVP and VJP side by side |
| PT04 | `MyConv2d` (weights and forward, stride 1, padding), `MyMaxPool2d`, a CNN, occlusion maps | A stride, B depthwise convolutions, C translation equivariance, D locally-connected layer, E patches without copies, F receptive fields, G causal convolutions |
| PT05 | `MyBatchNorm2d` (with running statistics), a residual block and the depth experiment, `MyDropout` | A fusing BN into a convolution, B two bugs with BN, C augmentation and MixUp |
| PT06 | Data augmentation, einops and einsum examples with `batched_matmul` and `linear` in einsum, `patchify` with einops, `ImageTokenizer` (class token, positional embeddings), single-head attention, multi-head attention with einsum, a pre-normalized block, the ViT; training on CIFAR-10 and the test set are given | A attention maps of the class token, B a CNN and a frozen pre-trained ResNet-18 on small training sets |

## Files

- `instructor/PTxx_*.ipynb`: the instructor notebooks, the only files to edit.
  Cells tagged `reference` are instructor-only; cells also tagged `solution` form
  the solutions notebook; code cells tagged `exercise` are the stubs. Every stub
  must be followed by a solution cell that defines the same functions and classes
  with the same signatures. This folder is not copied to the Pages site.
- `PTxx_*.ipynb`: the student notebooks, generated from the instructor notebooks
  without reference cells and outputs.
- `PTxx_*_solutions.ipynb`: the solutions notebooks, generated for released labs.
- Matching `.html` files: reading previews of the student and solutions notebooks.
- `make_student_notebook.py`: builds the student and solutions notebooks. `--check`
  verifies that the committed notebooks match the instructor sources.
- `verify_notebooks.py`: executes every lab (unfilled student path, instructor
  notebook, completed student path) and runs `verify_regressions.py`, which checks
  that every activity check rejects plausible wrong implementations.
- `data/penguins.csv`: unscaled Palmer Penguins data, supplied for offline use.
- `kmnist/` (not tracked): KMNIST, downloaded by PT04 and PT05 on first use.
- `cifar10/` (not tracked): CIFAR-10, downloaded by PT06 on first use (about 170 MB).

```sh
python make_student_notebook.py              # after editing an instructor notebook
python verify_notebooks.py --only PT02       # one lab; without --only, all six
python verify_notebooks.py --write-outputs   # also saves instructor outputs and HTML previews
```

Open the folder in Jupyter, so `data/penguins.csv` is available relative to the
notebooks. When PT02 or PT03 is opened alone in Colab, it downloads the dataset
from the source and checks its SHA-256. If the remote file changes, use the bundled
file instead. An environment without the packages can install `requirements.txt`.

> [!note] History
> The sections below record earlier versions of the notebooks and their checks.
> Names such as "Activity 4" or "Part 2" and the check descriptions refer to the
> versions before the November 2026 redesign.

## Proposed teaching format

PT01 can be read and run from top to bottom without filling gaps. The core
ends after the classification example. The optional diagonal, normalization and cosine-similarity
functions are exercises with stubs, edge-case checks and instructor references.

PT02 supplies data handling, plotting, the model class and accuracy.
Students write the batched forward pass, a stable cross-entropy loss and the training step, then investigate
why the largest learning rate wins, a step that unintentionally accumulates gradients, and a full-size
mini-batch update. The student notebook stops
with a clear error when an activity is unfinished. Reference implementations
and automatic fallbacks exist only in the solutions notebook; they are not
present in the student `.ipynb` or its HTML preview.
PT01 closes its required portion with a readiness check on broadcasting,
gradient accumulation and shapes. Answers and runnable exercise repairs live
in its instructor notebook. The explanatory worked examples stay in both versions.

The optional tensor-semantics section implements item 25 of the shared additions
menu: students predict, diagnose and repair a broadcasted regression error, a
transposed batch and a softmax over the wrong axis. Each uses hand-checkable
values and asks for assertions that reject the original computation. The section
needs Sections 1 and 2 plus the softmax from Section 5, and no PT02 material.

Item 26 extends Sections 3 and 4 with a tensor-level view of autograd:
`requires_grad`, `is_leaf`, `grad_fn`, `grad`, and `retains_grad`, followed by
`retain_grad()`, graph lifetime, `detach()` and `no_grad()`. Worked examples show
the attributes before and after backward. Four optional detective cases ask
students to explain missing intermediate gradients, a detached new leaf,
intentional accumulation over unequal microbatches, and an in-place mutation
before backward. Instructor diagnoses and executable repairs follow the exercises.
The verifier executes those answers and checks the failures, accumulation weights,
shared storage after detaching, and the distinction between retaining gradients
and retaining the graph. The prose follows the linked PyTorch documentation and
received the same humanizer pass as the other student-facing material.

PT02 compares three learning rates from identical initial parameters over
200 full-batch updates, selecting the final model by validation loss. A separate
30-epoch mini-batch extension uses batches of 32, including a final batch of 13,
and compares equal epoch counts while explaining the unequal update counts.
Both notebooks use jaxtyping annotations with torch.Tensor at function boundaries;
annotations document shapes without enabling runtime checking.

Item 34 is an optional worked diagnostic using the fixed 200-update, learning-rate
0.1 snapshot and training data only. It compares a transparent `autograd.grad`
loop with `functional_call`, `grad` and `vmap`, verifies that their mean equals the
batch gradient, and plots gradient norm and alignment for original and deliberately
changed labels. No model is retrained or selected using this diagnostic.

Item 36 is a reader exercise for after the MLP lecture. Students receive a small
generated image, a fixed observed/held-out pixel split and a comparison brief.
Only the instructor notebook implements the four prescribed raw/Fourier and
width-16/32 runs, with checkpoints, curves, parameter counts, float32 payload sizes
including frequency buffers, and dense coordinate queries. The reference runs on
CPU without a download. It is a teaching comparison, not an image-codec benchmark.

The agent-use paragraph is a proposal: students document a hypothesis and test
suggestions against observed behavior. It does not establish a course-wide
assessment or tool policy. Reference availability, the amount of provided
code, timing, and this paragraph should be discussed in the next review.

## Changes relative to the sources

| Source material | Treatment in these copies |
| --- | --- |
| PT01 tensor introduction and indexing | Condensed around batch and feature axes and a batched linear model. |
| Storage pointers and strides | Optional, using visible mutation to explain views/copies and a short stride example; deprecated typed-storage calls removed. |
| Diagonal, normalization and cosine exercises | Optional exercises with stubs and checks (asymmetric, square and scaled inputs); constant and zero-vector conventions stated; references in the instructor notebook. |
| Profiler and compilation interlude | Deferred to performance material; no claim that compilation guarantees a speedup. |
| Autodiff | Retained with explicit leaf behavior, gradient accumulation, fresh forward passes, updates under `no_grad`, and detached logging. |
| Backward-node traversal/counting cosines | Deferred to the later autodiff unit; no private graph attributes in the required path. |
| PT02 penguin classification | Retained. Uses four unscaled numeric measurements with a fixed stratified split. |
| Pre-normalized CSV | Replaced by the dataset maintainers' unscaled CSV; normalization uses the training split only. No claim that leakage in the old CSV was established. |
| Model, loss, accuracy, training TODOs | Regrouped into six activities, with continuous runnable sections and reference fallbacks. |
| Probability-based cross-entropy | Logits-based implementation, checked against built-in loss values and gradients. |
| Training curves only | Adds validation curves, a diagnostic comparison, final test evaluation, a majority-class baseline, and a confusion matrix. |
| Framework syntax and shape annotations | Restored jaxtyping at function boundaries after instructor review, using torch.Tensor rather than the JAX-specific Array alias. Shapes remain in prose/comments too. |

The original informal, direct style informed the prose. Student-facing text was
reviewed with the humanizer skill in embedded mode. The optional coordinate-MLP
exercise is separate from the logistic-regression core. No slide content changed.

## Sources and data

- [PT01 original](https://colab.research.google.com/drive/1c1i33VUSYFb-4uGbOjBiC2XL4DnEFtxc)
- [PT02 original](https://colab.research.google.com/drive/1SKrfuCplKsDqQYgLalCPlCiYLCgJ-4Ht)
- [Notion index](https://app.notion.com/p/18c25bd12a8c8068b972f7612fcde8d5)
- [Palmer Penguins source](https://allisonhorst.github.io/palmerpenguins/)

The notebook sources were read earlier in this conversation and their Drive
metadata rechecked before revision; both modification times remain 2025-03-10.
The dataset was downloaded on 2026-09-14 from
`https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv`.
SHA-256: `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93`.
Data are CC0. Attribution: Horst, Hill and Gorman (2020), palmerpenguins;
original collection by Kristen Gorman and Palmer Station LTER. The notebook
removes only the two rows missing the selected measurements; it keeps 342
examples split into 205 training, 68 validation and 69 test examples. This is a
random within-dataset evaluation, not an island/year generalization study.

## Verification

Run `python verify_notebooks.py` from an environment containing the notebook
packages plus `nbformat`, `nbclient`, `nbconvert` and `ipykernel`. Add
`--write-outputs` to refresh instructor outputs, regenerate the unfilled student
sources and refresh all four HTML previews. The script starts
temporary local Jupyter kernels using the Python executable that invoked it.

The updated pass was checked on CPU with Python 3.9, PyTorch 2.3.0, jaxtyping 0.2.36, NumPy 1.26.4,
pandas 2.3.3, scikit-learn 1.6.1 and Matplotlib 3.8.3. Notebook checks use
nbformat 5.10.4, nbclient 0.10.2 and nbconvert 7.17.1. The notebooks have not
been run in Colab or on a GPU.

The validation covers clean execution of both notebooks, filled student
implementations, split isolation, train-only scaling, agreement with PyTorch,
and rejection of incorrect forwards, uncleared gradients and partially
completed updates. It executes the displayed PT01 exercise solutions and checks
that they reject all three original mistakes, including cases where shapes match.
It also checks the loss exercise, mini-batch counts, validation-based
selection and full-size-batch update equivalence. Plot inspection covers data, training/validation curves and
the diagnostic comparison. The seeded reference run reports validation
accuracy 68/68 for the selected learning rate (10.0), and test accuracy 67/69, compared with a test majority baseline
of 31/69. These are example results, not thresholds students must reproduce to
receive credit.

The October 1 tensor-semantics addition passed the full verifier on CPU with
Python 3.12.4, PyTorch 2.14.1, jaxtyping 0.3.11, NumPy 2.5.3, pandas 3.0.6,
scikit-learn 1.9.1 and Matplotlib 3.11.2 (nbformat 5.11.1, nbclient 0.11.0,
nbconvert 7.17.1, ipykernel 7.4.0). All notebook and exercise checks passed;
the sandbox reported process-inspection warnings during kernel shutdown.
The PT01 HTML preview was regenerated and its collapsed solution blocks checked.
Saved example outputs from the earlier pass were retained; the new exercise
cells have no saved outputs so students can predict them before execution.
The subsequent item 26 pass uses the same environment and saves outputs for the
new guided autograd examples while leaving the detective cells unexecuted in the
distributed notebook. The full verifier also runs those cells in fresh kernels.

The item 34/36 pass moves PT01 exercise answers into a separate executable
instructor notebook and generates both student sources without saved outputs.
The full verifier checks both instructor notebooks, PT01's student path and
completed PT02 student implementations. It checks loop/transform agreement,
mean-gradient equivalence, label-change isolation, zero-vector alignment handling,
fixed Fourier buffers, held-out image metrics and storage accounting. All four
image configurations improve their training MSE; no particular held-out ranking
is required to pass. Plot review covers the gradient diagnostic, sparse image
samples, reconstruction checkpoints, learning curves and dense queries.

The October 1 readability pass rewrote the markdown of both instructor notebooks
and the generated student introductions for shorter, plainer prose; code cells
are unchanged. Required and optional parts of PT01 are now signposted, including
the two optional autograd subsections inside Sections 3 and 4. PT02 gains one
discussion cell after the learning-rate comparison: the training set is linearly
separable or nearly so, so the largest rate (10.0) wins and students are pointed to
larger rates to see the unstable first updates. Corrected the PT01 reason for
updating under `no_grad`: in-place updates of leaves that require gradients are
refused outside it. The full verifier passed with the October 1 environment, and
the cited reference results did not change.

Follow-up (Simone, October 1): PT01's tensor-level autograd material (attribute
table, `x -> h -> o` walkthrough, graph lifetime, cutting a connection) moved out
of Sections 3 and 4 into an optional "closer look at autograd" section just
before the autograd detective, so the required path runs straight through
Sections 1 to 5. Detective case 3 stays. In PT02 both closing sections are
optional, with the image exercise last and framed as reusing the lab's training
loop with an MLP; its storage and extrapolation questions are now an extension.
A learning-rate instability demonstration belongs to the MLP material, since the
penguin data cannot show one.

PT02 Section 9 (Simone, October 1) trains a one-hidden-layer MLP on the penguins
with the unchanged `fit`/`training_step` code, for use after the MLP lecture.
Two questions, with instructor answers and asserted reference runs, show what
the linear model hid: `lr=10` makes the MLP's loss explode (about 2e5 in the
recorded run, NaN at 30), and zero initialization leaves every weight at zero,
so only the output bias learns. The image exercise now builds on this section.

PT02 activity revision (Simone, October 16). The original activities were too
easy for students who already had an ML course, so they now ask for more. Section 4 describes the
four parts of a step in prose; the worked step is an instructor-only cell, so
Activity 3 is written rather than copied. The suspect-step activity (now Activity 5) gives only the
function: students design the comparison, and the loss and gradient-norm plot is
an instructor-only cell. Two prompts that already appeared in the text became activities with
instructor references and student `<details>` discussions. Activity 4 covers
weight norm, continued training and direction on separable data, plus the
first updates at `lr=100` and `lr=1000`. Activity 6 checks that one shuffled
full-size `DataLoader` batch gives the full-batch update. In the recorded run
the `lr=10` norm grows from 15.8 to 23.8 over 2000 further updates, the
training loss falls without reaching zero, and the cosine between consecutive directions reaches 1.0000;
both large rates overshoot on the first update and then converge. The PT01/PT02
verifier passed on CPU (Python 3.12.4, PyTorch 2.14.1). The autodiff step was
skipped because the PT03 student source was edited by hand in `4716bcf` and no
longer matches its generator; PT03 was not changed.

PT01 activity revision (Simone, October 16). The tasks students actually work
on were too easy, so they now ask for more. The short check no longer repeats the examples shown just above it: a
square matrix where the wrong-axis mean runs silently, accumulated gradients
from two different functions followed by a stale update, and `backward()` on a
per-example loss. Its answers are executable in the instructor notebook. Tensor
challenge 3, which repeated the Section 2 centering example, became a softmax
over the batch axis that changes a predicted class while keeping the shape. The
diagonal, row-normalization and cosine functions became exercises. The verifier
checks that their tests reject a doubled main diagonal, normalization over the
wrong axis and unnormalized dot products. The autograd detective is unchanged. The PT01/PT02 verifier passed on CPU
(Python 3.12.4, PyTorch 2.14.1), with the autodiff step skipped as above.

PT03 student source (October 16). Simone's October 8 edits to the student
notebook (`4716bcf`) were moved into the instructor source and the generator: the
one-line prerequisite intro without the student-version notice or provenance note,
and the Setup and VJP wording. At Simone's request the Colab source links remain in
the Sources list. The regenerated student notebook differs from his version only by
those links, and the full verifier, including autodiff, passes again.

## PT03: automatic differentiation from scratch

> [!note] Written by Codex (2026-10-07), revised by Claude (2026-10-07)

PT01/PT02 are already migrated. This standalone lab replaces the legacy autodiff
Colab; it does not change those notebooks. Simone chose the PT03 number on
October 7 (the files were renamed from `Automatic_differentiation*`, published
the same day). The CNN/autodiff teaching order is not fixed by this number.

| Section | Supplied material | Student implementation |
| --- | --- | --- |
| 1. Setup | Dependencies and check helpers | None |
| 2. From the chain rule to VJPs | Scalar example worked by hand and checked numerically; JVP/VJP/adjoint in the slides' notation | Shape and formula prediction for $f(W)=Wx$ |
| 3. `Tensor` | Immutable float64 wrapper with operator overloading, `-`, transpose, sum, `tanh`/`relu` wrappers, Matplotlib graph drawer | Shared-node prediction |
| 4. Activity 1 | Separate checks per step, with PyTorch, finite differences and the VJP definition | 1a addition, multiplication and four matmul cases; 1b `sum_to_shape`; 1c `tanh_vjp` and `relu_vjp` |
| 5. Activity 2 | Shared-graph example with a live premature backward (12 instead of 44), `initial_adjoints` | Iterative topological order and reverse accumulation |
| 6. Activity 3 | PT02 data split/scaling, stable mean cross-entropy with VJP, PyTorch reference | `classifier_step` with both parameter updates |
| 7. Training | 60 full-batch updates, training/validation plot, validation accuracy | Interpret agreement |
| 8. What you built | Limits of the engine and four discussion questions | Discussion (answers in the instructor copy) |
| Optional A–D | PT02's 16-unit ReLU MLP trained with both engines from identical weights; `grad`; Jacobian from basis seeds; worked JVP/VJP comparison | `mlp_step`, `grad`, `jacobian` |

**Terminology.** The October 7 revision aligns the lab with the current lecture
deck, which uses $\partial f(x)[u]$ (JVP), $\partial f(x)^*[v]$ (VJP, the adjoint
map) and VJP methods on primitives. It never uses "cotangent" or "pullback".
Functions are therefore `*_vjp`, the per-node values are called adjoints, and the
JAX terms are mentioned once as synonyms. The slide formulas are images; their
notation was taken from the deck's text and the October 7 slide review note,
because a fresh PDF export was unavailable. Slide 79 still links the legacy
Colab and should point to PT03 when the deck is corrected.

The engine stores adjoints in a fresh dictionary on every backward call,
including for constant leaves; it has no persistent `.grad` or `requires_grad`
interface. Broadcast reduction happens in the `Tensor` wrapper, so students write
each local rule as if shapes matched and then implement `sum_to_shape` as a
separate step. Matrix products support vectors and matrices only, and backward
returns NumPy arrays, so there is no higher-order differentiation.

The student source contains stubs and no hidden reference fallbacks; cells
tagged `reference` are removed by the generator. Both HTML previews follow the
same separation, and the site builder picks up the renamed files automatically.

The October 7 revision was checked on CPU with Python 3.12.4, NumPy 2.5.3 and
PyTorch 2.14.1. Instructor execution and the completed student path passed,
including all optional sections; the unfilled student path stops at Activity 1a.
Negative checks reject wrong-axis reduction, swapped multiplication factors, a
reversed outer product, `tanh` derivative applied to the output, ReLU passing
gradient at 0, overwritten adjoints, premature traversal, a frozen bias and a
summed rather than mean loss. The MLP section matches PyTorch's SGD to 1e-8 over
200 updates (validation accuracy 0.985 in the recorded run; the linear model
reaches 0.956 after 60 updates). Graph and training plots were reviewed visually.
The notebooks have not been executed in Colab. Student-facing prose received the
humanizer pass in embedded mode.

For a focused check or refresh:

```sh
python verify_notebooks.py --only-autodiff
python verify_notebooks.py --only-autodiff --write-outputs
```

The default `python verify_notebooks.py` checks all three labs. Runtime packages
are unchanged.

## PT04: convolutional neural networks from scratch

> [!note] Written by Claude (2026-10-26)

PT04 replaces Simone's Colab lab "Convolutional neural networks (from scratch)"
(`Lab-CNN.ipynb`). Simone chose, on October 26, one notebook in two parts (he can
split it in class), KMNIST as the dataset, a plain PyTorch training loop instead of
PyTorch Lightning, and all the proposed additions, split into required and optional
sections and rated with the same stars as the quiz (★ apply a rule, ★★ combine
ideas or spot a bug, ★★★ go beyond the slides). The same rating was added to PT01,
PT02 and PT03 for uniformity.

| Section | Supplied material | Student implementation |
| --- | --- | --- |
| 1. Setup and data | KMNIST, a 54,000/6,000 split with train-only standardization, loaders, `fit`/`evaluate` | None |
| 2. Layers are modules | `nn.Conv2d` shape prediction, a complete `MyLinear` with He initialization | Prediction |
| 3. Activity 1 ★★ | `unfold` on a tiny image; the lecture's $W^\top U(X)$ formula | `MyConv2d` with stride and padding, checked against `F.conv2d` values and gradients |
| 4. Activity 2 ★ | Gradient-routing demonstration | `MyMaxPool2d`, `global_avg_pool` |
| 5. Activity 3 ★★ | `SeparableConv2d`, parameter counts | `MyDepthwiseConv2d` (checked against `groups=C`) |
| 6. Activity 4 ★ | MLP baseline on flattened pixels, training curves | `MyCNN` from the student's layers only |
| 7. Activity 5 ★★ | `shift`, accuracy under shifts for CNN and MLP | `equivariance_error`; border, stacking and pooling questions |
| 8. Activity 6 ★★ | First-layer filters and feature maps | `occlusion_map` |
| 9. Test set | Validation/test comparison | Discussion |
| 10. Activity 7 ★★ | Lecture notation ($\gamma$, $\beta$, $m=0.1$, unbiased running variance) | `MyBatchNorm2d`, checked against `F.batch_norm` in both modes and over three updates |
| 11. Activity 8 ★★ | The lecture's fusion formulas | `fuse_conv_bn` |
| 12. Activity 9 ★★ | A small BN network and two buggy snippets | Diagnoses and `safe_evaluate` |
| 13. Activity 10 ★ | The lecture's depth experiment at small scale | `ResidualBlock` (plain, BN and residual variants) |
| 14. Activity 11 ★ | "Dropout today" framing | `MyDropout` |
| Optional A–E | Locally-connected layer ★★★, patches as a strided view with memory and timing comparison ★★★, receptive fields by autograd ★★, causal 1D convolutions ★★, augmentation ★ and MixUp ★★ | One function or class each |

**Changes relative to the Colab.**

| Source material | Treatment in PT04 |
| --- | --- |
| `MyLinear` warm-up TODO | Supplied as a worked example (PT01 feedback: exercises too simple) |
| `MyConv2d` (unit stride, "same" padding) | Adds stride and arbitrary padding; checked against PyTorch values and gradients, not only shapes |
| Locally-connected layer (optional) | Kept as Optional A, with a check that changing one kernel changes one output position |
| `MyMaxPool2d`, shape-only checks | Kept; adds global average pooling, non-divisible sizes and gradient checks |
| Dropout check `(dropout(xb) == 0).any()` | Replaced: on unnormalized KMNIST it passed with no dropout at all, since the images contain many zeros. Checks drop rate, scaling, gradient and fresh masks |
| BN with $\alpha, \beta$ and momentum 0.9 on the new value | Lecture notation and PyTorch's convention ($m = 0.1$ on the new value, unbiased running variance); multi-channel checks in both modes |
| Augmentation TODO at the start | Moved to Optional E, together with MixUp |
| Lightning wrapper, TensorBoard, test set used for validation | Plain mini-batch loop, matplotlib curves, a validation split; the test set is used once |
| jaxtyping `Array` annotations | `torch.Tensor`, as in PT01 and PT02 |
| Not in the Colab | Depthwise convolutions, equivariance, occlusion maps, BN fusion and detective, residual blocks and depth experiment, receptive fields, strided views, causal convolutions |

The student-facing prose follows the voice of the original Colab (its "TODO"
prompts and hints are kept where the exercise survived) and received the
humanizer pass in embedded mode.

**Verification (October 26).** `python verify_notebooks.py --only-cnn`
checks that the student notebook matches its generator and contains no reference
cells or outputs, that the unfilled student notebook stops at Activity 1, that
the instructor notebook runs end to end (about 10 minutes on a Mac Studio CPU),
and that the completed student notebook passes every check while rejecting 29
plausible wrong implementations (for example a convolution that mixes positions
and channels, overlapping pooling windows, a biased running variance or flipped
momentum, BN fusion without the convolution bias, a ReLU before the residual sum,
dropout without rescaling). The completed path uses shorter training runs; the
instructor outputs are the full runs. Python 3.12, PyTorch 2.14.1, torchvision
0.29.1, CPU only; not yet run in Colab or on a GPU.

Recorded results: the CNN (56,394 parameters) reaches 96.8% validation and 91.6%
test accuracy after 4 epochs, the MLP (101,770 parameters) 94.2% and 87.1%. The
depth experiment reproduces the lecture's pattern (plain networks at chance from
18 layers, plain + BN degrading at 34, residual + BN lowest training loss at every
depth). These are example results, not thresholds students must reproduce.
The full suite (`python verify_notebooks.py`) passed for PT01–PT03 with the star
ratings; their saved outputs were not regenerated.
