# Changelog

## 2026-12-29

> [!note] Written by Claude (2026-12-29)

- New self-evaluation quiz `Quiz_10_recurrent_models` (10 questions: five
  multiple choice, four numeric, one code) for *Recurrent models*, without the
  linearized transformer. Questions 8, 9 and 10, on structured SSMs and the
  sections after them, are optional. Every NNDS 2026 lecture from L2 on now has
  a quiz.

## 2026-12-28

> [!note] Written by Claude (2026-12-28)

- New self-evaluation quiz `Quiz_8_autodiff` (15 questions: seven multiple
  choice, six numeric, one shape, one code) for the lecture *Automatic
  differentiation*, up to and including the computational graph slides
  (*Beyond forward- and backward-mode* is not covered). Explanations link to
  the individual slides of the Google Slides deck by slide id. After Simone's
  review: questions 7, 8 and 12 are optional, questions 1 and 2 are reworded,
  and a footnote states the Jacobian layout (outputs on the rows).
- New self-evaluation quiz `Quiz_9_modern_transformers` (10 questions: five
  multiple choice, four numeric, one code; question 8 is optional) for *Modern transformers*, without
  the optional slides and sliding-window attention. On the NNDS course page
  *Modern transformers* is now L9 and *Recurrent models* L10.
- The PT03 autodiff solutions are now linked from the NNDS course page (PT06
  there).

## 2026-12-17

> [!note] Written by Claude (2026-12-17)

- Modern transformers: new section *Prefill and decode* right after the
  template slide (prompt and generated rows through one block, only the last
  row predicts the next token; the cost of one layer on $t$ tokens drawn on the
  matrix shapes, $\mathcal{O}(tD^2+t^2D)$; the KV cache bringing a decode step
  to $\mathcal{O}(D^2+tD)$, linear in $t$). The old prefill/decode table slide
  is folded in; the MoE slides now refer to decode steps. Exported to
  `pdf/nn/NN2627_Modern_transformers.pdf` (63 pages) and
  `pdf/nnds/Lecture_modern_transformers.pdf` (54 pages).

## 2026-12-15

> [!note] Written by Claude (2026-12-15)

- NNDS recurrent models: new subsection *Vanishing and exploding gradients*
  after BPTT (the gradient as a product of Jacobians; activation and weight
  factors, residual Jacobian, gradient clipping; why recurrences are worse,
  with Bengio et al. 1994 and Pascanu et al. 2013). The *Issues* slide drops
  the pointer to the book. *Forgetting in a matrix state* opens by relating
  linear attention (no forgetting) and Mamba (decay on a vector state).
  Exported (with Simone's final fixes) to `pdf/nnds/Lecture_recurrent_models.pdf`,
  53 pages.
- New self-evaluation quiz `Quiz_7_transformers` (15 questions: eight
  multiple choice, five numeric, one shape, one code) for the lecture
  *Attention and the transformer*: from convolutions to non-local weights, the
  √D scaling, cross-attention shapes, the causal mask, queries/keys/values,
  the block, permutation equivariance, sinusoidal embeddings and shifts,
  parameter counts, one row of causal attention, cost, ViT tokens, practical models, and a NumPy
  causal self-attention layer. Explanations link to the exported PDF pages.
- Quiz 7 revised after review: no Bahdanau or linear associative memory
  options; question 11 (attention memory in GB) replaced by one row of causal
  attention (new id `7-q11b`).

## 2026-12-14

> [!note] Written by Claude (2026-12-14)

- PT06 Vision transformers: solutions released (`RELEASED` now includes every
  lab); `PT06_Vision_transformers_solutions.ipynb` and its HTML preview
  generated, and linked from the notebooks README.

## 2026-12-11

> [!note] Written by Claude (2026-12-11)

- Modern transformers (NN and NNDS, shared source; PDFs not exported yet):
  restructured into four parts, one per component of the pre-normalized
  block (normalization, positions, MLP, attention). Each part opens with the
  block figure with that component highlighted (`\partslide`, `\blockmap` in
  `shared/style/content.tex`). The opening slide presents the block as a
  template, with common choices per component. Attention is organized around
  a prefill/decode time and memory table and a closing table with one row per
  technique (KV cache, GQA, sliding window, online softmax). The online softmax
  is rewritten as merging two chunks. New "One modern block" slide replaces
  "From 2017 to today"; "Prefill and decode" and "The bottlenecks of
  inference" are merged into the cost table and the KV cache slide.
- New `optional` environment: grey band labelled "Optional" and a grey canvas.
  Optional slides lose "(optional)" in their titles; ALiBi, load balancing,
  MoE at inference, HBM vs SRAM and quantization moved off the main path.

## 2026-12-10

> [!note] Written by Claude (2026-12-10)

- New self-evaluation quiz `Quiz_6_deeper_models` (15 questions: eight
  multiple choice, six numeric, one code) for the lecture *Building deeper
  models*: BN, running averages, BN folding, LN and RMSNorm, scale invariance
  and weight decay, γ and β, residual blocks, regularization, CutMix, dropout,
  and a NumPy BN training step. Explanations link to the exported PDF pages.
- Quiz 5: the summary slide now also shows the 1D convolution question with
  three stars.

## 2026-12-04

> [!note] Written by Claude (2026-12-04)

- PT06: new Section 3 *einops and einsum*, between data augmentation and the
  patches. Worked examples, each compared with plain PyTorch: `rearrange`
  (transpose, merge, split, four images side by side), `reduce` (2×2 average
  pooling), `repeat`, and `torch.einsum` from a transpose to a matrix product.
  New Activity 2 (★): `batched_matmul` and `linear` with one `einsum` each,
  checked against `torch.bmm` and `F.linear` (`check_einsum`, with five new
  regression cases). Later activities and sections move up by one; the einops
  and einsum paragraphs of the patch and multi-head activities now point to
  Section 3. The multi-head stub's error message said "Activity 2"; it now
  names its own activity.

## 2026-12-03

> [!note] Written by Claude (2026-12-03)

- PT06 *Vision transformers* merged to main: the student notebook is published,
  the solutions stay unpublished until after the lab.
- New HTML deck `Lecture_modern_transformers_demos` with the RoPE dial and the
  mask/ALiBi explorer, moved from `Lecture_transformers_demos` since relative
  positional embeddings are now in the modern deck. `NNDS_demos` lists it.
- Induction-head demo redesigned: the two copies of the sequence side by side,
  row-aligned, with lines from the selected query to the tokens it attends to,
  the loss beside each token, two heads (induction 5.5, previous token 4.11)
  instead of five, and a sentence explaining the current selection.
- Quiz 5 (CNNs): the 1D convolution code question is marked ★★★.
- New `pdf/nnds/Lecture_autodiff.pdf` (84 pp), exported from Simone's Google
  Slides deck *Into the land of automatic differentiation*; no LaTeX source.
- New self-evaluation quiz `Quiz_5_cnns` (13 questions: nine multiple choice,
  three numeric, one code) for the CNN lecture.

## 2026-12-02 (evening, PT06)

> [!note] Written by Claude (2026-12-02)

- New shared lab PT06 *Vision transformers*, rebuilt from the NNDS 2024 lab
  *Building a Vision Transformer* on the plan agreed with Simone (replaces the
  first version, which was based on Alessio Devoto's JAX blog post). Core, in
  the 2024 order on CIFAR-10: data augmentation, `patchify` with einops,
  `ImageTokenizer` (class token, positional embeddings), single-head attention
  with its attention matrix, multi-head attention with einops and einsum, the
  pre-normalized block, the ViT; each checked against PyTorch. Optional A:
  attention maps of the class token. Optional B: CNN, ViT and a frozen
  pre-trained ResNet-18 (linear layer on its features) on 2,000 and 10,000
  images. Solutions are generated but not published until the lab has taken
  place (`RELEASED`). `verify_regressions.py` has wrong implementations for
  every PT06 check; `requirements.txt` adds einops.

## 2026-12-02 (evening, slides)

> [!note] Written by Claude (2026-12-02)

- Modern transformers (NN and NNDS): *Attention block by block* redrawn
  (aligned arrows; Q_i loaded once, K_j and V_j for every j, O_i written once;
  no softmax inside a block) and rewritten as concrete steps. *Online (lazy)
  softmax* now starts from one query's output, explains the rescaling by
  e^(m-m') = e^(s_j-m')/e^(s_j-m), and drops the overlapping annotation.
  Both modern decks exported.

## 2026-12-02 (afternoon)

> [!note] Written by Claude (2026-12-02)

- Transformers deck (NN and NNDS): new slide *Prompt and answer in a single
  decoder* after the few-shot slide (causal and prefix masks side by side;
  prefill in the next lecture; loss on the answer in post-training). Fixed
  "models was" in Simone's 46f16bd edit.
- Modern transformers (NN and NNDS) reorganized at Simone's request into four
  sections: *Modern MLP blocks* (SwiGLU, MoE), *Modern positional embeddings*
  (RoPE, ALiBi, NoPE; block code), *Efficient inference* and *Modern attention
  layers* (GQA, local attention). Attention comes after the KV cache because
  every slide there argues from the cache size. The former optional section is
  dissolved: each slide sits in its topic with "(optional)" in the title; RoPE
  and ALiBi are main slides. The bottleneck table moved to *Prefill and
  decode*; *The bottlenecks of inference* now introduces the KV cache. The
  FlashAttention slide is replaced by *Attention block by block* (figure
  `blockwise_attention.tex`, formerly `flash_tiling.tex`) and a hardware-free
  *Online softmax* with a block schema. All double dashes removed; the closing
  slide announces recurrent models as the next lecture in both courses.
  `relative-positions-more.tex` merged back into `relative-positions.tex`.
- Exported all four Transformer PDFs.

## 2026-12-02

> [!note] Written by Claude (2026-12-02)

- Last section of `shared/slides/transformers.tex` (NN and NNDS) reorganized at
  Simone's request into *Transformers for text* (GPT/BERT slide; new *From
  few-shot prompting to assistants*, linking the post-training PDF) and
  *Transformers for other data* (new *Tokenizing everything* table with dated
  examples, then the ViT slides and *Multimodal models*). Removed: *Transformers
  everywhere* (its audio and graph examples are now rows of the table; the
  MLP-Mixer card was dropped) and the diffusion-LM card. NNDS 73 → 72 pp, NN
  82 pp.
- Modern transformers (NN and NNDS) cut to the essential path at Simone's
  request: block (RMSNorm, SwiGLU, RoPE, block code), KV cache, MQA/GQA, sliding
  windows and local/global layers, sparse MoE with load balancing and
  compute/memory, memory hierarchy, online softmax, FlashAttention,
  quantization, draft-and-verify. Moved unchanged into the optional final
  section *Beyond the essentials*: biases, QK-norm, parallel blocks, ALiBi,
  NoPE, RoPE/NoPE interleaving, the positional-embedding table (now
  `shared/slides/relative-positions-more.tex`), MLA, reach through depth,
  attention sinks, fine-grained experts, PagedAttention, the speculative
  acceptance rule, MTP, and the 2026 model tour. Three sentences that pointed
  to moved slides were adjusted. NNDS 57 pp, NN 53 pp.
- Exported NNDS `Lecture_transformers` (72 pp) and `Lecture_modern_transformers`
  (57 pp), NN `NN2627_Transformers` (82 pp) and `NN2627_Modern_transformers`
  (53 pp).

## 2026-12-01

> [!note] Written by Claude (2026-12-01)

- At Simone's request, NN and NNDS now share both Transformer decks. The body
  of `Lecture_modern_transformers` moved to `shared/slides/modern-transformers.tex`
  and the new NN deck `NN2627_Modern_transformers` (53 pp) uses it. The relative
  positional embeddings left `NN2627_Transformers` (91 → 81 pp) for the modern
  deck, and the "next lecture" pointers in `transformers.tex` and
  `relative-positions.tex` are now common text. NN-only wording: RMSNorm is
  defined on its first slide, no reference to the deeper-models lecture, and the
  closing slide does not announce an RNN lecture. Bold γ written as
  `\boldsymbol{\gamma}` (`\vc{\gamma}` printed "fl" in the NN theme); NN
  `\pythoninline` no longer breaks inside a name; stray indent removed from the
  sparse-MoE slide (both courses). NNDS `Lecture_transformers` is pixel-identical.
  Exported both NN decks and NNDS `Lecture_modern_transformers`.
- The four exam slides of NNDS Lecture 0 (*Oral exam* and the three research
  project slides) moved to `shared/slides/exam.tex`; NNDS Lecture 0 renders
  pixel-identical. New NN deck `NN2627_Exam` (title page plus the same four
  slides), exported to `pdf/nn/NN2627_Exam.pdf` at Simone's request.

## 2026-11-27

> [!note] Written by Claude (2026-11-27)

- Sinusoidal positional embeddings in `shared/slides/transformers.tex` (NN and
  NNDS) rewritten around the clock analogy, after Simone's lectures of
  November 27: *A clock with one hand* (a TikZ clock read as [sin ωt, cos ωt]),
  *A clock with many hands* (geometric ω_j, base b chosen from the longest
  sequence; the book plot is kept), *The sinusoidal embedding matrix* (new
  figure from `sinusoidal_embeddings.py`: ω_j in log scale and E for D=64),
  *Shifting the position rotates the hands* (two clocks, each hand turned by
  ω_jp) and *Shifts as a linear map* (E_{t+p}=E_t T(p)). They replace
  *Sinusoidal embeddings* and *Sines and cosines*.
- RoPE (four slides) and *Interleaving RoPE and NoPE* moved to the new
  `shared/slides/rope.tex`. NNDS teaches them in `Lecture_modern_transformers`
  (new subsection after SwiGLU); NN keeps them in its transformer deck, after
  NoPE. Not exported.
- Same day, at Simone's request: the whole relative part moved, not only RoPE.
  `rope.tex` became `shared/slides/relative-positions.tex` (relative
  embeddings, RoPE, ALiBi, NoPE, RoPE/NoPE interleaving, summary table). The
  first NNDS deck now ends its positional section with the sinusoidal shift
  T(p); NN keeps the whole block right after it.

## 2026-11-25

> [!note] Written by Claude (2026-11-25)

- New NNDS deck `Lecture_recurrent_models` (draft, not exported), refreshed
  from the 2024 Lecture 10 in the same order. New opening on the KV cache and
  sliding windows; *Linearized attention* and *Kernel functions* kept; two new
  code slides (causal linear attention in parallel and recurrent form, a
  for-loop RNN). The SSM part is shorter: one convolutional-view slide, the
  scan example on one slide, two diagonal-SSM slides. Corrected: linear
  attention costs O(TED_v) (not O(n(e²+ev))), the scan takes O(log n) steps and
  O(n) work, each scan product costs O(E³), B̄ = P⁻¹B, Mamba keeps the scan but
  loses the convolutional view. Book figures (recurrence, BPTT, associative
  scan, Mamba) copied with their draw.io sources to
  `courses/nnds/assets/images/recurrent/`. Sections on modern linear
  recurrences and hybrid models follow.

## 2026-11-20

> [!note] Written by Claude (2026-11-20)

- Lab notebooks redesigned for 2–3 hour sessions (Simone's plan of November 20):
  a core of a few activities with one-line checks (`check_conv(MyConv2d)`), the
  rest moved to optional sections, and a solutions-only notebook per lab
  (heading, short explanation and code for each exercise).
- The old PT04 Part 2 is now `PT05_Training_deeper_networks`. PT04 keeps the
  creation of the convolution weights (stride 1, padding as a parameter; stride is
  Optional A). PT05 keeps the full batch-normalization layer with running
  statistics; its check accepts the biased or the unbiased running variance.
- PT02: Activities 4–6 become Optional A–C, Section 9 becomes Optional D; the
  fallback wrappers (`run_step`, `forward_logits`) are gone. PT03: `matmul_vjp`
  handles two matrices; the `@` operation turns vectors into matrices.
- Instructor sources moved to `notebooks/instructor/` (not copied to the Pages
  site); `PTxx_*_solutions.ipynb` is now the generated solutions notebook.
  `make_student_notebook.py` builds both notebooks for every lab from cell tags
  (`reference`, `solution`, `exercise`); `verify_notebooks.py` and
  `verify_regressions.py` replace `verify_autodiff.py` and `verify_cnn.py`.

## 2026-11-19

> [!note] Written by Claude (2026-11-19)

- Transformer decks (NN and NNDS, `shared/slides/transformers.tex`): new opening
  subsection *Sequence-to-sequence models*, from Simone's blackboard
  introduction. *Sequence to sequence* (machine translation with an encoder,
  pooling and a causal decoder, with a new TikZ figure), *From pooling to
  attention* (Bahdanau et al.), *Transformers* reworded to explain the title
  and the encoder/decoder names, and *Sequence to sequence today* (GPT-3
  prompting, prefill as what remains of the encoder). *Encoder-decoder models*
  now points back to the opening. Not exported.

## 2026-11-16

> [!note] Written by Claude (2026-11-16)

- Add the NN deck `NN2627_Transformers` (tokens, embeddings and transformers),
  not yet exported. Its slides are shared with NNDS: `shared/slides/text-embeddings.tex`
  (the text pipeline frames of the CNN deck) and `shared/slides/transformers.tex`
  (the body of `Lecture_transformers`). `\NNDSorNN{NNDS text}{NN text}`, defined
  by each course, holds the few sentences that differ. NN uses conventional
  subscripts for `\idx` and the real equation annotations.
- Move the transformer colors and diagram styles and `\shape` into
  `shared/style/content.tex`, and the transformer figures and the four text
  figures into `shared/assets/images/`. All NNDS and existing NN decks render
  pixel-identical to their previous builds.
- NN26 theme: skip the section-page progress bar on the first pass, when the
  total frame count is still unknown; decks longer than about 46 frames
  overflowed the length and failed to build.
- `scripts/verify.py` skips decks added after the migration (no reference PDF)
  instead of stopping at the first one.
- Add a *Language models* section to `NN2627_Transformers`, after the text
  pipeline: the CNN deck's next-token prediction, training, probabilistic view,
  autoregressive generation and decoding frames, now shared as
  `shared/slides/next-token-prediction.tex` and `shared/slides/language-models.tex`
  (their three figures move to `shared/assets/images/text/`). The NN wording
  says explicitly that this repeats the time-series autoregression of the
  recurrent lectures for text. The NNDS CNN deck renders pixel-identical.
- NN transformer flow: NN students arrive from recurrent models, not from the
  NNDS sequence-convolution slides. A new `\ifNNcourse` switch (both courses)
  selects whole frames. In NN, *Beyond recurrence* (long paths through the
  state, sequential computation) replaces *Beyond locality*; the 1D convolution
  is introduced from the image convolutions and defines locality; the block
  design no longer assumes 1×1 or depthwise-separable convolutions; the
  computational comparison adds a recurrent layer. NNDS decks render
  pixel-identical.

## 2026-11-06

> [!note] Written by Claude (2026-11-06)

- Simplify PT03 at Simone's request. The `Tensor` now follows PyTorch
  (`data`, `requires_grad`, `.grad`, and a `backward()` method that accumulates
  into the `.grad` of leaves) and gains its operations section by section.
  `sum_to_shape` and `topological_order` are given. The verifier's rejection
  checks follow the new API.

## 2026-10-26

> [!note] Written by Claude (2026-10-26)

- Add PT04, convolutional neural networks from scratch on KMNIST, adapted from
  Simone's CNN Colab lab: student and instructor notebooks, HTML previews and
  `verify_cnn.py` (run alone with `verify_notebooks.py --only-cnn`). KMNIST is
  downloaded to the untracked `notebooks/kmnist/`, outside the published data folder.
- Rate the exercises of PT01, PT02 and PT03 with the quiz's 1 to 3 stars.

## 2026-10-13

> [!note] Written by Codex (2026-10-13)

- Fix NNDS builds failing with `fontspec` under pdfLaTeX by selecting the course's
  TeX engine in the VS Code / LaTeX Workshop recipe.
- Keep editor PDFs and auxiliary files in ignored `build/editor/courses/<course>/`
  and enable SyncTeX navigation. Command-line build and export defaults are preserved.
- Verified all eight command-line decks and both editor engines; the CNN and NN
  editor PDFs match their canonical build text and include SyncTeX data.
