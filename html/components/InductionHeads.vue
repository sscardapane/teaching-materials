<!-- Written by Claude (2026-10-28), redesigned 2026-12-03: induction heads in GPT-2
     (small), for the Transformer demos. Fifteen random tokens repeated twice, shown
     as two aligned columns so that "the token after the previous occurrence" sits one
     row below the query in the first column. Lines show where the selected head
     attends from the selected query; the loss of each token is printed beside it.
     Data from scripts/make_gpt2_attention.py (html/data/gpt2_attention.json). -->
<template>
  <div class="ih" v-if="rep">
    <svg :width="W" :height="y0 + (L + 1) * rh + 4" role="img" aria-label="Attention of one head on the repeated sequence">
      <text :x="ax + bw / 2" :y="y0 - 8" text-anchor="middle" class="hd">first copy</text>
      <text :x="bx + bw / 2" :y="y0 - 8" text-anchor="middle" class="hd">second copy</text>
      <text :x="ax - 6" :y="y0 - 8" text-anchor="end" class="hd">loss</text>
      <text :x="bx + bw + 6" :y="y0 - 8" text-anchor="start" class="hd">loss</text>

      <path v-for="e in edges" :key="'e' + e.j" :d="e.d" fill="none" stroke="#08457d"
        :stroke-width="1 + 5 * e.w" :stroke-opacity="0.25 + 0.75 * e.w" />

      <g v-for="j in T" :key="j - 1" class="tok" @click="pick(j - 1)">
        <rect :x="pos(j - 1).x" :y="pos(j - 1).y" :width="bw" :height="rh - 3" rx="2"
          :fill="j - 1 <= q ? shade(w(q, j - 1)) : '#fff'"
          :stroke="j - 1 === q ? '#8c0000' : (j - 1 === prevOcc ? '#d79b00' : '#c9d1d3')"
          :stroke-width="j - 1 === q || j - 1 === prevOcc ? 2 : 0.6"
          :stroke-dasharray="j - 1 === prevOcc ? '3 2' : ''" />
        <text :x="pos(j - 1).x + bw / 2" :y="pos(j - 1).y + rh / 2 + 2" text-anchor="middle" class="tk"
          :fill="j - 1 <= q && w(q, j - 1) > 50 ? '#fff' : '#222'">{{ vis(rep.tokens[j - 1]) }}</text>
        <text v-if="j > 1" :x="j - 1 <= L ? ax - 6 : bx + bw + 6" :y="pos(j - 1).y + rh / 2 + 2"
          :text-anchor="j - 1 <= L ? 'end' : 'start'" class="ls"
          :class="{ hi: j - 2 === q }">{{ rep.loss[j - 2].toFixed(1) }}</text>
      </g>
    </svg>

    <div class="ih-side">
      <div class="ih-heads">
        <button v-for="p in presets" :key="p.id" :class="{ on: head === p.id }" @click="head = p.id">
          {{ p.name }} <span class="muted">(layer {{ p.l }}, head {{ p.h }})</span></button>
      </div>
      <div class="ih-step">
        <button @click="pick(q - 1)" :disabled="q <= 1">◀</button>
        <span>query: <b class="mono">{{ vis(rep.tokens[q]) }}</b></span>
        <button @click="pick(q + 1)" :disabled="q >= T - 2">▶</button>
        <span class="muted">or click a token</span>
      </div>
      <div class="ih-text" v-html="explanation"></div>
      <div class="muted">Average loss (nats) of the next-token prediction: {{ mean(0, L).toFixed(1) }} on the first copy, {{ mean(L, 2 * L).toFixed(1) }} on the second.</div>
    </div>
  </div>
  <div v-else class="muted">{{ status }}</div>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'

const presets = [
  { id: 'ind', l: 5, h: 5, name: 'induction head' },
  { id: 'prev', l: 4, h: 11, name: 'previous-token head' },
]
const rep = ref(null)
const status = ref('Loading GPT-2 attention…')
const head = ref('ind')
const q = ref(20)
const rh = 21, bw = 92, ax = 44, bx = 300, y0 = 22, W = 440
const L = computed(() => (rep.value ? rep.value.length : 0))
const T = computed(() => (rep.value ? rep.value.tokens.length : 0))
const sel = computed(() => presets.find(p => p.id === head.value))
const flat = computed(() => rep.value.attn[sel.value.l][sel.value.h])
const w = (i, j) => flat.value[(i * (i + 1)) / 2 + j]
const shade = v => `rgba(8, 69, 125, ${Math.min(1, 0.04 + (v / 100) * 1.1)})`
const vis = t => t.replace(/ /g, '·')
const mean = (a, b) => rep.value.loss.slice(a, b).reduce((s, v) => s + v, 0) / (b - a)
const pick = j => { if (j >= 1 && j <= T.value - 2) q.value = j }

// Token 0 is the start token, 1..L the first copy, L+1..2L the second copy;
// token j of the second copy sits on the same row as token j - L.
const inA = j => j <= L.value
const pos = j => ({ x: inA(j) ? ax : bx, y: y0 + (inA(j) ? j : j - L.value) * rh })
const prevOcc = computed(() => (head.value === 'ind' && q.value > L.value ? q.value - L.value : -1))

const edges = computed(() => {
  const out = []
  const s = pos(q.value), sy = s.y + rh / 2 - 1
  for (let j = 0; j < q.value; j++) {
    const v = w(q.value, j) / 100
    if (v < 0.03) continue
    const t = pos(j), ty = t.y + rh / 2 - 1
    let d
    if (inA(j) !== inA(q.value)) {
      const x1 = bx, x2 = ax + bw
      d = `M${x1},${sy} C${x1 - 70},${sy} ${x2 + 70},${ty} ${x2},${ty}`
    } else {
      // Same column: an arc on the inner side, between the two columns.
      const x = inA(j) ? ax + bw : bx, dx = (inA(j) ? 1 : -1) * (14 + Math.abs(sy - ty) / 5)
      d = `M${x},${sy} C${x + dx},${sy} ${x + dx},${ty} ${x},${ty}`
    }
    out.push({ j, w: v, d })
  }
  return out
})

const explanation = computed(() => {
  const t = j => `<b class="mono">${vis(rep.value.tokens[j])}</b>`
  const pct = j => `${Math.round(w(q.value, j))}%`
  let top = 0
  for (let j = 1; j <= q.value; j++) if (w(q.value, j) > w(q.value, top)) top = j
  const loss = rep.value.loss[q.value].toFixed(1)
  if (head.value === 'prev') {
    return `This head puts ${pct(q.value - 1)} of the attention of ${t(q.value)} on the token right before it, ${t(q.value - 1)}. `
      + `It writes "the previous token is ${t(q.value - 1)}" into the stream of ${t(q.value)}. The induction head in the next layer searches for this information.`
  }
  if (q.value <= L.value) {
    return `${t(q.value)} appears for the first time, so there is nothing to copy: the head puts ${pct(top)} of its attention on ${t(top)}. `
      + `The next token, ${t(q.value + 1)}, is predicted with loss ${loss}.`
  }
  const k = q.value - L.value
  return `${t(q.value)} already appeared in the first copy (dashed), followed by ${t(k + 1)}. `
    + `The head puts ${pct(k + 1)} of its attention on that ${t(k + 1)} and copies it forward, so the model predicts ${t(q.value + 1)} with loss ${loss}, against ${rep.value.loss[k].toFixed(1)} in the first copy. `
    + `To find it, the head matches its current token against "the previous token" written by the previous-token head.`
})

onMounted(async () => {
  try {
    const res = await fetch(new URL('../../data/gpt2_attention.json', window.location.origin + import.meta.env.BASE_URL))
    rep.value = (await res.json()).repeat
  } catch (err) {
    status.value = 'Could not load the GPT-2 attention data.'
  }
})
</script>

<style scoped>
.ih { display: flex; gap: 1.4em; justify-content: center; align-items: flex-start; font-size: 0.6em; }
.ih-side { display: flex; flex-direction: column; gap: 0.7em; width: 380px; margin-top: 18px; }
.ih-heads { display: flex; flex-direction: column; gap: 0.3em; }
.ih-heads button, .ih-step button { padding: 0.1em 0.5em; border: 1px solid #8c0000; background: #fff; color: #8c0000; cursor: pointer; text-align: left; }
.ih-heads button.on { background: #8c0000; color: #fff; }
.ih-heads button.on .muted { color: #f3d6d6; }
.ih-step { display: flex; gap: 0.6em; align-items: center; }
.ih-step button:disabled { opacity: 0.35; cursor: default; }
.ih-text { line-height: 1.45; }
.tok { cursor: pointer; }
.tk { font-family: 'Fira Mono', monospace; font-size: 11px; }
.ls { font-size: 10px; fill: #9ba8aa; }
.ls.hi { fill: #8c0000; font-weight: bold; }
.hd { font-size: 10px; fill: #667678; }
.mono, :deep(.mono) { font-family: 'Fira Mono', monospace; }
.muted { color: #667678; }
</style>
