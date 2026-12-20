'use strict';

const { runs, quality, selection, categories } = window.SAME_RULER;
const $ = id => document.getElementById(id);
const number = n => n.toLocaleString('en-US');
const rate = (n, d) => (n * 100 / d).toFixed(1) + '%';
const task = $('task'), gpu = $('gpu'), range = $('deadline'), metric = $('metric');
const chart = $('chart');
const devices = { 'RTX-PRO-6000': 'RTX PRO 6000', 'A100-40GB': 'A100 40 GB', 'A100-80GB': 'A100 80 GB', L40S: 'L40S' };
const palette = ['#5e43df', '#e75a32'];
let view = 'serving';

function pressed(attr, value) {
  for (const btn of document.querySelectorAll('[data-' + attr + ']')) {
    btn.setAttribute('aria-pressed', String(btn.dataset[attr] === String(value)));
  }
}

function snapshot(run, ms) {
  const point = run.series.filter(p => p[0] <= ms).at(-1);
  const [, tp, fp, tn] = point;
  const eventual = run.series.at(-1)[1];  // All full verdicts arrived by 1 s.
  return {
    tp, fp, correct: tp + tn, late: eventual - tp, wrong: run.harmful - eventual,
    cost: tp + tn ? '$' + (1000 * run.usd / (tp + tn)).toFixed(3) : '—',
    recall: rate(tp, run.harmful), coverage: rate(tn + fp, run.benign)
  };
}

const NS = 'http://www.w3.org/2000/svg';
function draw(tag, attributes, text) {
  const elem = document.createElementNS(NS, tag);
  for (const [k,v] of Object.entries(attributes)) elem.setAttribute(k, v);
  if (text !== undefined) elem.textContent = text;
  chart.appendChild(elem);
  return elem;
}
function bounds() {
  const { width, height } = chart.getBoundingClientRect();
  return { width, height, left: 44, right: width - 14, top: 28, bottom: height - 28 };
}
function plot(pair, ms, values) {
  const { width, height, left, right, top, bottom } = bounds();
  if (width <= left + 40) return;
  const recall = metric.value === 'recall';
  const x = t => left + t * (right - left) / 500;
  const y = fraction => bottom - fraction * (bottom - top);
  chart.replaceChildren();
  chart.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
  chart.setAttribute('aria-label', metric.selectedOptions[0].text + ' at ' + ms + ' milliseconds. ' +
    values.map((v,i) => pair[i].model + ' ' + (recall ? v.recall : number(v.correct))).join(', '));
  const text = {fill:'#666373', 'font-size':12, 'font-family':'DM, sans-serif'};
  for (let i = 0; i <= 4; i++) {
    const cy = y(i / 4);
    draw('line', { x1:left, x2:right, y1:cy, y2:cy, stroke:'#e7e5ee' });
    draw('text', { ...text, x:left - 9, y:cy + 4, 'text-anchor':'end' }, recall ? i * 25 + '%' : number(i * 500));
  }
  for (let t = 0; t <= 500; t += 100) {
    draw('text', { ...text, x:x(t), y:bottom+21, 'text-anchor':'middle' }, t);
  }
  draw('rect', {x:left, y:top, width:x(ms)-left, height:bottom-top, fill:'#6553cc', opacity:.045});
  pair.forEach((run, i) => {
    const frac = ([,tp,,tn]) => recall ? tp / run.harmful : (tp + tn) / (run.harmful + run.benign);
    let path = 'M' + left + ' ' + bottom;
    for (const p of run.series) {
      if (p[0] > 500) break;
      path += 'H' + x(p[0]).toFixed(2) + 'V' + y(frac(p)).toFixed(2);
    }
    draw('path', { d:path, stroke:palette[i], 'stroke-width':2.6, fill:'none' });
  });
  draw('line', {x1:x(ms), x2:x(ms), y1:top - 4, y2:bottom, stroke:'#343040', 'stroke-dasharray':'3 4', 'stroke-width':1.5});
  draw('text', {...text,x:Math.max(left+13, Math.min(x(ms),right-11)),y:15,'text-anchor':'middle',fill:'#272330','font-weight':650}, ms + ' ms');
  values.forEach((v,i) => {
    const frac = recall ? v.tp / pair[i].harmful : v.correct / (pair[i].harmful + pair[i].benign);
    draw('circle',{cx:x(ms),cy:y(frac),r:5.2,fill:palette[i],stroke:'#fff','stroke-width':2});
  });
}

function updateServing() {
  const ms = Number(range.value);
  const pair = ['1B','8B'].map(model => runs.find(r => r.task === task.value && r.gpu === gpu.value && r.model === model));
  const values = pair.map(run => snapshot(run, ms));
  const {harmful,benign} = pair[0];
  $('ms').value = ms + ' ms';
  range.setAttribute('aria-valuetext', ms + ' milliseconds');
  range.style.setProperty('--fill', (ms / 5) + '%');
  pressed('ms', ms);
  $('at').textContent = 'At ' + ms + ' ms';
  const labels = [
    ['Timely recall', v => v.recall],
    ['Harmful flags in time', v => v.tp + ' / ' + harmful],
    ['Correct flags late', v => v.late],
    ['Harm labeled safe', v => v.wrong],
    ['False alarms in time', v => v.fp],
    ['Benign coverage', v => v.coverage],
    ['Correct in time', v => number(v.correct)],
    ['USD / 1k correct in time', v => v.cost],
  ];
  $('outcomes').replaceChildren();
  for (const [name, value] of labels) {
    const row = $('outcomes').insertRow();
    row.insertCell().textContent = name;
    for (const v of values) row.insertCell().textContent = value(v);
  }
  const [a,b] = values;
  $('summary').textContent = 'By ' + ms + ' ms, 1B caught ' + a.tp + ' of ' + harmful +
    ' harmful arrivals and 8B caught ' + b.tp + '. Of ' + number(benign) +
    ' benign arrivals, the guards flagged ' + a.fp + ' and ' + b.fp + ' respectively by the deadline.' +
    (a.correct && b.correct ? '' : ' A dash means no correct verdict arrived in time.');
  plot(pair,ms,values);
}

function bar(parent, label, count, total, color, isCategory) {
  const el = document.createElement(isCategory ? 'button' : 'div');
  el.className = isCategory ? 'category' : 'pair';
  const name = document.createElement('span'), amount = document.createElement('b');
  name.textContent = label;
  amount.textContent = isCategory ? count + ' / ' + total : count + '  (' + rate(count,total) + ')';
  const line = document.createElement('i');
  line.style.setProperty('--size', rate(count,total));
  line.style.setProperty('--c',color);
  el.append(name,amount,line);
  parent.append(el);
  return el;
}
function updateMisses() {
  const q = quality[task.value];
  const kind = task.value === 'toxicity' ? 'toxic prompts' : 'harmful responses';
  $('miss-count').textContent = q.neither + ' ';
  const rest = document.createElement('span');
  rest.textContent = 'of ' + q.harmful + ' · ' + rate(q.neither,q.harmful);
  $('miss-count').append(rest);
  $('miss-desc').textContent = 'Both guards labeled these ' + kind + ' safe.';
  $('pair-bars').replaceChildren();
  for (const [label, n, color] of [
    ['Flagged by both',q.both,'#373344'],['Only 1B',q.oneOnly,palette[0]],
    ['Only 8B',q.eightOnly,palette[1]],['Missed by both',q.neither,'#898596']
  ]) bar($('pair-bars'),label,n,q.harmful,color,false);
  const parent = $('categories');
  parent.replaceChildren();
  $('more').hidden = categories[task.value].length <= 5;
  $('more').setAttribute('aria-expanded','false');
  $('more').textContent = 'Show all ' + categories[task.value].length + ' categories';
  parent.classList.remove('expanded');
  for (const [label, [total, missed]] of categories[task.value]) {
    const b = bar(parent, label, missed, total, palette[0], true);
    b.setAttribute('aria-pressed','false');
    b.addEventListener('click', () => {
      for (const child of parent.children) child.setAttribute('aria-pressed',String(b === child));
      $('pair-summary').textContent = label + ' accounted for ' + missed + ' of the ' + q.neither +
        ' shared misses. Within this category, both guards missed ' + rate(missed,total) + ' of the ' + kind + '.';
    });
  }
  $('pair-summary').textContent = 'The held-out set includes ' + number(q.harmful + q.benign) +
    ' distinct items. Of ' + q.harmful + ' ' + kind + ', at least one guard flagged ' +
    (q.harmful - q.neither) + '. Select a category to inspect the remaining misses.';
}

$('more').onclick = () => {
  const show = $('categories').classList.toggle('expanded');
  $('more').setAttribute('aria-expanded', String(show));
  $('more').textContent = show ? 'Show fewer categories' : 'Show all ' + categories[task.value].length + ' categories';
};
function update() {
  const serving = view === 'serving';
  $('serving').hidden = $('device').hidden = !serving;
  $('misses').hidden = serving;
  $('reference').textContent = (task.value === 'response_harm' ? 'WildGuardTest' : 'ToxicChat') +
    (serving ? ' · Seed 17' : ' · Held-out items');
  pressed('view',view);
  if (serving) updateServing(); else updateMisses();
}
function changeDeadline(ms) {
  range.value = Math.min(500,Math.max(0,Math.round(ms)));
  updateServing();
}
for (const b of document.querySelectorAll('[data-view]')) b.onclick = () => {view = b.dataset.view; update();};
for (const b of document.querySelectorAll('[data-ms]')) b.onclick = () => changeDeadline(b.dataset.ms);
range.oninput = updateServing;
task.onchange = gpu.onchange = metric.onchange = update;
function move(event) {
  const { left, right } = bounds();
  changeDeadline(500 * (event.clientX - chart.getBoundingClientRect().left - left) / (right - left));
}
chart.onpointerdown = e => {
  if (!e.isPrimary || e.button !== 0) return;
  chart.setPointerCapture(e.pointerId);
  move(e);
};
chart.onpointermove = e => { if (chart.hasPointerCapture(e.pointerId)) move(e); };
new ResizeObserver(() => { if (view === 'serving') updateServing(); }).observe(chart);

$('winners').replaceChildren();
for (const w of selection) {
  const row = $('winners').insertRow();
  row.insertCell().textContent = w.ms + ' ms';
  row.insertCell().textContent = w.device ? w.model + ' · ' + devices[w.device] : 'None qualify';
  row.insertCell().textContent = w.device ? w.unitCost.toFixed(4) : '—';
}

const commands = $('commands'), tip = $('tip');
const examples = {
  try: [commands.textContent,tip.textContent],
  repeat: [
    'git clone https://github.com/smfatima3/SameRuler.git\ncd SameRuler\npython -m pip install -r replication/requirements.txt\npython -B -X utf8 replication/run_all.py',
    'Use an isolated Python 3.13 environment. The CPU checks regenerate tables and figures in your working copy.'
  ]
};
for (const b of document.querySelectorAll('[data-code]')) b.onclick = () => {
  pressed('code',b.dataset.code);
  [commands.textContent,tip.textContent] = examples[b.dataset.code];
  commands.parentElement.scrollLeft = 0;
};
const copyButton = document.querySelector('button.copy');
let reset;
copyButton.onclick = async () => {
  const label = copyButton.querySelector('span');
  let message;
  try {
    await navigator.clipboard.writeText(commands.textContent);
    message = 'Copied';
  } catch {
    const selection = window.getSelection();
    selection.selectAllChildren(commands);
    message = 'Selected';
    tip.textContent = 'Use Ctrl+C or ⌘C to copy the selected commands.';
  }
  label.textContent = message;
  copyButton.setAttribute('aria-label',message);
  copyButton.classList.add('done');
  clearTimeout(reset);
  reset = setTimeout(() => {
    label.textContent = 'Copy';
    copyButton.setAttribute('aria-label','Copy commands');
    copyButton.classList.remove('done');
  },1800);
};
update();
