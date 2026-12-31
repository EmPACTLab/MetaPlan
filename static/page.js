// Main table of the paper: [success, TFLOPs] per planner (original, MetaPlan-H, MetaPlan-E).
const ENVS = ['Push-T', 'Cube', 'FourRoom', 'AntMaze'];
const PLANNERS = ['Original', 'MetaPlan-H', 'MetaPlan-E'];
const DATA = {
  'H-JEPA, 2 levels': [
    [[48.0, '69.0'], [61.3, '69.4'], [54.7, '50.1']],
    [[42.7, '3.33'], [46.0, '3.35'], [52.0, '3.36']],
    [[80.7, '124.2'], [83.3, '123.2'], [86.7, '39.8']],
    [[52.7, '78.8'], [62.0, '79.5'], [55.3, '56.5']]],
  'H-JEPA, 3 levels': [
    [[17.3, '21.9'], [22.0, '22.3'], [16.0, '14.1']],
    [[50.0, '3.84'], [49.3, '3.84'], [49.3, '3.84']],
    [[94.7, '23.0'], [96.7, '23.0'], [97.3, '13.3']],
    [[70.7, '127.8'], [72.0, '132.1'], [75.3, '120.3']]],
  'HWM, 2 levels': [
    [[57.3, '74.1'], [57.3, '74.5'], [60.7, '44.6']],
    [[49.3, '3.82'], [50.0, '3.82'], [50.7, '3.68']],
    [[72.0, '128.9'], [71.3, '130.4'], [73.3, '35.5']],
    [[46.0, '79.3'], [50.0, '79.4'], [48.7, '60.7']]],
};
// Changes printed in the paper (computed from unrounded values): points for success, percent for TFLOPs.
const DELTA = {
  'H-JEPA, 2 levels': [[[13.3, 1], [6.7, -27]], [[3.3, 1], [9.3, 1]], [[2.7, -1], [6.0, -68]], [[9.3, 1], [2.7, -28]]],
  'H-JEPA, 3 levels': [[[4.7, 2], [-1.3, -36]], [[-0.7, 0], [-0.7, 0]], [[2.0, 0], [2.7, -42]], [[1.3, 3], [4.7, -6]]],
  'HWM, 2 levels': [[[0, 1], [3.3, -40]], [[0.7, 0], [1.3, -4]], [[-0.7, 1], [1.3, -72]], [[4.0, 0], [2.7, -23]]],
};
const $ = (s) => document.querySelector(s);
const sign = (v, d) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(d);
const pct = (v) => (v === 0 ? '±0%' : sign(v, 0) + '%');
const pts = (v) => (v === 0 ? '±0.0' : sign(v, 1));

// ---- trade-off bars
function measure(rows, title, max, text, delta) {
  return `<p class="measure">${title}</p>` + rows.map((r, k) =>
    `<div class="row"><span>${PLANNERS[k]}</span><div class="bar"><i class="k${k}" style="width:${100 * r / max}%"></i></div>` +
    `<span class="val">${text[k]}${k ? `<small>${delta[k - 1]}</small>` : ''}</span></div>`).join('');
}
function drawPanels(model) {
  $('#panels').innerHTML = ENVS.map((env, e) => {
    const rows = DATA[model][e], d = DELTA[model][e];
    const tf = rows.map((r) => +r[1]);
    return `<div class="panel"><h3>${env}</h3>` +
      measure(rows.map((r) => r[0]), 'Success (%)', 100, rows.map((r) => r[0].toFixed(1)), d.map((x) => pts(x[0]))) +
      measure(tf, 'TFLOPs per episode', Math.max(...tf), rows.map((r) => r[1]), d.map((x) => pct(x[1]))) + '</div>';
  }).join('');
}
function press(group, button) {
  group.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', b === button));
}
$('#models').innerHTML = Object.keys(DATA).map((m, i) => `<button type="button" aria-pressed="${i === 0}">${m}</button>`).join('');
$('#models').addEventListener('click', (ev) => {
  const b = ev.target.closest('button');
  if (b) { press($('#models'), b); drawPanels(b.textContent); }
});
drawPanels('H-JEPA, 2 levels');

// ---- results table
const best = (vals, f) => vals.map((v) => v === f(...vals));
$('#table').innerHTML =
  `<thead><tr><th scope="col" rowspan="2">World model and planner</th>${ENVS.map((e) => `<th scope="colgroup" colspan="2">${e}</th>`).join('')}</tr>` +
  `<tr>${ENVS.map(() => '<th scope="col">Success ↑</th><th scope="col">TFLOPs ↓</th>').join('')}</tr></thead>` +
  Object.entries(DATA).map(([m, envs]) => '<tbody>' + PLANNERS.map((p, k) =>
    `<tr${k ? '' : ' class="base"'}><th scope="row">${k ? '+ ' + p : m}</th>` + envs.map((rows, e) => {
      const s = best(rows.map((r) => r[0]), Math.max)[k], t = best(rows.map((r) => +r[1]), Math.min)[k];
      const b = (on, x) => (on ? `<b>${x}</b>` : x);
      const d = k ? DELTA[m][e][k - 1] : null;
      return `<td>${b(s, rows[k][0].toFixed(1))}${d ? `<small class="${d[0] > 0 ? 'up' : ''}">${pts(d[0])}</small>` : ''}</td>` +
        `<td>${b(t, rows[k][1])}${d ? `<small class="${d[1] <= -5 ? 'up' : ''}">${pct(d[1])}</small>` : ''}</td>`;
    }).join('') + '</tr>').join('') + '</tbody>').join('');

// ---- videos
const CAPTIONS = {
  pusht: 'Push the T-shaped block onto the green target. MetaPlan-E reaches it at step 138 with about half the planning cost. The original planner does not reach it.',
  cube: 'Move the cube to the position in the goal image. MetaPlan-E gets it there at step 19. The original planner leaves the cube on the table.',
  fourroom: 'Reach the dashed circle. The blue dot is a moving distractor. Both planners succeed, but MetaPlan-E makes 4 high-level plans instead of 19.',
  ant: 'Walk the ant to the dashed circle. The map shows the path from above, with the camera view in the corner. MetaPlan-E arrives at step 208. The original planner gets stuck near the start.',
};
const vid = $('#vid'), still = matchMedia('(prefers-reduced-motion: reduce)').matches;
function show(env, play) {
  $('#cap').textContent = CAPTIONS[env];
  if (!vid.getAttribute('src').includes(env)) {
    vid.poster = `static/videos/${env}.jpg`;
    vid.src = `static/videos/${env}.mp4`;
  }
  if (play) vid.play().catch(() => {});
}
$('#envs').addEventListener('click', (ev) => {
  const b = ev.target.closest('button');
  if (b) { press($('#envs'), b); paused = false; show(b.dataset.env, true); }
});
show('pusht', false);
// play only while visible, unless the visitor paused it
let paused = still;
const toggle = $('#toggle');
const label = () => { toggle.textContent = vid.paused ? 'Play' : 'Pause'; };
vid.addEventListener('play', label);
vid.addEventListener('pause', label);
toggle.addEventListener('click', () => {
  paused = !vid.paused;
  if (paused) vid.pause(); else vid.play().catch(() => {});
});
new IntersectionObserver(([en]) => {
  if (!en.isIntersecting) vid.pause();
  else if (!paused) vid.play().catch(() => {});
}, { threshold: 0.4 }).observe(vid);

// light by default; the visitor's choice is remembered
const root = document.documentElement, themeBtn = $('#theme');
themeBtn.setAttribute('aria-pressed', root.dataset.theme === 'dark');
themeBtn.addEventListener('click', () => {
  const dark = root.dataset.theme !== 'dark';
  if (dark) root.dataset.theme = 'dark'; else delete root.dataset.theme;
  themeBtn.setAttribute('aria-pressed', dark);
  try { localStorage.setItem('theme', dark ? 'dark' : 'light'); } catch {}
});

$('#copy').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('#bib').textContent); $('#copy').textContent = 'Copied'; }
  catch { getSelection().selectAllChildren($('#bib')); $('#copy').textContent = 'Selected'; }
  setTimeout(() => { $('#copy').textContent = 'Copy'; }, 1600);
});
