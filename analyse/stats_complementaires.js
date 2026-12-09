// Analyses complémentaires demandées en relecture (aucun entraînement, aucune inférence).
// Entrée : results/*.json. Sortie : analyse/sorties/stats_complementaires.md
// Usage (depuis la racine du projet) : node analyse/stats_complementaires.js
const fs = require('fs'), path = require('path');
const ROOT = path.resolve(__dirname, '..');
const R = fs.readdirSync(path.join(ROOT, 'results')).filter(f => f.endsWith('.json'))
  .map(f => JSON.parse(fs.readFileSync(path.join(ROOT, 'results', f))));
if (R.length !== 126) throw new Error('126 résultats attendus, trouvé ' + R.length);

const MODELS = ['EmoNeXt', 'ResidualMaskingNetwork', 'MSSTNet', 'Shuffle', 'LOGO-Former', 'ResEmoteNet', 'FER-former'];
const NAME = { ResidualMaskingNetwork: 'ResMaskingNet', Shuffle: 'ShuffViT-DFER' };
const nm = m => NAME[m] || m;
const DS = ['FER2013', 'RAF-DB', 'AffectNet'];
const dsKey = d => { const s = d.toLowerCase(); return s.includes('fer') ? 'FER2013' : s.includes('raf') ? 'RAF-DB' : 'AffectNet'; };
const isCombined = r => !!(r.extra && r.extra.trained_on === 'combined');
const get = (m, d, comb) => {
  const L = R.filter(r => r.model === m && dsKey(r.dataset) === d && isCombined(r) === comb).sort((a, b) => a.seed - b.seed);
  if (L.length !== 3) throw new Error(`${m} ${d} combiné=${comb} : ${L.length} résultats`);
  return L;
};
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
const f = (x, n = 2) => x.toFixed(n);
const sg = (x, n = 2) => (x >= 0 ? '+' : '') + x.toFixed(n);

// Matrice de confusion -> {classes, m[vraie][prédite]}
const CANON = { '1': 'surprise', '2': 'fear', '3': 'disgust', '4': 'happy', '5': 'sad', '6': 'angry', '7': 'neutral', happiness: 'happy', sadness: 'sad', anger: 'angry' };
const canon = s => { const t = s.toLowerCase(); return CANON[t] || t; };
const cm = r => ({ c: r.class_names.map(canon), m: r.confusion_matrix });
// Accuracy sur les 7 classes de base, et part des images (hors mépris) prédites « mépris »
function seven(r) {
  const { c, m } = cm(r); const k = c.indexOf('contempt');
  let ok = 0, tot = 0, ct = 0;
  c.forEach((_, i) => { if (i === k) return; ok += m[i][i]; m[i].forEach((v, j) => { tot += v; if (j === k) ct += v; }); });
  return { acc: 100 * ok / tot, contempt: 100 * ct / tot, n: tot };
}

// Wilcoxon des rangs signés, bilatéral : loi exacte (sans ex æquo de rang), zéros écartés
function wilcoxon(d) {
  const x = d.filter(v => Math.abs(v) > 1e-12).sort((a, b) => Math.abs(a) - Math.abs(b));
  const n = x.length; const rank = x.map((_, i) => i + 1);
  for (let i = 0; i < n;) { let j = i; while (j + 1 < n && Math.abs(Math.abs(x[j + 1]) - Math.abs(x[i])) < 1e-9) j++; for (let k = i; k <= j; k++) rank[k] = (i + j + 2) / 2; i = j + 1; }
  const W = x.reduce((s, v, i) => s + (v > 0 ? rank[i] : 0), 0);
  const max = n * (n + 1); const dist = new Array(max + 1).fill(0); dist[0] = 1;
  for (const r of rank) { const k = Math.round(2 * r); for (let s = max; s >= k; s--) dist[s] += dist[s - k]; }
  const total = Math.pow(2, n); let lo = 0, hi = 0;
  dist.forEach((c, s) => { if (s <= 2 * W) lo += c; if (s >= 2 * W) hi += c; });
  return Math.min(1, 2 * Math.min(lo, hi) / total);
}
function holm(ps) {
  const o = ps.map((p, i) => [p, i]).sort((a, b) => a[0] - b[0]); const out = []; let prev = 0;
  o.forEach(([p, i], k) => { prev = Math.max(prev, Math.min(1, (ps.length - k) * p)); out[i] = prev; });
  return out;
}

const out = ['# Analyses complémentaires (relecture)', '', 'Généré par `analyse/stats_complementaires.js` à partir des 126 fichiers de `results/`.', ''];

// 1. RQ4 : correction de Holm sur les sept modèles
const rq4 = MODELS.map(m => {
  const per = {}; const all = [];
  for (const d of DS) {
    const s = get(m, d, false), c = get(m, d, true);
    const diff = s.map((r, i) => { if (r.seed !== c[i].seed) throw new Error('graines'); return c[i].accuracy - (d === 'AffectNet' ? seven(r).acc : r.accuracy); });
    per[d] = diff; all.push(...diff);
  }
  return { m, per, all, p: wilcoxon(all) };
});
const adj = holm(rq4.map(x => x.p));
out.push('## 1. RQ4 : gain de l\'entraînement combiné, avec correction de Holm (7 modèles)', '', '| Modèle | Δ FER2013 | Δ RAF-DB | Δ AffectNet | Δ moyen | p | p (Holm) |', '|---|---|---|---|---|---|---|');
rq4.forEach((x, i) => out.push(`| ${nm(x.m)} | ${sg(mean(x.per.FER2013))} | ${sg(mean(x.per['RAF-DB']))} | ${sg(mean(x.per.AffectNet))} | ${sg(mean(x.all))} | ${f(x.p, 4)} | ${f(adj[i], 4)} |`));
const pooled = (models, dsets) => { const d = rq4.filter(x => models.includes(x.m)).flatMap(x => dsets.flatMap(k => x.per[k])); return `${d.filter(v => v > 0).length}/${d.length} différences positives, Δ moyen ${sg(mean(d))}, p = ${wilcoxon(d).toExponential(1)}`; };
const noEmo = MODELS.filter(m => m !== 'EmoNeXt');
out.push('', `- Tous modèles, trois jeux : ${pooled(MODELS, DS)}`, `- Tous modèles, FER2013 + RAF-DB : ${pooled(MODELS, DS.slice(0, 2))}`,
  `- Sans EmoNeXt (procédure de test différente), trois jeux : ${pooled(noEmo, DS)}`, `- Sans EmoNeXt, FER2013 + RAF-DB : ${pooled(noEmo, DS.slice(0, 2))}`, '');

// 2. AffectNet : désavantage maximal dû à la classe « mépris »
out.push('## 2. AffectNet : part maximale du gain imputable à la classe « mépris »', '',
  'Un modèle entraîné à 8 classes peut répondre « mépris » sur une image d\'une autre classe ; cela compte comme une erreur, alors que le modèle combiné (7 classes) ne le peut pas.', '',
  '| Modèle | Images hors mépris prédites « mépris » (%) | Gain combiné (pts) | Gain minimal si toutes ces images avaient été justes (pts) |', '|---|---|---|---|');
for (const x of rq4) {
  const s = get(x.m, 'AffectNet', false).map(seven); const share = mean(s.map(v => v.contempt)); const g = mean(x.per.AffectNet);
  out.push(`| ${nm(x.m)} | ${f(share)} | ${sg(g)} | ${sg(g - share)} |`);
  const nComb = get(x.m, 'AffectNet', true).filter(r => r.confusion_matrix).map(r => r.confusion_matrix.flat().reduce((a, b) => a + b, 0));
  if (nComb.some(n => n !== s[0].n)) throw new Error('tailles de test AffectNet différentes pour ' + x.m + ' ' + nComb + ' / ' + s[0].n);
}
out.push('', `Images de test AffectNet hors mépris : ${seven(get('EmoNeXt', 'AffectNet', false)[0]).n}.`, '');

// 3. Friedman sur trois blocs (moyenne des graines par jeu)
const acc = d => MODELS.map(m => mean(get(m, d, false).map(r => r.accuracy)));
const k = MODELS.length, b = DS.length; const Rk = new Array(k).fill(0);
for (const d of DS) { const v = acc(d); v.forEach((x, i) => { Rk[i] += v.filter(y => y > x).length + (v.filter(y => y === x).length + 1) / 2; }); }
const chi = 12 / (b * k * (k + 1)) * Rk.reduce((s, r) => s + r * r, 0) - 3 * b * (k + 1);
const h = chi / 2, pF = Math.exp(-h) * (1 + h + h * h / 2); // loi du chi² à 6 degrés de liberté
out.push('## 3. RQ2 : Friedman sur 3 blocs (un par jeu, moyenne des graines)', '', `χ² = ${f(chi)}, ddl = 6, p = ${f(pF, 4)} ; W de Kendall = ${f(chi / (b * (k - 1)), 3)}.`, '');

// 4. RQ3 : une valeur par modèle (2 modèles vidéo contre 5 statiques)
const VIDEO = ['MSSTNet', 'LOGO-Former'];
out.push('## 4. RQ3 : comparaison avec une valeur par modèle (n = 2 contre 5)', '', '| Jeu | Moyenne vidéo | Moyenne statique | Écart | Meilleur vidéo − meilleur statique | p exact (Mann-Whitney) |', '|---|---|---|---|---|---|');
for (const d of DS) {
  const v = acc(d); const dyn = v.filter((_, i) => VIDEO.includes(MODELS[i])), sta = v.filter((_, i) => !VIDEO.includes(MODELS[i]));
  const rank = v.map(x => v.filter(y => y < x).length + 1); const obs = MODELS.reduce((s, m, i) => s + (VIDEO.includes(m) ? rank[i] : 0), 0);
  const sums = []; for (let i = 0; i < 7; i++) for (let j = i + 1; j < 7; j++) sums.push(rank[i] + rank[j]);
  const p = Math.min(1, 2 * Math.min(sums.filter(s => s <= obs).length, sums.filter(s => s >= obs).length) / sums.length);
  out.push(`| ${d} | ${f(mean(dyn))} | ${f(mean(sta))} | ${sg(mean(dyn) - mean(sta))} | ${sg(Math.max(...dyn) - Math.max(...sta))} | ${f(p, 3)} |`);
}
out.push('', 'La plus petite valeur p bilatérale possible avec 2 contre 5 est 2/21 = 0,095.', '');

// 5. Analyse par classe
out.push('## 5. F1 par classe (moyenne des graines) : moyenne et étendue entre modèles', '', '| Jeu | Classe | F1 moyen | min | max | étendue |', '|---|---|---|---|---|---|');
const perClass = (m, d, fn) => { const rs = get(m, d, false); const c = cm(rs[0]).c; return c.map((name, i) => [name, mean(rs.map(r => fn(cm(r).m, i)))]); };
const f1 = (M, i) => { const tp = M[i][i], fnn = M[i].reduce((a, v) => a + v, 0) - tp, fp = M.reduce((a, row) => a + row[i], 0) - tp; return tp ? 100 * 2 * tp / (2 * tp + fp + fnn) : 0; };
const rec = (M, i) => 100 * M[i][i] / M[i].reduce((a, v) => a + v, 0);
for (const d of DS) {
  const T = MODELS.map(m => Object.fromEntries(perClass(m, d, f1)));
  if (T.some(t => Object.keys(t).sort().join() !== Object.keys(T[0]).sort().join())) throw new Error('classes différentes ' + d);
  Object.keys(T[0]).forEach(c => { const v = T.map(t => t[c]); out.push(`| ${d} | ${c} | ${f(mean(v), 1)} | ${f(Math.min(...v), 1)} | ${f(Math.max(...v), 1)} | ${f(Math.max(...v) - Math.min(...v), 1)} |`); });
}
out.push('', '### Rappel du dégoût sur FER2013 (%)', '', MODELS.map(m => `${nm(m)} ${f(Object.fromEntries(perClass(m, 'FER2013', rec)).disgust, 1)}`).join(' ; '), '');

// 6. Borne d'inflation due aux doublons : d(1 − A)/(1 − d)
out.push('## 6. Borne d\'inflation due aux doublons : d(1 − A)/(1 − d)', '', 'd : fraction du test ayant une copie dans le train ; A : accuracy mesurée. La borne suppose toutes les copies bien classées.', '', '| Jeu | d (exact / quasi) | A max / A min | borne exacte (pts) | borne quasi (pts) |', '|---|---|---|---|---|');
const DUP = { FER2013: [568 / 7178, 738 / 7178], 'RAF-DB': [0, 38 / 3068], AffectNet: [1688 / 14518, 1991 / 14518] };
for (const d of DS) { const v = acc(d).map(x => x / 100); const [e, q] = DUP[d]; const bd = (x, A) => 100 * x * (1 - A) / (1 - x);
  out.push(`| ${d} | ${f(100 * e, 1)} % / ${f(100 * q, 1)} % | ${f(100 * Math.max(...v), 1)} / ${f(100 * Math.min(...v), 1)} | ${f(bd(e, Math.max(...v)), 1)} à ${f(bd(e, Math.min(...v)), 1)} | ${f(bd(q, Math.max(...v)), 1)} à ${f(bd(q, Math.min(...v)), 1)} |`); }

fs.writeFileSync(path.join(ROOT, 'analyse', 'sorties', 'stats_complementaires.md'), out.join('\n') + '\n');
console.log(out.join('\n'));
