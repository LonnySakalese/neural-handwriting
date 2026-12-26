/* Le labo d'écriture : ce que toutes les pages partagent (menu, état de l'entraînement, appels au serveur, feuille de cahier). */
const $ = id => document.getElementById(id);

const ICONES = {
  '/': '<rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/>',
  '/ecrire': '<path d="M4 20c4-1 7-5 10-9l4-5 2 2-5 4c-4 3-8 6-11 8z"/>',
  '/notes': '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
  '/entrainement': '<path d="M3 17l5-5 4 4 8-9"/><path d="M15 7h5v5"/>',
  '/reseau': '<circle cx="5" cy="6" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="19" cy="18" r="2"/><path d="M7 7l3 4M7 17l3-4M14 11l3-4M14 13l3 4"/>',
  '/comment': '<path d="M4 5h16M4 10h16M4 15h10M4 20h7"/>',
  '/morpion-entrainement': '<path d="M3 20h18"/><path d="M5 16l4-5 3 3 6-8"/><path d="M15 6h3v3"/>',
  '/morpion': '<path d="M4 4l6 6M10 4l-6 6"/><circle cx="17" cy="17" r="3.5"/><path d="M12 3v18M3 12h18" opacity=".45"/>',
  '/liaisons': '<path d="M3 15c2-6 4-6 5 0s3 6 5 0 3-6 5 0 2 4 3 2"/>',
  '/carnet': '<path d="M6 3h11a2 2 0 0 1 2 2v16H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M8 3v18M11 8h5M11 12h5"/>',
};
// Le menu, par sections. [adresse, nom dans le menu]
const SECTIONS = [
  ['', [['/', 'Tableau de bord']]],
  ['Écriture', [['/ecrire', 'Écrire'], ['/notes', 'Notes neuronales'], ['/entrainement', 'Entraînement'], ['/liaisons', 'Lettres attachées'], ['/reseau', 'Dans le réseau']]],
  ['Morpion', [['/morpion', 'Jouer'], ['/morpion-entrainement', 'Pensée dessinée']]],
  ['Labo', [['/carnet', "Carnet d'expériences"], ['/comment', 'Documentation']]],
];
const PAGES = SECTIONS.flatMap(([, l]) => l);
const PLUME = `<svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="15" fill="#2f55c0"/><path d="M9 23c3-1 5-4 7-7l5-6 2 2-6 5c-3 2-6 4-7 7z" fill="#fff"/><path d="M8.5 24.5l2-2" stroke="#fff" stroke-width="1.6" stroke-linecap="round"/></svg>`;
const ETATS_DIRECT = { preparation: ['Préparation', 'vive'], apprentissage: ['Apprentissage', 'vive'], 'test seul': ['Test du réseau seul', 'vive'], auto: ['Auto-entraînement', 'vive'],
  'test avec contrôleur': ['Test avec contrôleur', 'vive'], examen: ['Examen', 'vive'], valide: ['Validé', 'ok'], echec: ['Non validé', 'ko'], arrete: ['Arrêté', 'ko'], aucun: ['Aucun', ''] };
const direct = () => fetch('/direct').then(r => r.json()).catch(() => ({ etat: 'injoignable' }));
const silencieux = e => e.etat in ETATS_DIRECT && ETATS_DIRECT[e.etat][1] === 'vive' && Date.now() / 1000 - e.maj > 300; // plus de nouvelles depuis 5 min

(function cadre() { // menu latéral, identique partout
  const ici = location.pathname.replace(/\/$/, '') || '/';
  const app = document.createElement('div'), cote = document.createElement('aside'), contenu = document.createElement('div');
  app.className = 'app'; cote.className = 'cote'; contenu.className = 'contenu';
  cote.innerHTML = `<a class="marque" href="/">${PLUME}<span>neural-handwriting<small>écriture · morpion · recherche</small></span></a>
    <nav class="menu" aria-label="Pages" id="menu"></nav>
    <div class="pied-menu"><button type="button" class="regler-menu" id="regler-menu">Gérer le menu</button>
      <div class="langues" role="group" aria-label="Langue / Language" translate="no"><button type="button" data-langue="fr" aria-pressed="${LANGUE === 'fr'}">FR</button><button type="button" data-langue="en" aria-pressed="${LANGUE === 'en'}">EN</button></div></div>
    <a class="etat-cote" href="/entrainement" id="etat-cote"><span class="pastille"></span>Entraînement…</a>`;
  const style = document.createElement('style');
  style.textContent = `.regler-menu { background: none; border: 1px dashed #3a4058; color: #8a8f9c; border-radius: 8px; padding: 6px 10px; font-size: 12.5px; cursor: pointer; text-align: left; }
    .regler-menu:hover { color: #fff; border-color: #5a6280; }
    .pied-menu { display: flex; gap: 8px; align-items: stretch; }
    .pied-menu .regler-menu { flex: 1; }
    .langues { display: flex; border: 1px solid #3a4058; border-radius: 8px; overflow: hidden; flex: none; }
    .langues button { background: none; border: 0; color: #8a8f9c; font-size: 12px; font-weight: 600; padding: 0 9px; cursor: pointer; }
    .langues button[aria-pressed="true"] { background: #3a4058; color: #fff; }
    .langues button:hover { color: #fff; }
    .menu .titre-section { margin: 14px 10px 4px; font-size: 11px; letter-spacing: .1em; text-transform: uppercase; color: #6f7484; }
    .menu .ligne-menu { display: flex; align-items: center; gap: 4px; }
    .menu .ligne-menu a { flex: 1; min-width: 0; }
    .menu .ligne-menu.masque a { opacity: .35; text-decoration: line-through; }
    .menu .ligne-menu button { display: grid; place-items: center; background: var(--cote-2); border: 0; color: #d9dbe1; border-radius: 6px; width: 24px; height: 24px; cursor: pointer; font-size: 12px; flex: none; padding: 0; }
    .menu .ligne-menu button:hover { background: #3a4058; color: #fff; }
    .menu .ligne-menu button:disabled { opacity: .25; cursor: default; }`;
  document.head.append(style);
  // Le menu se règle ici même : pages cachées et ordre, gardés dans ce navigateur (localStorage).
  const lireReglage = () => { try { return JSON.parse(localStorage.getItem('labo-menu')) || {}; } catch { return {}; } };
  let reglage = lireReglage(), edition = false;
  const ordonnees = l => {   // une section, dans l'ordre choisi
    const ordre = reglage.ordre || [];
    return l.slice().sort((a, b) => (ordre.indexOf(a[0]) + 1 || 999) - (ordre.indexOf(b[0]) + 1 || 999));
  };
  const svg = d => `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">${d}</svg>`;
  const OEIL = svg('<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>');
  const OEIL_FERME = svg('<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><path d="M4 4l16 16"/>');
  const lien = (h, t) => `<a href="${h}"${h === ici ? ' aria-current="page"' : ''}><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONES[h]}</svg><span>${t}</span></a>`;
  const dessinerMenu = () => {
    const masques = reglage.masques || [];
    $('menu').innerHTML = SECTIONS.map(([titre, pages], n) => {
      const l = ordonnees(pages), vues = edition ? l : l.filter(([h]) => !masques.includes(h) || h === ici);
      if (!vues.length) return '';
      const lignes = edition
        ? vues.map(([h, t], k) => `<div class="ligne-menu${masques.includes(h) ? ' masque' : ''}">${lien(h, t)}
            <button type="button" data-section="${n}" data-monter="${k}" title="Monter"${k ? '' : ' disabled'}>↑</button>
            <button type="button" data-section="${n}" data-descendre="${k}" title="Descendre"${k < l.length - 1 ? '' : ' disabled'}>↓</button>
            <button type="button" data-cacher="${h}" title="${masques.includes(h) ? 'Afficher cette page' : 'Cacher cette page'}">${masques.includes(h) ? OEIL_FERME : OEIL}</button></div>`).join('')
        : vues.map(([h, t]) => lien(h, t)).join('');
      return (titre ? `<p class="titre-section">${titre}</p>` : '') + lignes;
    }).join('');
    $('regler-menu').textContent = edition ? 'Terminé' : 'Gérer le menu' + (masques.length ? ` (${masques.length} cachée${masques.length > 1 ? 's' : ''})` : '');
  };
  const garder = () => { localStorage.setItem('labo-menu', JSON.stringify(reglage)); dessinerMenu(); };
  cote.addEventListener('click', ev => {
    const b = ev.target.closest('button'); if (!b) return;
    if (b.dataset.langue) return b.dataset.langue !== LANGUE && changerLangue(b.dataset.langue);
    if (b.id === 'regler-menu') { edition = !edition; return dessinerMenu(); }
    if (b.dataset.cacher) {
      const m = new Set(reglage.masques || []);
      m.has(b.dataset.cacher) ? m.delete(b.dataset.cacher) : m.add(b.dataset.cacher);
      reglage.masques = [...m];
    } else {   // on échange deux pages voisines de la même section
      const tout = SECTIONS.flatMap(([, l]) => ordonnees(l).map(p => p[0]));
      const l = ordonnees(SECTIONS[+b.dataset.section][1]).map(p => p[0]);
      const k = +(b.dataset.monter ?? b.dataset.descendre), j = b.dataset.monter !== undefined ? k - 1 : k + 1;
      const [x, y] = [tout.indexOf(l[k]), tout.indexOf(l[j])];
      [tout[x], tout[y]] = [tout[y], tout[x]];
      reglage.ordre = tout;
    }
    garder();
  });
  contenu.append(...document.body.children);
  app.append(cote, contenu);
  document.body.prepend(app);
  dessinerMenu();
  const majEtat = async () => {
    const e = await direct(), [nom, classe] = silencieux(e) ? ['Sans nouvelles', 'attente'] : ETATS_DIRECT[e.etat] || ['Serveur injoignable', 'ko'];
    $('etat-cote').innerHTML = `<span class="pastille ${classe}"></span><b>Écriture : ${nom}</b>` +
      (e.groupe ? `<br>Groupe ${e.groupe}${e.tour ? ` · tour ${e.tour}/${e.tours_max}` : ''}` : '<br>Rien ne tourne');
  };
  majEtat(); setInterval(majEtat, 5000);
})();

/* ---------- Serveur ---------- */
const envoyer = d => fetch('/ecrire', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(d) });
let _infos = null;
const infos = () => _infos || (_infos = fetch('/infos').then(r => r.json()));
const bilan = () => fetch('/bilan').then(r => r.ok ? r.json() : null).catch(() => null);
const hasard = () => Math.floor(Math.random() * 1e9);

/* ---------- Petits outils ---------- */
const pc = v => Math.round(v * 100) + ' %';
const pc1 = v => (Math.round(v * 1000) / 10).toLocaleString('fr-FR') + ' %';
const nb = v => v.toFixed(2).replace('.', ',');
function teinte(v) { // du rouge (0 %) au vert (100 %), en restant lisible
  const h = Math.round(Math.max(0, Math.min(1, v)) * 120);
  return { clair: `hsl(${h} 85% 89%)`, fort: `hsl(${h} 75% ${h > 30 && h < 100 ? 29 : 36}%)` };
}
const FAMILLES = [['Minuscules', /[a-z]/], ['Majuscules', /[A-Z]/], ['Chiffres', /[0-9]/], ['Ponctuation et accents', /./]];
const famille = c => FAMILLES.findIndex(([, f]) => f.test(c));
function chemin(p) { // courbe qui passe entre les points, pour arrondir
  let s = `M${p[0]}`;
  for (let i = 1; i < p.length - 1; i++) s += `Q${p[i]} ${(p[i][0] + p[i + 1][0]) / 2},${(p[i][1] + p[i + 1][1]) / 2}`;
  return s + `L${p.length > 1 ? p[p.length - 1] : [p[0][0] + .01, p[0][1]]}`;
}
function miniature(traits, couleur = '#1b2f6b') { // un caractère en SVG ; y monte dans les données
  const tout = traits.flat(), xs = tout.map(p => p[0]), ys = tout.map(p => -p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys, -1), y1 = Math.max(...ys, 0.1);
  const c = Math.max(x1 - x0, y1 - y0) + .6, mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  const d = traits.map(t => chemin(t.map(([x, y]) => [+(x).toFixed(3), +(-y).toFixed(3)]))).join('');
  return `<svg viewBox="${mx - c / 2} ${my - c / 2} ${c} ${c}" aria-hidden="true"><path d="${d}" fill="none" stroke="${couleur}" stroke-width="${c / 26}" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

/* ---------- La feuille : le stylo écrit, trait après trait ---------- */
class Feuille {
  constructor(canvas, { marge = 2.6, haut = 3.2, interligne = 4.2, vitesse = 26, lignesMin = 2, hauteurMin = 0 } = {}) {
    Object.assign(this, { hauteurMin, canvas, ctx: canvas.getContext('2d'), marge, haut, interligne, vitesse, lignesMin, page: null, avance: 0, total: 0, image: 0, fin: null });
  }
  get echelle() { return innerWidth < 640 ? 14 : 20; }
  get largeur() { return Math.max(5, this.canvas.parentElement.clientWidth / this.echelle - 2 * this.marge); }
  afficher(page, anime = true) {
    this.total = 0; let fin = null;
    page.traits = page.traits.map(points => {
      const long = points.slice(1).reduce((s, p, i) => s + Math.hypot(p[0] - points[i][0], p[1] - points[i][1]), 0);
      const saut = fin ? Math.min(3, Math.hypot(points[0][0] - fin[0], points[0][1] - fin[1])) * .5 : 0;
      const debut = this.total + saut; this.total = debut + Math.max(long, .1); fin = points[points.length - 1];
      return { points, debut, fin: this.total };
    });
    this.page = page; this.avance = anime ? 0 : this.total;
    this.preparer();
    cancelAnimationFrame(this.image);
    if (!anime || matchMedia('(prefers-reduced-motion: reduce)').matches) { this.avance = this.total; this.dessiner(); return Promise.resolve(); }
    return new Promise(fini => {
      let avant = performance.now();
      const pas = t => {
        this.avance += Math.max(0, t - avant) / 1000 * Math.max(this.vitesse, this.total / 20); avant = t; // 20 s au plus
        this.dessiner();
        if (this.avance < this.total) this.image = requestAnimationFrame(pas); else fini();
      };
      this.image = requestAnimationFrame(pas);
    });
  }
  toutAfficher() { cancelAnimationFrame(this.image); this.avance = this.total; this.dessiner(); }
  preparer() {
    const l = this.canvas.parentElement.clientWidth, e = this.echelle, lignes = Math.max(this.lignesMin, this.page ? this.page.lignes : 0);
    const h = Math.max(this.hauteurMin, (lignes * this.interligne + 1.6) * e), d = devicePixelRatio || 1;
    this.canvas.width = l * d; this.canvas.height = h * d; this.canvas.style.height = h + 'px';
    this.ctx.setTransform(d * e, 0, 0, d * e, 0, 0);
    this.lignes = Math.floor(h / e / this.interligne);
  }
  dessiner() {
    const ctx = this.ctx, l = this.canvas.width / (devicePixelRatio || 1) / this.echelle;
    ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, this.canvas.width, this.canvas.height); ctx.restore();
    ctx.save(); ctx.translate(this.marge, this.haut);
    ctx.lineCap = ctx.lineJoin = 'round';
    for (let i = 0; i < Math.max(this.lignes, 1); i++) { // lignes du cahier : ligne d'écriture et hauteur d'un x
      ctx.strokeStyle = '#d6e1f0'; ctx.lineWidth = .06; ctx.beginPath(); ctx.moveTo(-this.marge, i * this.interligne); ctx.lineTo(l, i * this.interligne); ctx.stroke();
      ctx.strokeStyle = '#eef2f8'; ctx.lineWidth = .04; ctx.beginPath(); ctx.moveTo(-this.marge, i * this.interligne - 1); ctx.lineTo(l, i * this.interligne - 1); ctx.stroke();
    }
    ctx.strokeStyle = '#1b2f6b'; ctx.lineWidth = .14;
    let pointe = null;
    if (this.page) for (const t of this.page.traits) {
      if (this.avance < t.debut) break;
      let p = t.points;
      if (this.avance < t.fin) { // trait en cours
        const k = (this.avance - t.debut) / (t.fin - t.debut) * (p.length - 1), i = Math.floor(k), a = p[i], b = p[Math.min(i + 1, p.length - 1)];
        p = [...p.slice(0, i + 1), [a[0] + (b[0] - a[0]) * (k - i), a[1] + (b[1] - a[1]) * (k - i)]];
      }
      ctx.stroke(new Path2D(chemin(p))); pointe = p[p.length - 1];
    }
    if (pointe && this.avance < this.total) this.stylo(...pointe);
    ctx.restore();
  }
  stylo(x, y) {
    const ctx = this.ctx;
    ctx.save(); ctx.translate(x, y); ctx.rotate(.65);
    ctx.fillStyle = 'rgba(0,0,0,.12)'; ctx.fillRect(-.05, -3.5, .45, 2.9);
    ctx.fillStyle = '#1f1d1a'; ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(-.2, -.7); ctx.lineTo(.2, -.7); ctx.fill();
    ctx.fillStyle = '#c8a24a'; ctx.fillRect(-.2, -.95, .4, .25);
    ctx.fillStyle = '#1b2f6b'; ctx.fillRect(-.2, -3.6, .4, 2.65); ctx.restore();
  }
  svg() {
    if (!this.page) return;
    const l = this.largeur + 2 * this.marge, h = this.page.lignes * this.interligne + 1.6;
    const s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${-this.marge} ${-this.haut} ${l} ${h}" fill="none" stroke="#1b2f6b" stroke-width=".14" stroke-linecap="round" stroke-linejoin="round">${this.page.traits.map(t => `<path d="${chemin(t.points)}"/>`).join('')}</svg>`;
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([s], { type: 'image/svg+xml' })); a.download = 'ecriture.svg'; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
}

/* ---------- Petite courbe en SVG ---------- */
function courbe(valeurs, { min = null, max = null, hauteur = 150, format = v => v.toFixed(2), couleur = '#1b3a8a', cible = null, debut = 1 } = {}) {
  const L = 600, H = hauteur, g = 40, d = 8, h = 8, b = 20;
  const lo = min ?? Math.min(...valeurs), hi = max ?? Math.max(...valeurs), e = hi - lo || 1;
  const x = i => g + (valeurs.length < 2 ? 0 : i / (valeurs.length - 1)) * (L - g - d);
  const y = v => h + (1 - (v - lo) / e) * (H - h - b);
  const pts = valeurs.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
  const graduations = [lo, lo + e / 2, hi].map(v => `<line x1="${g}" x2="${L - d}" y1="${y(v)}" y2="${y(v)}" stroke="#e3e2dc"/><text x="${g - 6}" y="${y(v) + 4}" text-anchor="end">${format(v)}</text>`).join('');
  const seuil = cible === null ? '' : `<line x1="${g}" x2="${L - d}" y1="${y(cible)}" y2="${y(cible)}" stroke="#2c7a4b" stroke-dasharray="4 4"/><text x="${L - d}" y="${y(cible) - 4}" text-anchor="end" fill="#2c7a4b">${format(cible)}</text>`;
  const dernier = valeurs.length ? `<circle cx="${x(valeurs.length - 1)}" cy="${y(valeurs[valeurs.length - 1])}" r="3.5" fill="${couleur}"/>` : '';
  return `<svg viewBox="0 0 ${L} ${H}" role="img" aria-label="Courbe" style="width:100%;height:auto;font:11px Consolas, monospace;fill:#6a6a65">${graduations}${seuil}
    <polyline points="${pts}" fill="none" stroke="${couleur}" stroke-width="2" stroke-linejoin="round"/>${dernier}
    <text x="${g}" y="${H - 4}">tour ${debut}</text><text x="${L - d}" y="${H - 4}" text-anchor="end">tour ${debut + valeurs.length - 1}</text></svg>`;
}
