/* Fait tourner le code Python d'écriture dans le navigateur (Pyodide), à part de la page pour qu'elle reste fluide.

Messages reçus : {texte, controle, attache, graine, largeur}. Messages envoyés : {etat}, {pret, alphabet}, {page} ou {erreur}. */
import { loadPyodide } from 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs';

const pret = (async () => {
  postMessage({ etat: 'Loading Python…' });
  const py = await loadPyodide();
  postMessage({ etat: 'Loading NumPy…' });
  await py.loadPackage('numpy');
  postMessage({ etat: 'Loading the networks…' });
  const fichiers = await (await fetch('fichiers.json')).json();
  await Promise.all(fichiers.map(async f => {
    const r = await fetch(f);
    if (!r.ok) throw new Error(f + ' : ' + r.status);
    const dossier = f.split('/').slice(0, -1).join('/');
    if (dossier) py.FS.mkdirTree(dossier);
    py.FS.writeFile(f, new Uint8Array(await r.arrayBuffer()));
  }));
  await py.runPythonAsync('from demo import ecrire_demo, ALPHABET');
  postMessage({ pret: true, alphabet: py.globals.get('ALPHABET') });
  return py;
})().catch(e => { postMessage({ erreur: String(e) }); throw e; });

onmessage = async ({ data }) => {
  const py = await pret;
  try {
    const f = py.globals.get('ecrire_demo');
    postMessage({ page: JSON.parse(f(data.texte, data.controle, data.attache, data.graine, data.largeur)) });
  } catch (e) {
    postMessage({ erreur: String(e) });
  }
};
