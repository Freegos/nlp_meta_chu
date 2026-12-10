# /// script
# requires-python = ">=3.14,<3.15"
# dependencies = [
#     "torch==2.14.1",
#     "transformers>=4.56",
#     "accelerate",
#     "numpy",
#     "pandas",
#     "scikit-learn",
#     "scipy",
#     "matplotlib",
#     "gender-guesser",
# ]
#
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu130"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch" }
# ///
"""Analyse des thèmes avec des modèles locaux (GPU NVIDIA), en complément de NLP.py.

1. Embeddings PubMedBERT de chaque article (titre + résumé)
2. Regroupement en 8 thèmes (k-means sphérique sur GPU)
3. Nom et synthèse de chaque thème par un LLM local (< 5 milliards de paramètres)
4. Comparaison avec la NMF de NLP.py, figures par thème

Windows (PowerShell), depuis le dossier llm_local :
    uv run analyse_gpu_local.py --sample 10000     # essai
    uv run analyse_gpu_local.py                    # corpus complet

Rien n'est écrit en dehors du dossier de sortie (llm_local/resultats/ par défaut).
"""

import argparse
import gc
import json
import random
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

EMB_MODEL = "NeuML/pubmedbert-base-embeddings"
LLM_MODEL = "Qwen/Qwen3-4B"
ANNEE_MIN, ANNEE_MAX = 1955, 2026
MIN_ART_ANNEE = 30
SEED = 0

# Mêmes réglages que NLP.py, pour que la comparaison porte sur la même NMF
DOMAIN_STOP = {
    "patient", "patients", "study", "studies", "result", "results", "conclusion", "conclusions",
    "method", "methods", "background", "objective", "aim", "use", "used", "using", "included",
    "associated", "compared", "group", "groups", "analysis", "showed", "found", "high", "low",
    "year", "years", "case", "cases", "significant", "significantly", "data", "ci", "vs", "sub", "sup",
}
STOP = sorted(ENGLISH_STOP_WORDS | DOMAIN_STOP)
SECTIONS = (r"\b(?:BACKGROUND|OBJECTIVES?|AIMS?|PURPOSE|INTRODUCTION|DESIGN|SETTING|PATIENTS|"
            r"MATERIALS? AND METHODS|METHODS?|RESULTS?|CONCLUSIONS?|DISCUSSION)\s*:")


def charger(dossier, sample):
    lignes, vus = [], set()
    for f in sorted(dossier.glob("*.jsonl")):
        m = re.search(r"(?:19|20)\d{2}", f.stem)
        annee_fichier = int(m.group()) if m else None
        with open(f, encoding="utf-8") as h:
            for ligne in h:
                a = json.loads(ligne)
                resume = a.get("abstract")
                if isinstance(resume, list):
                    resume = " ".join(map(str, resume))
                if not resume or len(resume.strip()) <= 50 or resume in vus:
                    continue
                vus.add(resume)
                an = re.search(r"(?:19|20)\d{2}", str(a.get("year") or ""))
                an = int(an.group()) if an else annee_fichier
                if an is None or not ANNEE_MIN <= an <= ANNEE_MAX:
                    continue
                auteurs = a.get("authors") or []
                prenoms = [""] * len(auteurs)
                for i, x in enumerate(auteurs):
                    if isinstance(x, dict):
                        low = {str(k).lower(): v for k, v in x.items()}
                        prenoms[i] = str(next((low[k] for k in (
                            "forename", "fore_name", "first_name", "firstname", "given") if low.get(k)), ""))
                propre = " ".join(re.sub(SECTIONS, " ", resume).split())
                lignes.append((f"{a.get('title') or ''}. {propre}", str(a.get("title") or ""), an,
                               len(auteurs), prenoms[0] if prenoms else "", prenoms[-1] if prenoms else ""))
        print(f"  {f.name} : {len(lignes)} articles cumulés", flush=True)
    if not lignes:
        raise SystemExit(f"Aucun article trouvé dans {dossier.resolve()}")
    df = pd.DataFrame(lignes, columns=["text", "title", "year", "n_auteurs", "premier", "dernier"])
    if sample and sample < len(df):
        df = df.sample(sample, random_state=SEED).sort_index().reset_index(drop=True)
    return df


@torch.inference_mode()
def embeddings(textes, device, batch):
    tok = AutoTokenizer.from_pretrained(EMB_MODEL)
    modele = AutoModel.from_pretrained(EMB_MODEL, dtype=torch.float16).to(device).eval()
    # textes triés par longueur : moins de remplissage inutile
    ordre = np.argsort([len(t) for t in textes])
    E = np.zeros((len(textes), modele.config.hidden_size), dtype=np.float16)
    debut = time.time()
    for n, i in enumerate(range(0, len(textes), batch)):
        idx = ordre[i:i + batch]
        x = tok([textes[j] for j in idx], padding=True, truncation=True, max_length=512,
                return_tensors="pt").to(device)
        h = modele(**x).last_hidden_state.float()
        masque = x["attention_mask"].unsqueeze(-1)
        v = (h * masque).sum(1) / masque.sum(1)
        E[idx] = torch.nn.functional.normalize(v, dim=1).half().cpu().numpy()
        if n % 100 == 0:
            fait = i + len(idx)
            print(f"  embeddings {fait}/{len(textes)} ({fait / (time.time() - debut):.0f} art./s)", flush=True)
    del modele
    gc.collect()
    torch.cuda.empty_cache()
    return E


def kmeans_spherique(E, k, device, essais=5, iterations=100):
    """k-means sur vecteurs normalisés ; on garde l'essai de meilleure similarité moyenne."""
    X = torch.from_numpy(E).to(device).float()
    gen = torch.Generator(device=device).manual_seed(SEED)
    meilleur = None
    for _ in range(essais):
        # initialisation k-means++
        C = X[torch.randint(len(X), (1,), generator=gen, device=device)]
        for _ in range(k - 1):
            d = (1 - (X @ C.T).max(1).values).clamp_min(0)
            C = torch.cat([C, X[torch.multinomial(d / d.sum(), 1, generator=gen)]])
        precedent = None
        for _ in range(iterations):
            sim, lab = (X @ C.T).max(1)
            if precedent is not None and torch.equal(lab, precedent):
                break
            precedent = lab
            somme = torch.zeros_like(C).index_add_(0, lab, X)
            vides = torch.bincount(lab, minlength=k) == 0
            somme[vides] = C[vides]
            C = torch.nn.functional.normalize(somme, dim=1)
        score = sim.mean().item()
        print(f"  essai k-means : similarité moyenne {score:.4f}", flush=True)
        if meilleur is None or score > meilleur[0]:
            sim, lab = (X @ C.T).max(1)
            meilleur = (score, lab.cpu().numpy(), sim.cpu().numpy())
    del X
    torch.cuda.empty_cache()
    return meilleur[1], meilleur[2]


def mots_par_theme(textes, labels, k, n=12):
    """c-TF-IDF : mots caractéristiques de chaque thème."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(textes), min(len(textes), 100_000), replace=False)
    classes = [" ".join(textes[i] for i in idx if labels[i] == c) for c in range(k)]
    v = TfidfVectorizer(stop_words=STOP, sublinear_tf=True, max_features=50_000)
    M = v.fit_transform(classes).toarray()
    mots = v.get_feature_names_out()
    return [mots[M[c].argsort()[::-1][:n]].tolist() for c in range(k)]


@torch.inference_mode()
def nommer(df, labels, sim, mots, k, device, n_articles=20):
    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    modele = AutoModelForCausalLM.from_pretrained(LLM_MODEL, dtype=torch.bfloat16).to(device).eval()
    rng = random.Random(SEED)
    themes = []
    for c in range(k):
        membres = np.flatnonzero(labels == c)
        # articles variés tirés dans la moitié la plus proche du centre
        proches = membres[np.argsort(sim[membres])[::-1][:max(n_articles, len(membres) // 2)]]
        choisis = rng.sample(list(proches), min(n_articles, len(proches)))
        extraits = "\n".join(f"- {df.title.iat[i]} : {df.text.iat[i][len(df.title.iat[i]) + 2:][:300]}"
                             for i in choisis)
        messages = [{"role": "user", "content": (
            "Voici un groupe d'articles biomédicaux français réunis automatiquement.\n"
            f"Mots caractéristiques : {', '.join(mots[c])}\n\nExtraits :\n{extraits}\n\n"
            "Réponds en français, uniquement par un objet JSON avec les clés "
            '"nom" (3 à 6 mots, couvrant tout le groupe et pas un article particulier) '
            'et "synthese" (2 phrases).')}]
        x = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                    return_dict=True, return_tensors="pt").to(device)
        sortie = modele.generate(**x, max_new_tokens=300, do_sample=False)
        brut = tok.decode(sortie[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        try:
            rep = json.loads(re.search(r"\{.*\}", brut, re.S).group())
        except (AttributeError, json.JSONDecodeError):
            rep = {"nom": f"Thème {c}", "synthese": brut}
        themes.append({"theme": c, "nom": rep.get("nom", f"Thème {c}"), "synthese": rep.get("synthese", ""),
                       "effectif": int(len(membres)), "mots_cles": mots[c],
                       "articles_lus": [df.title.iat[i] for i in choisis]})
        print(f"  T{c} ({len(membres)} art.) : {themes[-1]['nom']}", flush=True)
    del modele
    gc.collect()
    torch.cuda.empty_cache()
    return themes


def nmf_reference(textes, k):
    v = TfidfVectorizer(stop_words=STOP, sublinear_tf=True, min_df=5, max_df=0.5, ngram_range=(1, 2))
    X = v.fit_transform([t.lower() for t in textes])
    nmf = NMF(n_components=k, init="nndsvd", random_state=SEED, max_iter=400)
    W = nmf.fit_transform(X)
    mots = v.get_feature_names_out()
    noms = [", ".join(mots[h.argsort()[::-1][:3]]) for h in nmf.components_]
    return W.argmax(1), noms


def figures(df, noms, sortie):
    d = df.assign(theme_nom=[f"B{t}: {noms[t]}" for t in df.theme])
    effectifs = d.year.value_counts()
    d = d[d.year.isin(effectifs[effectifs >= MIN_ART_ANNEE].index)]

    def sauver(nom):
        plt.savefig(sortie / f"{nom}.png", dpi=130, bbox_inches="tight")
        plt.close("all")

    part = pd.crosstab(d.year, d.theme_nom, normalize="index").rolling(3, min_periods=1, center=True).mean()
    part.plot.area(figsize=(12, 6), title="Part de chaque thème par année (lissé sur 3 ans)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    sauver("03_themes_part_par_annee")
    pd.crosstab(d.year, d.theme_nom).plot(figsize=(12, 5), title="Nombre d'articles par thème et par année")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    sauver("04_themes_volumes")

    import gender_guesser.detector as gd
    detecteur = gd.Detector()

    def genre(p):
        # même règle que NLP.py : les initiales sont ignorées
        m = re.sub(r"[^\w\-\s]", " ", str(p)).split()
        if not m or len(m[0]) < 2 or (m[0].isupper() and len(m[0]) <= 3):
            return None
        for essai in dict.fromkeys([m[0], m[0].split("-")[0]]):
            g = detecteur.get_gender(essai.capitalize())
            if g in ("male", "mostly_male"):
                return 0.0
            if g in ("female", "mostly_female"):
                return 1.0
        return None

    d = d[d.n_auteurs >= 2]
    memo = {p: genre(p) for p in pd.unique(d[["premier", "dernier"]].values.ravel())}
    par_theme = pd.DataFrame({
        place: d[place].map(memo).astype(float).groupby(d.theme_nom).mean()
        for place in ("dernier", "premier")
    }).dropna()
    if len(par_theme):
        par_theme.sort_values("premier").plot.barh(figsize=(8, 5), title="Part de femmes par thème et par place")
        plt.axvline(0.5, color="grey", ls="--", lw=0.8)
        sauver("08_femmes_par_theme")


def main():
    ici = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ici.parent / "data" / "pubmed_france")
    p.add_argument("--out", type=Path, default=ici / "resultats")
    p.add_argument("--sample", type=int, default=0, help="nombre d'articles pour un essai (0 = tout)")
    p.add_argument("--themes", type=int, default=8)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--sans-nmf", action="store_true", help="ne pas recalculer la NMF de comparaison")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Pas de GPU CUDA détecté : vérifier le pilote NVIDIA et la version de torch.")
    device = "cuda"
    print("GPU :", torch.cuda.get_device_name(0), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    durees, t = {}, time.time()

    def chrono(nom):
        nonlocal t
        durees[nom] = round(time.time() - t, 1)
        print(f"== {nom} : {durees[nom]} s", flush=True)
        t = time.time()

    df = charger(args.data, args.sample)
    textes = df.text.tolist()
    chrono("chargement")
    E = embeddings(textes, device, args.batch)
    np.save(args.out / "embeddings.npy", E)
    chrono("embeddings")
    labels, sim = kmeans_spherique(E, args.themes, device)
    df["theme"] = labels
    chrono("kmeans")
    mots = mots_par_theme(textes, labels, args.themes)
    themes = nommer(df, labels, sim, mots, args.themes, device)
    (args.out / "themes.json").write_text(json.dumps(themes, indent=2, ensure_ascii=False), encoding="utf-8")
    chrono("llm")
    figures(df, [x["nom"] for x in themes], args.out)
    chrono("figures")

    bilan = {"articles": len(df), "embedding": EMB_MODEL, "llm": LLM_MODEL, "durees_s": durees}
    if not args.sans_nmf:
        ref, noms_ref = nmf_reference(textes, args.themes)
        table = pd.crosstab(pd.Series(ref, name="nmf"), pd.Series(labels, name="bert"))
        table = table.reindex(index=range(args.themes), columns=range(args.themes), fill_value=0)
        i, j = linear_sum_assignment(-table.values)
        bilan.update({
            "accord_apres_appariement": round(float(table.values[i, j].sum() / len(df)), 3),
            "ari": round(float(adjusted_rand_score(ref, labels)), 3),
            "nmi": round(float(normalized_mutual_info_score(ref, labels)), 3),
            "appariement": [{"nmf": noms_ref[a], "bert": themes[b]["nom"]} for a, b in zip(i, j)],
        })
        table.index = [f"N{a}: {noms_ref[a]}" for a in table.index]
        table.columns = [f"B{b}: {themes[b]['nom']}" for b in table.columns]
        table.to_csv(args.out / "croisement_nmf_bert.csv", encoding="utf-8")
        chrono("nmf")
    (args.out / "bilan.json").write_text(json.dumps(bilan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTerminé. Résultats dans {args.out.resolve()}")


if __name__ == "__main__":
    main()
