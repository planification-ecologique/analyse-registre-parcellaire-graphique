#!/usr/bin/env python3
"""
Analyse des rotations de cultures sur plusieurs années à partir de la grille
construite par rpg_grille.py.

Chaque pixel de la grille est un emplacement fixe dont on connaît la culture
déclarée chaque année : on en déduit des séquences de cultures, agrégées par
région (en hectares : 1 pixel = res² m²).

Sorties (dans resultats/) :
  - transitions_par_region.csv       : surface passant de la culture A (année N) à B (année N+1)
  - sequences_<k>ans_par_region.csv  : enchaînements sur k années consécutives les plus fréquents
  - sequences_completes_par_region.csv : séquences sur toute la période les plus fréquentes
  - indicateurs_par_region.csv       : surface suivie, diversité, monoculture...
  - verification_surfaces.csv        : surface par groupe et par année (contrôle)
  - couverts_par_culture.csv         : part de chaque culture principale déclarée avec une culture dérobée
  - derobees_par_region.csv          : surface de chaque culture dérobée déclarée, par année
  - couverts_typologie_par_region.csv : typologie des couverts déclarés (CIPAN, couvert recherché,
                                       légumineuses, biomasse...), selon data/glossaire_couverts.csv
  - couverts_couples_par_region.csv  : couples d'espèces de couverts les plus étendus
  - familles_rotation_par_region.csv : familles de rotation (séquences regroupées quel que soit l'ordre :
                                       blé-orge-colza, blé-maïs, prairies permanentes, légumes...)
  - familles_exemples_<k>ans_france.csv : enchaînements les plus fréquents dans chaque famille
  - intercultures_par_region.csv     : entre deux années, surface où un couvert d'été ou d'hiver
                                       peut s'intercaler (data/calendrier_cultures.csv) et surface
                                       où une culture dérobée a été déclarée
  - intercultures_par_culture.csv    : idem par culture détaillée (codes du calendrier : orge d'hiver /
                                       de printemps...), les autres codes par groupe de cultures

Exemples :
  python rpg_rotations.py                          # toutes les années disponibles, par groupe de cultures
  python rpg_rotations.py --k 4 --top 30
  python rpg_rotations.py --niveau culture         # au niveau du code culture (CODE_CULTU)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from rpg_grille import REGIONS, REGION_ID, SORTIE_DIR, DATA_DIR

RESULTATS_DIR = Path(__file__).parent / "resultats"
NOM_REGION = {i: f"{code} {REGIONS[code]}" for code, i in REGION_ID.items()}

# Groupes "permanents" : leurs séquences ne relèvent pas d'une rotation
GROUPES_PERMANENTS = {17, 18, 20, 21, 22, 23, 26}  # estives, prairies permanentes, vergers, vignes, fruits à coque, oliviers, canne


def charger_libelles(niveau: str, codes: pd.DataFrame) -> dict[int, str]:
    if niveau == "groupe":
        f = DATA_DIR / "REF_CULTURES_GROUPES_CULTURES_2025.csv"
        if f.exists():
            ref = pd.read_csv(f, sep=";", dtype=str)
            # libellé le plus fréquent du groupe (le référentiel contient quelques incohérences)
            return {int(g): lib.mode().iloc[0] for g, lib in ref.groupby("CODE_GROUPE_CULTURE").LIBELLE_GROUPE_CULTURE}
        return {}
    f = DATA_DIR / "REF_CULTURES_2025.csv"
    lib = {}
    if f.exists():
        ref = pd.read_csv(f, sep=";", dtype=str).drop_duplicates("CODE", keep="last")
        lib = dict(zip(ref.CODE, ref.LIBELLE_CULTURE))
    return {int(i): f"{c} {lib.get(c, '')}".strip() for i, c in zip(codes.ID, codes.CODE_CULTU)}


def charger_pile(dossier: Path, res: int, annees: list[int], codes: pd.DataFrame):
    """Renvoie (idx, regions, ids[n_pixels, n_annees], groupes[n_pixels, n_annees]) pour les pixels agricoles.

    ids : identifiant de culture de codes.csv (0 = rien) ; groupes : groupe de cultures correspondant."""
    with rasterio.open(dossier / f"region_{res}m.tif") as src:
        regions = src.read(1)
    masque = regions > 0
    idx = np.flatnonzero(masque)
    regions = regions.ravel()[idx]

    ids = np.zeros((idx.size, len(annees)), dtype=np.uint16)
    for j, annee in enumerate(annees):
        with rasterio.open(dossier / f"rpg_{res}m_{annee}.tif") as src:
            ids[:, j] = src.read(1).ravel()[idx]
    groupes = groupe_par_id(codes)[ids]
    return idx, regions, ids, groupes


def groupe_par_id(codes: pd.DataFrame) -> np.ndarray:
    conv = np.zeros(int(codes.ID.max()) + 1, dtype=np.int16)
    conv[codes.ID.to_numpy()] = codes.CODE_GROUP.fillna(0).astype(int).to_numpy()
    return conv


# ---------------------------------------------------------------------------
# Familles de rotations : on regroupe les séquences qui contiennent les mêmes
# cultures, quel que soit leur ordre (blé-orge-colza = orge-colza-blé...).
# ---------------------------------------------------------------------------
GROUPE_COMPOSANTE = {17: "PP", 18: "PP", 21: "VIG", 20: "ARB", 22: "ARB", 23: "ARB", 26: "ARB",
                     16: "PT", 19: "PT", 11: "GEL", 28: "DIV", 14: "RIZ", 25: "LEG", 9: "IND", 24: "IND",
                     2: "MAIS", 1: "BLE", 3: "ORGE", 4: "AC", 5: "COLZA", 6: "TRN", 7: "OLEAG", 8: "PROT", 15: "PROT"}
COMPOSANTES = list(dict.fromkeys(GROUPE_COMPOSANTE.values()))
# Familles définies par une règle, testées dans cet ordre (part des années observées)
FAMILLES_REGLES = [
    ("Prairies permanentes et estives", lambda p: p["PP"] >= .5),
    ("Vignes", lambda p: p["VIG"] >= .5),
    ("Vergers, fruits à coque, oliviers", lambda p: p["ARB"] >= .5),
    ("Divers (bordures, surfaces non exploitées)", lambda p: p["DIV"] >= .5),
    ("Jachère", lambda p: p["GEL"] >= .5),
    ("Prairies temporaires et maïs", lambda p: (p["PT"] >= .5) & (p["MAIS"] >= .2)),
    ("Prairies temporaires et fourrages", lambda p: p["PT"] >= .5),
    ("Riz", lambda p: p["RIZ"] >= .5),
    ("Légumes ou fleurs en rotation (hors pomme de terre)", lambda p: p["LEG"] >= .2),
    ("Maïs en quasi-monoculture", lambda p: p["MAIS"] >= .7),
]
# Sinon : famille nommée par ses (au plus 5) cultures principales présentes ≥ 20 % des années.
# La pomme de terre (codes PTC, PTF du groupe « légumes ou fleurs ») y est traitée comme une grande culture.
GRANDES_CULTURES = {"BLE": "blé", "ORGE": "orge", "AC": "autres céréales", "MAIS": "maïs", "COLZA": "colza",
                    "TRN": "tournesol", "OLEAG": "soja et autres oléagineux", "PROT": "protéagineux",
                    "IND": "betterave et cult. industrielles", "PDT": "pomme de terre",
                    "PT": "prairie temporaire"}
CODES_POMME_DE_TERRE = ["PTC", "PTF"]
MAX_CULTURES_FAMILLE = 5  # 5 × 20 % : une culture sur 10 ans ne peut en avoir plus
SEUIL_COMPOSANTE = 0.2
CODE_COMBINAISON = 1000


def libelle_combinaison(masque: int) -> str:
    noms = [n for i, n in enumerate(GRANDES_CULTURES.values()) if masque >> i & 1]
    if not noms:
        return "Grandes cultures sans culture principale (≥ 20 %)"
    texte = " – ".join(noms) if len(noms) > 1 else f"{noms[0]} majoritaire"
    return texte[0].upper() + texte[1:]


def familles_rotation(groupes: np.ndarray, min_annees: int,
                      pomme_de_terre: np.ndarray | None = None) -> tuple[np.ndarray, dict[int, str]]:
    """Famille de rotation de chaque pixel (0 = observé moins de min_annees ans).

    pomme_de_terre : booléen (pixels × années), vrai les années en pomme de terre ;
    ces années sont retirées des légumes et comptées comme la grande culture « PDT »."""
    lut = np.zeros(32, np.uint8)
    for g, c in GROUPE_COMPOSANTE.items():
        lut[g] = COMPOSANTES.index(c) + 1
    comp = lut[groupes]
    nobs = (groupes > 0).sum(axis=1)
    nobs_f = np.maximum(nobs, 1).astype(np.float32)
    cnt = {c: (comp == i + 1).sum(axis=1, dtype=np.uint8) for i, c in enumerate(COMPOSANTES)}
    cnt["PDT"] = np.zeros_like(cnt["LEG"]) if pomme_de_terre is None else pomme_de_terre.sum(axis=1, dtype=np.uint8)
    cnt["LEG"] = cnt["LEG"] - cnt["PDT"]
    del comp
    parts = {c: n / nobs_f for c, n in cnt.items()}

    famille = np.zeros(groupes.shape[0], np.int32)
    libelles = {}
    reste = np.ones(groupes.shape[0], bool)
    for code, (nom, regle) in enumerate(FAMILLES_REGLES, start=1):
        m = reste & regle(parts)
        famille[m] = code
        reste &= ~m
        libelles[code] = nom

    # Combinaisons de grandes cultures : les 5 cultures les plus fréquentes parmi celles ≥ 20 %
    gc = list(GRANDES_CULTURES)
    sel = np.flatnonzero(reste)
    m = np.stack([cnt[c][sel] for c in gc], axis=1)
    rang = np.argsort(np.argsort(-m.astype(np.int16), axis=1, kind="stable"), axis=1)
    garde = (rang < MAX_CULTURES_FAMILLE) & (m >= SEUIL_COMPOSANTE * nobs[sel, None])
    masque = (garde * (1 << np.arange(len(gc)))).sum(axis=1)
    famille[sel] = CODE_COMBINAISON + masque
    for mq in np.unique(masque):
        libelles[CODE_COMBINAISON + int(mq)] = libelle_combinaison(int(mq))

    famille[nobs < min_annees] = 0
    return famille, libelles


# ---------------------------------------------------------------------------
# Intercultures : d'après les dates de semis et de récolte, un couvert peut-il
# s'intercaler entre la culture de l'année N et celle de l'année N+1 ?
# ---------------------------------------------------------------------------
# Écart = mois de semis de la culture N+1 − mois de récolte de la culture N (en mois)
DUREE_COUVERT_ETE = 4         # culture N+1 semée à l'automne : couvert d'été si écart ≥ 4 mois
DUREE_COUVERT_HIVER_COURT = 5  # culture N+1 semée au printemps : couvert d'hiver court si écart ≥ 5 mois
DUREE_COUVERT_HIVER_LONG = 7   # ... couvert d'hiver long si écart ≥ 7 mois
CATEGORIES_INTERCULTURE = [
    f"Couvert d'hiver long ({DUREE_COUVERT_HIVER_LONG} mois ou plus)",
    f"Couvert d'été ({DUREE_COUVERT_ETE} mois ou plus)",
    f"Couvert d'hiver court ({DUREE_COUVERT_HIVER_COURT} à {DUREE_COUVERT_HIVER_LONG - 1} mois)",
    "Interculture trop courte pour un couvert",
    "Sol déjà couvert (prairie, culture pérenne, jachère)",
    "Calendrier inconnu",
]


def matrice_interculture(codes: pd.DataFrame, calendrier: pd.DataFrame) -> np.ndarray:
    """M[id_culture_N, id_culture_N+1] = numéro de catégorie (1..6, index dans CATEGORIES_INTERCULTURE + 1)."""
    cal = calendrier.set_index("code")
    n = int(codes.ID.max()) + 1
    semis, recolte = np.full(n, np.nan), np.full(n, np.nan)
    couvert, connu = np.zeros(n, bool), np.zeros(n, bool)
    for i, code, groupe in zip(codes.ID, codes.CODE_CULTU, codes.CODE_GROUP):
        cle = code if code in cal.index else f"groupe:{groupe}" if pd.notna(groupe) else None
        if cle is None or cle not in cal.index:
            continue
        r = cal.loc[cle]
        connu[i] = True
        if r.sol_couvert == 1:
            couvert[i] = True
            continue
        # date de semis comptée en mois depuis le 1er janvier de l'année N (culture semée pour la récolte N+1)
        semis[i] = r.semis_mois + (0 if r.semis_annee_precedente == 1 else 12)
        recolte[i] = r.recolte_mois
    ecart = semis[None, :] - recolte[:, None]
    automne = semis[None, :] <= 12  # culture N+1 semée à l'automne de l'année N
    with np.errstate(invalid="ignore"):
        cat = np.select(
            [couvert[:, None] | couvert[None, :],
             ~(connu[:, None] & connu[None, :]),
             automne & (ecart >= DUREE_COUVERT_ETE),
             automne,
             ecart >= DUREE_COUVERT_HIVER_LONG,
             ecart >= DUREE_COUVERT_HIVER_COURT],
            [5, 6, 2, 4, 1, 3], default=4)
    return cat.astype(np.uint8)


# ---------------------------------------------------------------------------
# Typologie des couverts déclarés (cultures dérobées), reprise de
# l'ancien script "Analyse donnee couverts.py"
# ---------------------------------------------------------------------------
TYPES_CULTURE_PRINCIPALE = {
    "Prairies permanentes et estives": [17, 18],
    "Prairies temporaires et fourrages": [16, 19],
    "Jachères": [11],
    "Arboriculture (vergers, fruits à coque, oliviers)": [20, 22, 23],
    "Cultures pérennes (vignes, canne)": [21, 26],
    "Légumineuses annuelles (protéagineux, légumineuses à grains)": [8, 15],
    "Autres (divers)": [28],
}
GROUPES_ANNUELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 24, 25]  # cultures annuelles pouvant accueillir un couvert


def tables_glossaire(codes_der: pd.DataFrame, glossaire: pd.DataFrame) -> dict[str, np.ndarray]:
    """Tables de correspondance identifiant de dérobée -> attributs du glossaire."""
    g = glossaire.set_index("code_culture")
    n = int(codes_der.ID.max()) + 1
    t = {k: np.zeros(n, np.int16) for k in ["LEGUMINEUSE", "OK CIPAN", "OK CIE", "BIOMASSE 0-1", "BIOMASSE 1-4"]}
    t["valide"] = np.zeros(n, bool)
    for i, code in zip(codes_der.ID, codes_der.CODE_DEROBEE):
        t["valide"][i] = code != "CSO"   # « culture dérobée sans objet » = pas de couvert
        if code in g.index:
            for k in list(t)[:-1]:
                t[k][i] = int(g.at[code, k])
    return t


def typologie_couverts(regions, groupes_annee, d1, d2, t, ha) -> dict[str, np.ndarray]:
    """Surfaces par région (index = identifiant de région) pour chaque indicateur de l'ancien script."""
    nreg = len(REGION_ID) + 1
    somme = lambda m: np.bincount(regions[m], minlength=nreg) * ha  # noqa: E731
    m1 = t["valide"][d1] & (d1 > 0)
    m2 = t["valide"][d2] & (d2 > 0) & m1
    annuel = np.isin(groupes_annee, GROUPES_ANNUELS)
    cultive = groupes_annee > 0
    leg = (t["LEGUMINEUSE"][d1] + t["LEGUMINEUSE"][d2]) > 0
    cipan = (t["OK CIPAN"][d1] + t["OK CIPAN"][d2]) == 2
    recherche = m2 & ~cipan
    r_leg = recherche & leg
    r_cie = recherche & ~leg & ((t["OK CIE"][d1] + t["OK CIE"][d2]) == 2)
    b1 = m1 & ((t["BIOMASSE 0-1"][d1] + t["BIOMASSE 0-1"][d2]) >= 1)
    b2 = m1 & ((t["BIOMASSE 1-4"][d1] + t["BIOMASSE 1-4"][d2]) >= 5)
    res = {
        "Surface totale": somme(cultive),
        "Total cultures annuelles": somme(annuel),
    }
    for nom, gs in TYPES_CULTURE_PRINCIPALE.items():
        res[nom] = somme(np.isin(groupes_annee, gs))
    res |= {
        "Total couvert": somme(m1),
        "Total couvert sur cultures annuelles": somme(m1 & annuel),
        "Total couvert diversifié (2 espèces)": somme(m2),
        "Total CIPAN (2 espèces pièges à nitrates)": somme(m2 & cipan),
        "Total couvert recherché": somme(recherche),
        "Total couvert recherché avec légumineuse": somme(r_leg),
        "Total couvert recherché CIE": somme(r_cie),
        "Total couvert avec légumineuse": somme(m1 & leg),
        "Total couvert à forte biomasse1": somme(b1),
        "Total couvert à faible biomasse1": somme(m1 & ~b1),
        "Total couvert à forte biomasse1 AVEC légumineuse": somme(b1 & leg),
        "Total couvert à forte biomasse1 SANS légumineuse": somme(b1 & ~leg),
        "Total couvert à faible biomasse1 AVEC légumineuse": somme(m1 & ~b1 & leg),
        "Total couvert à faible biomasse1 SANS légumineuse": somme(m1 & ~b1 & ~leg),
        "Total couvert à forte biomasse2": somme(b2),
        "Total couvert à faible biomasse2": somme(m1 & ~b2),
        "Total couvert à forte biomasse2 AVEC légumineuse": somme(b2 & leg),
        "Total couvert à forte biomasse2 SANS légumineuse": somme(b2 & ~leg),
        "Total couvert à faible biomasse2 AVEC légumineuse": somme(m1 & ~b2 & leg),
        "Total couvert à faible biomasse2 SANS légumineuse": somme(m1 & ~b2 & ~leg),
    }
    return res


def libelles_derobees(codes_der: pd.DataFrame) -> dict[int, str]:
    lib = {}
    for f, col_code, col_lib in [("REF_CULTURES_2025.csv", "CODE", "LIBELLE_CULTURE"),
                                 ("REF_CULTURES_DEROBEES_2025.csv", "CODE_CULTURE_DEROBEE", "LIBELLE_CULTURE_DEROBEE")]:
        if (DATA_DIR / f).exists():
            ref = pd.read_csv(DATA_DIR / f, sep=";", dtype=str).drop_duplicates(col_code, keep="last")
            lib.update(zip(ref[col_code], ref[col_lib]))
    return {int(i): f"{c} {lib.get(c, '')}".strip() for i, c in zip(codes_der.ID, codes_der.CODE_DEROBEE)}


def compter(regions: np.ndarray, colonnes: np.ndarray) -> pd.DataFrame:
    """Compte les pixels par (région, séquence de valeurs)."""
    df = pd.DataFrame(colonnes, columns=[f"v{i}" for i in range(colonnes.shape[1])])
    df["region"] = regions
    return df.groupby(list(df.columns[::-1]), sort=False).size().rename("n").reset_index()


def top_par_region(df: pd.DataFrame, top: int) -> pd.DataFrame:
    df = df.sort_values(["region", "surface_ha"], ascending=[True, False])
    df["part_region_%"] = 100 * df.surface_ha / df.groupby("region").surface_ha.transform("sum")
    return df.groupby("region").head(top).reset_index(drop=True)


def ajouter_france(df: pd.DataFrame, cles: list[str]) -> pd.DataFrame:
    fr = df.groupby(cles, as_index=False)["surface_ha"].sum()
    fr["region"] = "France métropolitaine"
    return pd.concat([df, fr], ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grille", type=Path, default=SORTIE_DIR, help="dossier produit par rpg_grille.py")
    p.add_argument("--res", type=int, default=100)
    p.add_argument("--annees", default=None, help="ex. 2016-2025 (défaut : toutes celles de la grille)")
    p.add_argument("--niveau", choices=["groupe", "culture"], default="groupe")
    p.add_argument("--k", type=int, default=3, help="longueur des enchaînements étudiés (années)")
    p.add_argument("--top", type=int, default=20, help="nombre de séquences gardées par région")
    p.add_argument("--garder-permanentes", action="store_true",
                   help="garder les séquences 100 %% prairies permanentes, vignes, vergers...")
    p.add_argument("--sortie", type=Path, default=RESULTATS_DIR)
    args = p.parse_args()

    dispo = sorted(int(m.group(1)) for f in args.grille.glob(f"rpg_{args.res}m_*.tif")
                   if (m := re.search(r"_(\d{4})\.tif$", f.name)))
    if args.annees:
        a, b = map(int, args.annees.split("-"))
        annees = [x for x in dispo if a <= x <= b]
    else:
        annees = dispo
    if len(annees) < 2:
        raise SystemExit(f"Il faut au moins 2 années dans {args.grille} (trouvées : {dispo})")
    trous = sorted(set(range(annees[0], annees[-1] + 1)) - set(annees))
    if trous:
        print(f"Attention : années manquantes {trous}, les transitions sautent ces années.")

    codes = pd.read_csv(args.grille / "codes.csv", dtype={"CODE_CULTU": str, "CODE_GROUP": "Int64"})
    libelles = charger_libelles(args.niveau, codes)
    lib = lambda v: "—" if v == 0 else libelles.get(int(v), str(v))  # noqa: E731
    ha = args.res ** 2 / 10_000
    args.sortie.mkdir(parents=True, exist_ok=True)

    print(f"Chargement de la grille ({annees[0]}-{annees[-1]}, niveau {args.niveau})...")
    idx, regions, ids, groupes = charger_pile(args.grille, args.res, annees, codes)
    valeurs = groupes if args.niveau == "groupe" else ids.astype(np.int16)
    print(f"{regions.size:,} pixels agricoles (≈ {regions.size * ha:,.0f} ha)")

    # 0) Contrôle : surface par valeur et par année
    verif = []
    for j, annee in enumerate(annees):
        c = compter(regions, valeurs[:, [j]])
        c["annee"] = annee
        verif.append(c)
    verif = pd.concat(verif)
    verif = verif[verif.v0 > 0].assign(surface_ha=lambda d: d.n * ha)
    verif["culture"] = verif.v0.map(lib)
    verif["region"] = verif.region.map(NOM_REGION)
    verif = ajouter_france(verif[["region", "annee", "culture", "surface_ha"]], ["annee", "culture"])
    verif.pivot_table(index=["region", "culture"], columns="annee", values="surface_ha", aggfunc="sum", fill_value=0) \
        .round(0).to_csv(args.sortie / "verification_surfaces.csv")

    # 1) Transitions année N -> N+1
    trans = []
    for j in range(len(annees) - 1):
        c = compter(regions, valeurs[:, j:j + 2])
        c = c[(c.v0 > 0) & (c.v1 > 0)]
        c["annees"] = f"{annees[j]}-{annees[j + 1]}"
        trans.append(c)
    trans = pd.concat(trans)
    trans = trans.assign(surface_ha=trans.n * ha, de=trans.v0.map(lib), vers=trans.v1.map(lib),
                         region=trans.region.map(NOM_REGION))
    trans = ajouter_france(trans[["region", "annees", "de", "vers", "surface_ha"]], ["annees", "de", "vers"])
    trans.sort_values(["region", "annees", "surface_ha"], ascending=[True, True, False]) \
        .to_csv(args.sortie / "transitions_par_region.csv", index=False)
    # Matrice moyenne toutes années confondues (ha/an), France
    moy = trans[trans.region == "France métropolitaine"].groupby(["de", "vers"]).surface_ha.sum() / (len(annees) - 1)
    moy.unstack(fill_value=0).round(0).to_csv(args.sortie / "matrice_transitions_moyenne_france.csv")

    # 2) Enchaînements sur k années consécutives (fenêtres glissantes)
    k = min(args.k, len(annees))
    seqs = []
    for j in range(len(annees) - k + 1):
        c = compter(regions, valeurs[:, j:j + k])
        cols = [f"v{i}" for i in range(k)]
        c = c[(c[cols] > 0).all(axis=1)]
        seqs.append(c)
    seqs = pd.concat(seqs).groupby(["region"] + [f"v{i}" for i in range(k)], as_index=False).n.sum()
    nb_fenetres = len(annees) - k + 1
    cols = [f"v{i}" for i in range(k)]
    if not args.garder_permanentes and args.niveau == "groupe":
        seqs = seqs[~seqs[cols].isin(GROUPES_PERMANENTS).all(axis=1)]
    seqs["sequence"] = seqs[cols].apply(lambda r: " → ".join(lib(v) for v in r), axis=1)
    seqs["surface_ha"] = seqs.n * ha / nb_fenetres  # surface moyenne par fenêtre de k ans
    seqs["region"] = seqs.region.map(NOM_REGION)
    seqs = ajouter_france(seqs[["region", "sequence", "surface_ha"]], ["sequence"])
    top_par_region(seqs, args.top).round(1).to_csv(args.sortie / f"sequences_{k}ans_par_region.csv", index=False)

    # 3) Séquences complètes sur toute la période (pixels présents toutes les années)
    complet = (valeurs > 0).all(axis=1)
    c = compter(regions[complet], valeurs[complet])
    cols = [f"v{i}" for i in range(len(annees))]
    if not args.garder_permanentes and args.niveau == "groupe":
        c = c[~c[cols].isin(GROUPES_PERMANENTS).all(axis=1)]
    c["sequence"] = c[cols].apply(lambda r: " → ".join(lib(v) for v in r), axis=1)
    c["surface_ha"] = c.n * ha
    c["region"] = c.region.map(NOM_REGION)
    c = ajouter_france(c[["region", "sequence", "surface_ha"]], ["sequence"])
    top_par_region(c, args.top).round(1).to_csv(args.sortie / "sequences_completes_par_region.csv", index=False)

    # 4) Indicateurs par région (pixels présents toutes les années)
    v = valeurs[complet]
    tri = np.sort(v, axis=1)
    nb_distincts = 1 + (np.diff(tri, axis=1) != 0).sum(axis=1)
    permanent = np.isin(v, list(GROUPES_PERMANENTS)).all(axis=1) if args.niveau == "groupe" else np.zeros(len(v), bool)
    ind = pd.DataFrame({"region": regions[complet], "nb_distincts": nb_distincts,
                        "permanent": permanent, "monoculture": (nb_distincts == 1) & ~permanent})
    def indicateurs(ind: pd.DataFrame, regions_px: np.ndarray) -> pd.DataFrame:
        ind_r = ind.groupby("region").agg(
            surface_toutes_annees_ha=("nb_distincts", "size"),
            part_permanente_pct=("permanent", "mean"),
            part_monoculture_hors_permanentes_pct=("monoculture", "mean"),
        )
        ind_r["nb_moyen_cultures_distinctes_terres_rotation"] = ind[~ind.permanent].groupby("region").nb_distincts.mean()
        ind_r["surface_au_moins_une_annee_ha"] = pd.Series(regions_px).value_counts()
        ind_r[["surface_toutes_annees_ha", "surface_au_moins_une_annee_ha"]] *= ha
        ind_r[["part_permanente_pct", "part_monoculture_hors_permanentes_pct"]] *= 100
        return ind_r

    ind_r = indicateurs(ind, regions)
    ind_r.index = ind_r.index.map(NOM_REGION)
    # France entière : calculée sur tous les pixels (et non en additionnant les régions)
    ind_fr = indicateurs(ind.assign(region=0), np.zeros(1, np.uint8).repeat(regions.size))
    ind_fr.index = ["France métropolitaine"]
    pd.concat([ind_r, ind_fr]).round(2).to_csv(args.sortie / "indicateurs_par_region.csv")

    # 5) Cultures dérobées (si la grille les contient)
    def lire_derobees(annee):
        """(d1, d2) aux pixels agricoles, ou None si le millésime n'a pas de cultures dérobées."""
        chemins = [args.grille / f"derobee{i}_{args.res}m_{annee}.tif" for i in (1, 2)]
        if not all(c.exists() for c in chemins):
            return None
        d = []
        for c in chemins:
            with rasterio.open(c) as src:
                d.append(src.read(1).ravel()[idx])
        return tuple(d) if d[0].any() else None

    codes_der = None
    if (args.grille / "codes_derobees.csv").exists():
        codes_der = pd.read_csv(args.grille / "codes_derobees.csv", dtype={"CODE_DEROBEE": str})
        lib_der = libelles_derobees(codes_der)
        glossaire = pd.read_csv(DATA_DIR / "glossaire_couverts.csv", sep=";", dtype={"code_culture": str})
        tg = tables_glossaire(codes_der, glossaire)
        nom_der = {int(i): glossaire.set_index("code_culture").libelle.get(c, lib_der.get(int(i), c))
                   for i, c in zip(codes_der.ID, codes_der.CODE_DEROBEE)}
        par_culture, especes, typo, couples = [], [], [], []
        for j, annee in enumerate(annees):
            der = lire_derobees(annee)
            if der is None:
                continue  # millésime sans cultures dérobées
            d1, d2 = der
            # Typologie de l'ancien script, par région
            for nom, s in typologie_couverts(regions, groupes[:, j], d1, d2, tg, ha).items():
                typo.append(pd.DataFrame({"region": np.arange(s.size), "annee": annee,
                                          "indicateur": nom, "surface_ha": s}))
            # Couples d'espèces (ordre alphabétique, comme l'ancien script)
            m = tg["valide"][d1] & (d1 > 0)
            a, b = d1[m].astype(np.int32), np.where(tg["valide"][d2[m]], d2[m], 0).astype(np.int32)
            n_der = len(tg["valide"])
            cle = (regions[m].astype(np.int64) * n_der + a) * n_der + b
            u, n = np.unique(cle, return_counts=True)
            couples.append(pd.DataFrame({"region": u // n_der ** 2, "d1": u // n_der % n_der, "d2": u % n_der,
                                         "n": n, "annee": annee}))
            cult = valeurs[:, j]
            deux = m & tg["valide"][d2] & (d2 > 0)
            df = pd.DataFrame({"region": regions, "culture": cult, "couvert": m, "deux": deux})
            df = df[df.culture > 0]
            g = df.groupby(["region", "culture"]).agg(surface=("couvert", "size"),
                                                      avec_couvert=("couvert", "sum"),
                                                      avec_2_couverts=("deux", "sum")).reset_index()
            g["annee"] = annee
            par_culture.append(g)
            for d in (d1, d2):
                e = pd.DataFrame({"region": regions, "derobee": d})
                e = e[(e.derobee > 0) & tg["valide"][d]].value_counts().rename("n").reset_index()
                e["annee"] = annee
                especes.append(e)
        if par_culture:
            pc = pd.concat(par_culture)
            pc["culture"] = pc.culture.map(lib)
            pc["region"] = pc.region.map(NOM_REGION)
            cles = ["region", "annee", "culture"]
            pc = pc.groupby(cles, as_index=False)[["surface", "avec_couvert", "avec_2_couverts"]].sum()
            tout = pc.groupby(["region", "annee"], as_index=False)[["surface", "avec_couvert", "avec_2_couverts"]].sum()
            tout["culture"] = "Toutes cultures"
            pc = pd.concat([pc, tout])
            fr = pc.groupby(["annee", "culture"], as_index=False)[["surface", "avec_couvert", "avec_2_couverts"]].sum()
            fr["region"] = "France métropolitaine"
            pc = pd.concat([pc, fr])
            pc[["surface", "avec_couvert", "avec_2_couverts"]] *= ha
            pc["part_avec_couvert_%"] = 100 * pc.avec_couvert / pc.surface
            pc = pc.rename(columns={"surface": "surface_ha", "avec_couvert": "avec_couvert_ha",
                                    "avec_2_couverts": "avec_2_couverts_ha"})
            pc.sort_values(["region", "annee", "surface_ha"], ascending=[True, True, False]).round(1) \
                .to_csv(args.sortie / "couverts_par_culture.csv", index=False)

            es = pd.concat(especes).groupby(["region", "annee", "derobee"], as_index=False).n.sum()
            es["surface_ha"] = es.n * ha
            es["derobee"] = es.derobee.map(lib_der)
            es["region"] = es.region.map(NOM_REGION)
            es = ajouter_france(es[["region", "annee", "derobee", "surface_ha"]], ["annee", "derobee"])
            es.sort_values(["region", "annee", "surface_ha"], ascending=[True, True, False]).round(1) \
                .to_csv(args.sortie / "derobees_par_region.csv", index=False)
            # Typologie des couverts (ancien script) : indicateurs en lignes, années en colonnes
            ty = pd.concat(typo)
            ty = ty[ty.region > 0].assign(region=lambda d: d.region.map(NOM_REGION))
            ty = ajouter_france(ty, ["annee", "indicateur"])
            ordre = {n: i for i, n in enumerate(dict.fromkeys(ty.indicateur))}
            tab = ty.pivot_table(index=["region", "indicateur"], columns="annee", values="surface_ha", aggfunc="sum")
            tab = tab.sort_index(key=lambda c: c.map(ordre) if c.name == "indicateur" else c)
            tab.round(0).to_csv(args.sortie / "couverts_typologie_par_region.csv")

            # 40 couples d'espèces les plus étendus, par région et par année
            cp = pd.concat(couples)
            noms = lambda r: " + ".join(sorted(nom_der[int(x)] for x in (r.d1, r.d2) if x > 0))  # noqa: E731
            cles_cp = cp[["d1", "d2"]].drop_duplicates()
            cles_cp["couple"] = cles_cp.apply(noms, axis=1)
            cp = cp.merge(cles_cp, on=["d1", "d2"])
            cp["nb_especes"] = 1 + (cp.d2 > 0)
            cp["region"] = cp.region.map(NOM_REGION)
            cp["surface_ha"] = cp.n * ha
            cp = cp.groupby(["region", "annee", "couple", "nb_especes"], as_index=False).surface_ha.sum()
            cp = ajouter_france(cp, ["annee", "couple", "nb_especes"])
            cp = cp.sort_values(["region", "annee", "surface_ha"], ascending=[True, True, False])
            cp.groupby(["region", "annee"]).head(40).round(1) \
                .to_csv(args.sortie / "couverts_couples_par_region.csv", index=False)
            annees_der = sorted(pc.annee.unique())
            print(f"Cultures dérobées analysées pour {', '.join(map(str, annees_der))}")

    # 6) Familles de rotation sur toute la période (ordre des cultures ignoré)
    min_annees = max(2, (len(annees) + 1) // 2)
    pdt_ids = codes.loc[codes.CODE_CULTU.isin(CODES_POMME_DE_TERRE), "ID"].to_numpy()
    famille, lib_fam = familles_rotation(groupes, min_annees, np.isin(ids, pdt_ids))
    cle = regions.astype(np.int64) * 4096 + famille
    u, n = np.unique(cle[famille > 0], return_counts=True)
    fa = pd.DataFrame({"region": (u // 4096).astype(int), "code": (u % 4096).astype(int), "surface_ha": n * ha})
    fa["famille"] = fa.code.map(lib_fam)
    fa["type"] = np.where(fa.code >= CODE_COMBINAISON, "grandes cultures", "règle")
    fa["region"] = fa.region.map(NOM_REGION)
    fa = ajouter_france(fa[["region", "famille", "type", "surface_ha"]], ["famille", "type"])
    fa["part_region_%"] = 100 * fa.surface_ha / fa.groupby("region").surface_ha.transform("sum")
    fa.sort_values(["region", "surface_ha"], ascending=[True, False]).round(2) \
        .to_csv(args.sortie / "familles_rotation_par_region.csv", index=False)
    print(f"Familles de rotation : pixels observés au moins {min_annees} ans sur {len(annees)}")

    # Exemples : enchaînements sur k ans les plus fréquents dans chaque famille
    ex = []
    for j in range(len(annees) - k + 1):
        fen = valeurs[:, j:j + k]
        ok = (famille > 0) & (fen > 0).all(axis=1)
        c = compter(famille[ok], fen[ok])
        ex.append(c)
    ex = pd.concat(ex).groupby(["region"] + [f"v{i}" for i in range(k)], as_index=False).n.sum()
    ex = ex.rename(columns={"region": "code"})
    ex["famille"] = ex.code.map(lib_fam)
    ex["sequence"] = ex[[f"v{i}" for i in range(k)]].apply(lambda r: " → ".join(lib(v) for v in r), axis=1)
    ex["surface_ha"] = ex.n * ha / nb_fenetres
    ex["part_famille_%"] = 100 * ex.surface_ha / ex.groupby("famille").surface_ha.transform("sum")
    ex.sort_values(["famille", "surface_ha"], ascending=[True, False]).groupby("famille").head(5) \
        [["famille", "sequence", "surface_ha", "part_famille_%"]].round(1) \
        .to_csv(args.sortie / f"familles_exemples_{k}ans_france.csv", index=False)

    # 7) Intercultures possibles entre deux années consécutives (dates de semis et de récolte)
    calendrier = pd.read_csv(DATA_DIR / "calendrier_cultures.csv", sep=";", dtype={"code": str})
    mat = matrice_interculture(codes, calendrier)
    inter = []
    for j in range(len(annees) - 1):
        a, b = ids[:, j], ids[:, j + 1]
        ok = (a > 0) & (b > 0)
        cat = mat[a[ok], b[ok]].astype(np.int64)
        cle = ((regions[ok].astype(np.int64) * 32 + groupes[ok, j]) * 32 + groupes[ok, j + 1]) * 8 + cat
        n = np.bincount(cle, minlength=(len(REGION_ID) + 1) * 32 * 32 * 8)
        der = lire_derobees(annees[j]) if codes_der is not None else None
        if der is not None:
            couvert = tg["valide"][der[0][ok]] & (der[0][ok] > 0)
            nc = np.bincount(cle, weights=couvert, minlength=n.size)
        else:
            nc = np.full(n.size, np.nan)
        nz = np.flatnonzero(n)
        inter.append(pd.DataFrame({"cle": nz, "n": n[nz], "nc": nc[nz], "annees": f"{annees[j]}-{annees[j + 1]}"}))
    it = pd.concat(inter)
    it["categorie"] = (it.cle % 8).map(lambda c: CATEGORIES_INTERCULTURE[c - 1])
    lib_g = charger_libelles("groupe", codes)
    lib_g_ = lambda g: lib_g.get(int(g), str(g))  # noqa: E731
    it["vers"] = (it.cle // 8 % 32).map(lib_g_)
    it["de"] = (it.cle // 256 % 32).map(lib_g_)
    it["region"] = (it.cle // 8192).map(NOM_REGION)
    it["surface_ha"] = it.n * ha
    it["couvert_declare_ha"] = it.nc * ha
    it = it[["region", "annees", "de", "vers", "categorie", "surface_ha", "couvert_declare_ha"]]
    fr = it.groupby(["annees", "de", "vers", "categorie"], as_index=False, dropna=False) \
        .agg(surface_ha=("surface_ha", "sum"), couvert_declare_ha=("couvert_declare_ha", lambda x: x.sum(min_count=1)))
    fr["region"] = "France métropolitaine"
    it = pd.concat([it, fr], ignore_index=True)
    it.sort_values(["region", "annees", "surface_ha"], ascending=[True, True, False]).round(1) \
        .to_csv(args.sortie / "intercultures_par_region.csv", index=False)

    # 7 bis) Même calcul au niveau des cultures détaillées : chaque code qui a sa ligne dans le
    # calendrier est une culture à part (orge d'hiver / de printemps...) ; les autres codes restent
    # regroupés par groupe de cultures.
    detail = calendrier[~calendrier.code.str.startswith("groupe:")]
    noms = sorted(set(lib_g.values())) + sorted(detail.libelle.unique())
    idx_nom = {n: i for i, n in enumerate(noms)}
    lib_code = dict(zip(detail.code, detail.libelle))
    lut_c = np.zeros(int(codes.ID.max()) + 1, np.int64)
    for i, code, g in zip(codes.ID, codes.CODE_CULTU, codes.CODE_GROUP):
        nom = lib_code.get(code) or (lib_g.get(int(g)) if pd.notna(g) else None)
        lut_c[i] = idx_nom.get(nom, 0) if nom else 0
    groupe_de_nom = {lib_g.get(int(g)): lib_g.get(int(g)) for g in codes.CODE_GROUP.dropna().unique()}
    for code, nom in lib_code.items():
        g = codes.loc[codes.CODE_CULTU == code, "CODE_GROUP"].dropna()
        groupe_de_nom[nom] = lib_g.get(int(g.iloc[0])) if len(g) else None
    nn = len(noms)
    inter = []
    for j in range(len(annees) - 1):
        a, b = ids[:, j], ids[:, j + 1]
        ok = (a > 0) & (b > 0)
        cat = mat[a[ok], b[ok]].astype(np.int64)
        cle = ((regions[ok].astype(np.int64) * nn + lut_c[a[ok]]) * nn + lut_c[b[ok]]) * 8 + cat
        n = np.bincount(cle)
        der = lire_derobees(annees[j]) if codes_der is not None else None
        if der is not None:
            couvert = tg["valide"][der[0][ok]] & (der[0][ok] > 0)
            nc = np.bincount(cle, weights=couvert, minlength=n.size)
        else:
            nc = np.full(n.size, np.nan)
        nz = np.flatnonzero(n)
        inter.append(pd.DataFrame({"cle": nz, "n": n[nz], "nc": nc[nz], "annees": f"{annees[j]}-{annees[j + 1]}"}))
    ic = pd.concat(inter)
    ic["categorie"] = (ic.cle % 8).map(lambda c: CATEGORIES_INTERCULTURE[c - 1])
    ic["vers"] = (ic.cle // 8 % nn).map(lambda i: noms[i])
    ic["de"] = (ic.cle // 8 // nn % nn).map(lambda i: noms[i])
    ic["region"] = (ic.cle // 8 // nn // nn).map(NOM_REGION)
    ic["groupe_de"], ic["groupe_vers"] = ic.de.map(groupe_de_nom), ic.vers.map(groupe_de_nom)
    ic["surface_ha"], ic["couvert_declare_ha"] = ic.n * ha, ic.nc * ha
    cols = ["annees", "de", "vers", "groupe_de", "groupe_vers", "categorie"]
    ic = ic[["region"] + cols + ["surface_ha", "couvert_declare_ha"]]
    fr = ic.groupby(cols, as_index=False, dropna=False) \
        .agg(surface_ha=("surface_ha", "sum"), couvert_declare_ha=("couvert_declare_ha", lambda x: x.sum(min_count=1)))
    fr["region"] = "France métropolitaine"
    ic = pd.concat([ic, fr], ignore_index=True)
    ic.sort_values(["region", "annees", "surface_ha"], ascending=[True, True, False]).round(1) \
        .to_csv(args.sortie / "intercultures_par_culture.csv", index=False)

    print(f"Résultats écrits dans {args.sortie}/")
    print(top_par_region(seqs, 5).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
