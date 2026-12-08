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


def charger_pile(dossier: Path, res: int, annees: list[int], niveau: str, codes: pd.DataFrame):
    """Renvoie (idx, regions, valeurs[n_pixels, n_annees]) pour les pixels agricoles."""
    with rasterio.open(dossier / f"region_{res}m.tif") as src:
        regions = src.read(1)
    masque = regions > 0
    idx = np.flatnonzero(masque)
    regions = regions.ravel()[idx]

    # Table de conversion identifiant culture -> valeur analysée (groupe ou culture)
    n_max = int(codes.ID.max()) + 1
    conv = np.zeros(n_max, dtype=np.int16)
    if niveau == "groupe":
        conv[codes.ID.to_numpy()] = codes.CODE_GROUP.fillna(0).astype(int).to_numpy()
    else:
        conv[codes.ID.to_numpy()] = codes.ID.to_numpy()

    valeurs = np.zeros((idx.size, len(annees)), dtype=np.int16)
    for j, annee in enumerate(annees):
        with rasterio.open(dossier / f"rpg_{res}m_{annee}.tif") as src:
            valeurs[:, j] = conv[src.read(1).ravel()[idx]]
    return idx, regions, valeurs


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
    idx, regions, valeurs = charger_pile(args.grille, args.res, annees, args.niveau, codes)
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
    tot = pd.Series(regions, name="x").value_counts()
    ind_r = ind.groupby("region").agg(
        surface_toutes_annees_ha=("nb_distincts", "size"),
        part_permanente_pct=("permanent", "mean"),
        part_monoculture_hors_permanentes_pct=("monoculture", "mean"),
    )
    ind_r["nb_moyen_cultures_distinctes_terres_rotation"] = ind[~ind.permanent].groupby("region").nb_distincts.mean()
    ind_r["surface_au_moins_une_annee_ha"] = tot
    ind_r[["surface_toutes_annees_ha", "surface_au_moins_une_annee_ha"]] *= ha
    ind_r[["part_permanente_pct", "part_monoculture_hors_permanentes_pct"]] *= 100
    ind_r.index = ind_r.index.map(NOM_REGION)
    ind_r.round(2).to_csv(args.sortie / "indicateurs_par_region.csv")

    # 5) Cultures dérobées (si la grille les contient)
    if (args.grille / "codes_derobees.csv").exists():
        codes_der = pd.read_csv(args.grille / "codes_derobees.csv", dtype={"CODE_DEROBEE": str})
        lib_der = libelles_derobees(codes_der)
        par_culture, especes = [], []
        for j, annee in enumerate(annees):
            chemins = [args.grille / f"derobee{i}_{args.res}m_{annee}.tif" for i in (1, 2)]
            if not all(c.exists() for c in chemins):
                continue
            d1, d2 = [], []
            for c, d in zip(chemins, (d1, d2)):
                with rasterio.open(c) as src:
                    d.append(src.read(1).ravel()[idx])
            d1, d2 = d1[0], d2[0]
            if not d1.any():
                continue  # millésime sans cultures dérobées
            cult = valeurs[:, j]
            df = pd.DataFrame({"region": regions, "culture": cult, "couvert": d1 > 0, "deux": d2 > 0})
            df = df[df.culture > 0]
            g = df.groupby(["region", "culture"]).agg(surface=("couvert", "size"),
                                                      avec_couvert=("couvert", "sum"),
                                                      avec_2_couverts=("deux", "sum")).reset_index()
            g["annee"] = annee
            par_culture.append(g)
            for d in (d1, d2):
                e = pd.DataFrame({"region": regions, "derobee": d})
                e = e[e.derobee > 0].value_counts().rename("n").reset_index()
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
            annees_der = sorted(pc.annee.unique())
            print(f"Cultures dérobées analysées pour {annees_der[0]}-{annees_der[-1]}")

    print(f"Résultats écrits dans {args.sortie}/")
    print(top_par_region(seqs, 5).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
