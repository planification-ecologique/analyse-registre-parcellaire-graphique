#!/usr/bin/env python3
"""
Construit une grille de points (un "raster") de la culture principale et des
cultures dérobées du RPG, année par année, sur la France métropolitaine.

Pourquoi une grille ? Les ID_PARCEL ne sont pas stables d'une année à l'autre
et les parcelles sont redécoupées : au lieu d'apparier des parcelles, on relève
la culture déclarée à des emplacements fixes (centre de chaque pixel), ce qui
permet de suivre des séquences de cultures sur autant d'années que voulu.

Pour chaque année et chaque région :
  1. télécharge l'archive régionale depuis data.geopf.fr (IGN),
  2. n'extrait que la couche des parcelles,
  3. "brûle" le code culture et les cultures dérobées (CULTURE_D1, CULTURE_D2)
     de chaque parcelle dans la grille nationale,
  4. supprime l'archive et les fichiers extraits.

Sorties (dans data/grille/) :
  - rpg_<res>m_<année>.tif       : identifiant de culture principale par pixel (0 = pas de parcelle)
  - derobee1_<res>m_<année>.tif  : identifiant de la 1re culture dérobée (0 = aucune)
  - derobee2_<res>m_<année>.tif  : identifiant de la 2e culture dérobée (0 = aucune)
  - region_<res>m.tif            : numéro de région par pixel (voir REGIONS)
  - codes.csv                    : identifiant -> CODE_CULTU -> CODE_GROUP (culture principale)
  - codes_derobees.csv           : identifiant -> code de culture dérobée
  - avancement.json         : couples (année, région) déjà traités (reprise possible)

Exemples :
  python rpg_grille.py --annees 2016-2025                 # France entière
  python rpg_grille.py --annees 2016-2025 --regions R24   # une région
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import requests
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import Window

CATALOGUE_URL = "https://data.geopf.fr/telechargement/resource/RPG"

REGIONS = {
    "R11": "Île-de-France",
    "R24": "Centre-Val de Loire",
    "R27": "Bourgogne-Franche-Comté",
    "R28": "Normandie",
    "R32": "Hauts-de-France",
    "R44": "Grand Est",
    "R52": "Pays de la Loire",
    "R53": "Bretagne",
    "R75": "Nouvelle-Aquitaine",
    "R76": "Occitanie",
    "R84": "Auvergne-Rhône-Alpes",
    "R93": "Provence-Alpes-Côte d'Azur",
    "R94": "Corse",
}
# Numéro de région stocké dans region_<res>m.tif (1..13, 0 = hors RPG)
REGION_ID = {code: i + 1 for i, code in enumerate(REGIONS)}

# Emprise de la France métropolitaine en Lambert-93 (EPSG:2154), arrondie
X_MIN, X_MAX = 90_000, 1_250_000
Y_MIN, Y_MAX = 6_040_000, 7_120_000
CRS = "EPSG:2154"

DATA_DIR = Path(__file__).parent / "data"
SORTIE_DIR = DATA_DIR / "grille"

# Taille des lots de parcelles lus en mémoire à la fois
TAILLE_LOT = 300_000


# --------------------------------------------------------------------------- #
# Catalogue IGN
# --------------------------------------------------------------------------- #
def get(session: requests.Session, url: str, **kwargs) -> requests.Response:
    """GET avec nouvelles tentatives (le service IGN limite le débit : erreur 429)."""
    kwargs.setdefault("timeout", 60)
    for essai in range(1, 7):
        try:
            r = session.get(url, **kwargs)
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
                return r
            attente = int(r.headers.get("Retry-After", 0) or 0) or 5 * 2 ** essai
        except requests.ConnectionError:
            attente = 5 * 2 ** essai
        print(f"    service IGN indisponible, nouvel essai dans {attente} s")
        time.sleep(attente)
    raise SystemExit(f"Le service IGN ne répond pas : {url}")


def lire_catalogue(session: requests.Session, cache: Path) -> list[str]:
    """Renvoie la liste des identifiants de ressources RPG du catalogue IGN (cache 7 jours)."""
    if cache.exists() and time.time() - cache.stat().st_mtime < 7 * 86400:
        return json.loads(cache.read_text())
    titres, page = [], 1
    while True:
        r = get(session, CATALOGUE_URL, params={"page": page})
        time.sleep(0.5)
        trouves = re.findall(r"<entry>.*?<title>([^<]+)</title>", r.text, flags=re.S)
        if not trouves:
            break
        titres.extend(trouves)
        nb_pages = re.search(r'gpf_dl:pagecount="(\d+)"', r.text)
        if nb_pages and page >= int(nb_pages.group(1)):
            break
        page += 1
    cache.write_text(json.dumps(titres))
    return titres


def choisir_ressource(titres: list[str], annee: int, region: str) -> str | None:
    """Trouve la ressource régionale d'une année (GeoPackage de préférence)."""
    motif = re.compile(rf"^RPG_.*_LAMB93_{region}[-_]{annee}")
    candidats = [t for t in titres if motif.match(t)]
    if not candidats:
        return None
    candidats.sort(key=lambda t: ("GPKG" not in t, t))
    return candidats[0]


def liens_telechargement(session: requests.Session, ressource: str) -> list[tuple[str, int]]:
    """Renvoie [(url, taille)] des morceaux de l'archive .7z d'une ressource."""
    r = get(session, f"{CATALOGUE_URL}/{ressource}")
    morceaux = {}
    for balise in re.findall(r"<link\b[^>]*>", r.text):
        url = re.search(r'href="([^"]+)"', balise)
        if url and "/download/" in url.group(1) and re.search(r"\.7z(\.\d+)?$", url.group(1)):
            taille = re.search(r'length="(\d+)"', balise)
            morceaux[url.group(1)] = int(taille.group(1)) if taille else 0
    return sorted(morceaux.items())


def telecharger(session: requests.Session, url: str, taille: int, dest: Path) -> None:
    for essai in range(1, 4):
        try:
            with get(session, url, stream=True, timeout=120) as r:
                with open(dest, "wb") as f:
                    for bloc in r.iter_content(chunk_size=8 * 1024 * 1024):
                        f.write(bloc)
            if taille and dest.stat().st_size != taille:
                raise IOError(f"taille {dest.stat().st_size} au lieu de {taille}")
            return
        except Exception as exc:  # noqa: BLE001 - on réessaie toute erreur réseau
            print(f"    échec du téléchargement ({exc}), essai {essai}/3")
            time.sleep(10 * essai)
    raise SystemExit(f"Impossible de télécharger {url}")


def extraire_parcelles(archive: Path, dest: Path) -> Path:
    """Extrait uniquement la couche des parcelles et renvoie son chemin."""
    exe = next((e for e in ("7zz", "7z", "7za") if shutil.which(e)), None)
    if exe is None:
        raise SystemExit("7-Zip est introuvable. Installez-le avec : brew install sevenzip")
    subprocess.run(
        [exe, "e", "-y", f"-o{dest}", str(archive),
         "*/PARCELLES_GRAPHIQUES.*", "*/RPG_Parcelles.gpkg", "-r"],
        check=True, stdout=subprocess.DEVNULL,
    )
    for nom in ("RPG_Parcelles.gpkg", "PARCELLES_GRAPHIQUES.gpkg", "PARCELLES_GRAPHIQUES.shp"):
        if (dest / nom).exists():
            return dest / nom
    raise SystemExit(f"Couche des parcelles introuvable dans {archive.name}")


# --------------------------------------------------------------------------- #
# Codes culture
# --------------------------------------------------------------------------- #
class Codes:
    """Correspondance stable code culture <-> identifiant entier (1..65535)."""

    def __init__(self, chemin: Path, colonne: str = "CODE_CULTU", avec_groupe: bool = True):
        self.chemin, self.colonne, self.avec_groupe = chemin, colonne, avec_groupe
        if chemin.exists():
            df = pd.read_csv(chemin, dtype={colonne: str, "CODE_GROUP": "Int64"})
            self.id_par_code = dict(zip(df[colonne], df.ID))
            self.groupe = dict(zip(df[colonne], df.CODE_GROUP)) if avec_groupe else {}
        else:
            self.id_par_code, self.groupe = {}, {}

    def ids(self, codes: pd.Series, groupes: pd.Series | None = None) -> np.ndarray:
        codes = codes.fillna("").astype(str).str.strip().str.upper()
        for code in codes.unique():
            if code and code not in self.id_par_code:
                self.id_par_code[code] = len(self.id_par_code) + 1
        if groupes is not None:
            g = pd.to_numeric(groupes, errors="coerce")
            for code, grp in pd.DataFrame({"c": codes, "g": g}).dropna().drop_duplicates("c").itertuples(index=False):
                if code:
                    self.groupe[code] = int(grp)  # le plus récent l'emporte
        return codes.map(self.id_par_code).fillna(0).astype(np.uint16).to_numpy()

    def enregistrer(self) -> None:
        df = pd.DataFrame(
            [(i, c, self.groupe.get(c)) for c, i in self.id_par_code.items()],
            columns=["ID", self.colonne, "CODE_GROUP"],
        ).sort_values("ID")
        if self.avec_groupe:
            df["CODE_GROUP"] = df["CODE_GROUP"].astype("Int64")
        else:
            df = df.drop(columns="CODE_GROUP")
        df.to_csv(self.chemin, index=False)


# --------------------------------------------------------------------------- #
# Grille
# --------------------------------------------------------------------------- #
class Grille:
    def __init__(self, res: int):
        self.res = res
        self.largeur = int(np.ceil((X_MAX - X_MIN) / res))
        self.hauteur = int(np.ceil((Y_MAX - Y_MIN) / res))
        self.transform = from_origin(X_MIN, Y_MAX, res, res)

    def profil(self, dtype: str) -> dict:
        return dict(
            driver="GTiff", width=self.largeur, height=self.hauteur, count=1,
            dtype=dtype, crs=CRS, transform=self.transform, nodata=0,
            compress="deflate", predictor=2, tiled=True, blockxsize=512, blockysize=512,
        )

    def charger(self, chemin: Path, dtype) -> np.ndarray:
        if chemin.exists():
            with rasterio.open(chemin) as src:
                return src.read(1)
        return np.zeros((self.hauteur, self.largeur), dtype=dtype)

    def enregistrer(self, chemin: Path, arr: np.ndarray) -> None:
        tmp = chemin.with_suffix(".tmp.tif")
        with rasterio.open(tmp, "w", **self.profil(arr.dtype.name)) as dst:
            dst.write(arr, 1)
        tmp.replace(chemin)

    def fenetre(self, bounds) -> Window:
        xmin, ymin, xmax, ymax = bounds
        c0 = max(int(np.floor((xmin - X_MIN) / self.res)), 0)
        c1 = min(int(np.ceil((xmax - X_MIN) / self.res)), self.largeur)
        r0 = max(int(np.floor((Y_MAX - ymax) / self.res)), 0)
        r1 = min(int(np.ceil((Y_MAX - ymin) / self.res)), self.hauteur)
        return Window(c0, r0, c1 - c0, r1 - r0)


def bruler_parcelles(chemin: Path, grille: Grille, codes: Codes, codes_der: Codes,
                     couches: dict[str, np.ndarray], regions: np.ndarray, region_id: int) -> tuple[int, bool]:
    """Écrit la culture principale et les cultures dérobées de chaque parcelle au centre
    des pixels qu'elle couvre. Renvoie (nombre de parcelles, présence de cultures dérobées)."""
    couche = next(
        (nom for nom, _ in pyogrio.list_layers(chemin) if "parcel" in nom.lower()),
        pyogrio.list_layers(chemin)[0][0],
    )
    info = pyogrio.read_info(chemin, layer=couche)
    champs = {f.upper(): f for f in info["fields"]}
    if "CODE_CULTU" not in champs:
        raise SystemExit(f"Pas de colonne CODE_CULTU dans {chemin} : {list(info['fields'])}")
    optionnels = [c for c in ("CODE_GROUP", "CULTURE_D1", "CULTURE_D2") if c in champs]
    colonnes = [champs[c] for c in ["CODE_CULTU"] + optionnels]

    fen = grille.fenetre(info["total_bounds"])
    r0, c0, h, w = int(fen.row_off), int(fen.col_off), int(fen.height), int(fen.width)
    transform_fen = rasterio.windows.transform(fen, grille.transform)

    # On place le numéro de chaque parcelle (1..n) sur la grille, puis on en déduit
    # ses attributs avec des tables de correspondance : un seul passage sur les géométries.
    n = info["features"]
    numero = np.zeros((h, w), dtype=np.int32)
    table = {nom: np.zeros(n + 1, dtype=np.uint16) for nom in couches}
    for debut in range(0, n, TAILLE_LOT):
        gdf = pyogrio.read_dataframe(
            chemin, layer=couche, columns=colonnes,
            skip_features=debut, max_features=TAILLE_LOT,
        )
        if gdf.crs is not None and gdf.crs.to_epsg() != 2154:
            gdf = gdf.to_crs(2154)
        num = np.arange(debut + 1, debut + len(gdf) + 1, dtype=np.int32)
        table["culture"][num] = codes.ids(gdf[champs["CODE_CULTU"]],
                                          gdf[champs["CODE_GROUP"]] if "CODE_GROUP" in champs else None)
        for i in (1, 2):
            if f"CULTURE_D{i}" in champs:
                table[f"derobee{i}"][num] = codes_der.ids(gdf[champs[f"CULTURE_D{i}"]])
        garder = (table["culture"][num] > 0) & gdf.geometry.notna().to_numpy()
        formes = zip(gdf.geometry.to_numpy()[garder], num[garder])
        # all_touched=False : un pixel prend la parcelle qui contient son centre
        rasterize(formes, out=numero, transform=transform_fen, all_touched=False)

    rempli = numero > 0
    for nom, arr in couches.items():
        arr[r0:r0 + h, c0:c0 + w][rempli] = table[nom][numero[rempli]]
    regions[r0:r0 + h, c0:c0 + w][rempli] = region_id
    return n, "CULTURE_D1" in champs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annees", default="2016-2025", help="ex. 2016-2025 ou 2016,2020,2025")
    p.add_argument("--regions", default=",".join(REGIONS), help="ex. R24,R53 (défaut : toutes)")
    p.add_argument("--res", type=int, default=100, help="pas de la grille en mètres (défaut 100 = 1 ha/pixel)")
    p.add_argument("--sortie", type=Path, default=SORTIE_DIR)
    p.add_argument("--tmp", type=Path, default=None, help="dossier temporaire pour les archives")
    args = p.parse_args()

    if "-" in args.annees:
        a, b = map(int, args.annees.split("-"))
        annees = list(range(a, b + 1))
    else:
        annees = [int(a) for a in args.annees.split(",")]
    regions = [r.strip().upper() for r in args.regions.split(",")]
    inconnues = set(regions) - set(REGIONS)
    if inconnues:
        raise SystemExit(f"Régions inconnues : {inconnues}. Choix : {list(REGIONS)}")

    args.sortie.mkdir(parents=True, exist_ok=True)
    grille = Grille(args.res)
    codes = Codes(args.sortie / "codes.csv")
    codes_der = Codes(args.sortie / "codes_derobees.csv", colonne="CODE_DEROBEE", avec_groupe=False)
    avancement_path = args.sortie / "avancement.json"
    avancement = json.loads(avancement_path.read_text()) if avancement_path.exists() else {}
    cle_res = f"{args.res}+derobees"  # les grilles sans cultures dérobées sont refaites
    fait = set(map(tuple, avancement.get(cle_res, [])))

    region_path = args.sortie / f"region_{args.res}m.tif"
    regions_arr = grille.charger(region_path, np.uint8)

    session = requests.Session()
    session.headers["User-Agent"] = "analyse-rpg/1.0"
    print("Lecture du catalogue IGN...")
    titres = lire_catalogue(session, args.sortie / "catalogue.json")

    for annee in annees:
        a_faire = [r for r in regions if (annee, r) not in fait]
        if not a_faire:
            print(f"{annee} : déjà traité")
            continue
        chemins = {
            "culture": args.sortie / f"rpg_{args.res}m_{annee}.tif",
            "derobee1": args.sortie / f"derobee1_{args.res}m_{annee}.tif",
            "derobee2": args.sortie / f"derobee2_{args.res}m_{annee}.tif",
        }
        couches = {nom: grille.charger(chemin, np.uint16) for nom, chemin in chemins.items()}

        for region in a_faire:
            ressource = choisir_ressource(titres, annee, region)
            if ressource is None:
                print(f"{annee} {region} : aucune donnée dans le catalogue, ignoré")
                continue
            morceaux = liens_telechargement(session, ressource)
            taille = sum(t for _, t in morceaux) / 1e9
            libre = shutil.disk_usage(args.tmp or tempfile.gettempdir()).free / 1e9
            if libre < 3 * taille + 1:
                raise SystemExit(f"Espace disque insuffisant : {libre:.1f} Go libres, ~{3 * taille + 1:.1f} Go nécessaires")
            print(f"{annee} {region} ({REGIONS[region]}) : {ressource}, {taille:.2f} Go")

            with tempfile.TemporaryDirectory(dir=args.tmp, prefix="rpg_") as tmp:
                tmp = Path(tmp)
                for url, t in morceaux:
                    telecharger(session, url, t, tmp / url.rsplit("/", 1)[-1])
                archive = tmp / morceaux[0][0].rsplit("/", 1)[-1]
                couche = extraire_parcelles(archive, tmp / "x")
                for f in tmp.glob("*.7z*"):
                    f.unlink()  # libère la place avant la lecture
                t0 = time.time()
                n, avec_der = bruler_parcelles(couche, grille, codes, codes_der, couches,
                                               regions_arr, REGION_ID[region])
                print(f"    {n} parcelles placées sur la grille en {time.time() - t0:.0f} s"
                      + ("" if avec_der else " (pas de cultures dérobées dans ce millésime)"))

            # Enregistrement après chaque région : on peut interrompre et reprendre
            for nom, chemin in chemins.items():
                grille.enregistrer(chemin, couches[nom])
            grille.enregistrer(region_path, regions_arr)
            codes.enregistrer()
            codes_der.enregistrer()
            fait.add((annee, region))
            avancement[cle_res] = sorted(fait)
            avancement_path.write_text(json.dumps(avancement, indent=1))

        del couches

    print("Terminé.")


if __name__ == "__main__":
    sys.exit(main())
