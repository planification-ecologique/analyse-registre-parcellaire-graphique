# Analyse du Registre Parcellaire Graphique (RPG)

Ensemble de fonctions utilitaires Python et de notebooks Jupyter pour analyser l'évolution des rotations de cultures et des couverts en France à partir du RPG (Registre Parcellaire Graphique).

## Objectifs
- Extraire et comparer des millésimes du RPG (ex. 2023 vs 2024)
- Étudier l'évolution des occupations du sol, rotations de cultures et couverts
- Produire des tableaux de synthèse et visualisations spatiales

## Contenu du dépôt
- `data/` : jeux de données RPG en format GeoPackage (`.gpkg`)
  - `PARCELLES_GRAPHIQUES_2023.gpkg`
  - `PARCELLES_GRAPHIQUES_2024.gpkg`
- `notebook/` : notebooks d'analyse
  - `RPG.ipynb` : notebook principal d'exploration et de comparaison multi-années

## Prérequis
- Python ≥ 3.10
- Outils et bibliothèques conseillés:
  - `geopandas`, `pandas`, `pyogrio` ou `fiona`, `shapely`
  - `jupyter`/`jupyterlab`
  - `matplotlib`/`seaborn`

## Installation rapide
```bash
# Créer et activer un environnement virtuel (recommandé)
python -m venv .venv
source .venv/bin/activate  # sous macOS/Linux

# Installer les dépendances minimales
pip install --upgrade pip
pip install geopandas pandas pyogrio shapely jupyter matplotlib seaborn
```

Astuce: sur macOS, il peut être utile d'installer `gdal` via Homebrew avant `geopandas/pyogrio`:
```bash
brew install gdal
```

## Utilisation
1. Placer les fichiers RPG `.gpkg` dans le dossier `data/` (déjà présent pour 2023 et 2024).
2. Lancer Jupyter et ouvrir le notebook principal:
```bash
jupyter lab notebook/RPG.ipynb
```
3. Exécuter les cellules pour:
   - Charger les couches `PARCELLES_GRAPHIQUES_20XX`
   - Harmoniser les schémas attributaires (codes cultures, etc.)
   - Comparer les millésimes et calculer des indicateurs de rotation
   - Cartographier les changements

## Analyse des rotations sur plusieurs années (grille de points)

Le détail de chaque partie du code, des fichiers d'hypothèses et des résultats est dans [DOCUMENTATION.docx](DOCUMENTATION.docx) (document Word).

Les `ID_PARCEL` ne sont pas stables d'une année à l'autre : un même numéro désigne presque toujours un autre terrain l'année suivante (seule exception mesurée : 2023 → 2024). De plus, une partie des parcelles est redécoupée ou fusionnée chaque année. Pour suivre les cultures sur 10 ans, on relève donc la culture déclarée à des **emplacements fixes** : le centre de chaque case d'une grille de 100 m (1 pixel = 1 ha) sur la France métropolitaine.

### 1. Construire la grille (`rpg_grille.py`)
Télécharge les fichiers RPG régionaux de l'IGN un par un, place sur la grille la culture principale de chaque parcelle et ses cultures dérobées (`CULTURE_D1`, `CULTURE_D2`), puis supprime l'archive. Il faut au plus ~3 Go de libre pendant le traitement, et la grille finale pèse quelques dizaines de Mo par année.

```bash
source .venv/bin/activate
pip install -r requirements.txt
brew install sevenzip            # pour décompresser les archives .7z de l'IGN

# Test rapide sur une région (Centre-Val de Loire, 5 ans, ~1,5 Go téléchargé, quelques minutes)
python rpg_grille.py --annees 2021-2025 --regions R24

# France métropolitaine, 10 ans (~40 Go téléchargés au total, plusieurs heures)
python rpg_grille.py --annees 2016-2025
```

Le script peut être interrompu et relancé : il reprend là où il s'était arrêté (`data/grille/avancement.json`). Sorties dans `data/grille/` : `rpg_100m_<année>.tif` (culture principale par pixel), `derobee1_100m_<année>.tif` et `derobee2_100m_<année>.tif` (cultures dérobées), `region_100m.tif`, `codes.csv` et `codes_derobees.csv`. Les fichiers `.tif` s'ouvrent dans QGIS.

### 2. Analyser les rotations (`rpg_rotations.py`)
```bash
python rpg_rotations.py                      # par groupe de cultures, enchaînements sur 3 ans
python rpg_rotations.py --k 4 --top 30       # enchaînements sur 4 ans, 30 premiers par région
python rpg_rotations.py --niveau culture     # au niveau du code culture
```
Les résultats sont écrits en CSV dans `resultats/`, par région et pour la France entière :

| Fichier | Contenu |
|---|---|
| `transitions_par_region.csv` | surface passant de la culture A (année N) à la culture B (année N+1) |
| `matrice_transitions_moyenne_france.csv` | matrice de transition moyenne (ha/an) |
| `sequences_<k>ans_par_region.csv` | enchaînements sur k ans les plus fréquents |
| `sequences_completes_par_region.csv` | séquences sur toute la période les plus fréquentes |
| `indicateurs_par_region.csv` | part de surfaces permanentes, monoculture, diversité des cultures |
| `verification_surfaces.csv` | surface par culture et par année (à comparer aux statistiques officielles) |
| `couverts_par_culture.csv` | pour chaque culture principale, surface déclarée avec au moins une culture dérobée (et avec deux), part en % |
| `derobees_par_region.csv` | surface de chaque culture dérobée déclarée, par année |
| `couverts_typologie_par_region.csv` | typologie des couverts déclarés, reprise de l'ancien script `Analyse donnee couverts.py` : mélanges CIPAN, couverts « recherchés » (avec légumineuse, CIE), biomasse forte ou faible, par année |
| `couverts_couples_par_region.csv` | 40 mélanges d'espèces de couverts les plus étendus, par région et par année |
| `familles_rotation_par_region.csv` | familles de rotation : séquences regroupées quel que soit l'ordre des cultures (blé – orge – colza, blé – maïs, prairies permanentes, légumes...) |
| `familles_exemples_<k>ans_france.csv` | enchaînements sur k ans les plus fréquents dans chaque famille |
| `intercultures_par_region.csv` | pour chaque paire d'années, surface où un couvert d'hiver ou d'été peut s'intercaler, où l'interculture est trop courte, et surface où une culture dérobée a réellement été déclarée |
| `intercultures_par_culture.csv` | idem par culture détaillée : chaque code du calendrier est une culture à part (orge d'hiver / de printemps, blé tendre d'hiver / de printemps...), les autres codes restent par groupe |

Deux référentiels modifiables servent à ces analyses :
- `data/calendrier_cultures.csv` : mois de semis et de récolte indicatifs par code culture (à défaut, par groupe). La colonne `source` indique l'origine : `tableur transition_matrix` pour les 44 codes repris de la feuille « Mois_R_S » du tableur `transition_matrix.xlsx`, `proposé` pour les autres. L'année de semis est déduite : semis après le mois de récolte = semé l'année précédente. Avec l'écart en mois entre la récolte de la culture N et le semis de la culture N+1 : couvert d'été si la culture N+1 est semée à l'automne et l'écart ≥ 4 mois ; si elle est semée au printemps, couvert d'hiver long si l'écart ≥ 7 mois, court s'il est de 5 ou 6 mois ; sinon interculture trop courte.
- `data/glossaire_couverts.csv` : classement des espèces de couverts (légumineuse, piège à nitrates, CIE, biomasse), sur le modèle du glossaire de l'ancien script. Le glossaire d'origine n'est pas dans le dépôt : les notes `BIOMASSE 1-4` ont été reconstituées à partir de la classification des couples déclarés en 2022 publiée par le SGPE (les 40 couples les plus étendus sont classés à l'identique, totaux 2022 à ±4 kha près). Moutarde, phacélie, radis, colza, trèfle, vesce, sarrasin et lentille valent 2 ; avoine, féverole, pois, seigle, moha, tournesol et ray-grass valent 3. Le sous-semis (`DSH`) est compté avec légumineuse, comme dans la publication, bien que son libellé 2022 soit « Sous semis d'herbe ». Les notes des espèces peu fréquentes restent indicatives.

Les cultures dérobées du RPG ne recensent que les couverts déclarés : surtout ceux comptés comme surfaces d'intérêt écologique jusqu'en 2022, beaucoup moins ensuite. Le millésime 2025 n'en contient pas.

Les séquences composées uniquement de surfaces permanentes (prairies permanentes, estives, vignes, vergers...) sont exclues des classements ; ajoutez `--garder-permanentes` pour les conserver. Les libellés proviennent des référentiels `data/REF_CULTURES_*.csv`.

**Rupture de nomenclature des prairies en 2018** : à partir de 2018, les prairies temporaires de 6 ans ou plus sont déclarées en « prairie en rotation longue » (code `PRL`), un code rattaché au groupe des prairies permanentes. Environ 900 000 ha passent ainsi de « Prairies temporaires » à « Prairies permanentes » entre 2017 et 2018 sans changement sur le terrain (contre ~100 000 ha les autres années). La transition 2017 → 2018 et l'évolution des surfaces de prairies avant et après 2018 ne sont donc pas comparables : pour les tendances des prairies, partir de 2018. (En 2023, le code `PRL` disparaît et ces surfaces passent en prairie permanente `PPH`, sans effet au niveau des groupes.)

**Limite** : avec une grille de 100 m, une parcelle de moins de 1 ha peut tomber entre deux points. Les surfaces totales restent justes en moyenne, mais les cultures pratiquées sur de très petites parcelles (maraîchage, par exemple) sont estimées de façon moins précise. Pour une région, on peut utiliser `--res 50`.

### 3. Visualiser (`notebook/rotations.ipynb`)
Le notebook lit `resultats/` et `data/grille/`. Il ne refait aucun calcul lourd et s'exécute en quelques secondes. Choisis la région dans la deuxième cellule, puis lance *Run All* :
- chiffres clés de la région ;
- familles de rotation les plus étendues, puis enchaînements les plus fréquents (barres) ;
- flux de cultures d'une année à l'autre (diagramme de Sankey) ;
- évolution des surfaces par groupe de cultures ;
- cartes des types de rotation (prairies, céréales et oléagineux, maïs, etc.) en mailles de 5 km ;
- cartes de synthèse : type de rotation dominant et culture dominante dans chaque maille ;
- intercultures : surfaces où un couvert d'hiver ou d'été pourrait s'intercaler, et part réellement couverte ;
- couverts déclarés : types de couverts, biomasse, espèces et mélanges, part de chaque culture suivie d'un couvert ;
- comparaison des régions.

```bash
jupyter lab notebook/rotations.ipynb
```

## Structure (simplifiée)
```
.
├── data/
│   ├── PARCELLES_GRAPHIQUES_2023.gpkg
│   └── PARCELLES_GRAPHIQUES_2024.gpkg
└── notebook/
    └── RPG.ipynb
```

## Notes sur les données
- Les fichiers `.gpkg` proviennent du RPG (source officielle). Vérifiez les métadonnées et licences d'utilisation associées aux millésimes.
- Les champs d'intérêt communs: identifiants de parcelles, codes cultures, surfaces, géométries.

## Licence
Sauf mention contraire, le code de ce dépôt est publié sous licence MIT. Les données RPG restent soumises à leurs licences et conditions d'utilisation propres.

## Citation
Si vous utilisez ce dépôt dans un travail ou une publication, merci de citer: « Analyse des rotations agricoles à partir du RPG (France), notebook et utilitaires Python » et référencer la source des données RPG.

## Contact
Pour toute question ou suggestion, ouvrez une issue sur le dépôt ou proposez une *pull request*.

## PostGIS avec Docker Compose (optionnel)

Pour accélérer les analyses spatiales, vous pouvez charger les GeoPackages RPG dans une base PostGIS dockerisée.

### Démarrage
```bash
docker compose up -d postgis
```

### Chargement automatique des GPKG
Placez vos fichiers `PARCELLES_GRAPHIQUES_*.gpkg` dans `data/` (déjà présent pour 2023 et 2024), puis lancez le service de chargement:
```bash
docker compose up loader
```
Le script `docker/scripts/load_rpg.sh` importe chaque couche avec GDAL/OGR (`ogr2ogr`) vers le schéma `rpg` de la base `rpg`. Les tables sont suffixées par l'année détectée (ex: `parcelles_graphiques_2023`).

### Connexion
```bash
PGPASSWORD=rpg psql -h localhost -p 5432 -U rpg -d rpg
```

Paramètres par défaut:
- Base: `rpg`
- Utilisateur: `rpg`
- Mot de passe: `rpg`
- Schéma: `rpg`

Extensions et schéma sont initialisés via `docker/initdb/01_init.sql`.
