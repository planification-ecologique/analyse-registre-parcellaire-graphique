# Analyse du Registre Parcellaire Graphique (RPG)

Scripts Python et notebook Jupyter pour analyser les rotations de cultures et les couverts en France à partir du RPG (Registre Parcellaire Graphique).

## Objectifs
- Comparer des millésimes du RPG (notamment 2023 et 2024)
- Étudier les rotations de cultures et les cultures dérobées (`CULTURE_D1`, `CULTURE_D2`)
- Produire des matrices de transition et des tableaux de synthèse sur les couverts

## Contenu du dépôt
- `rpg_geospatial_analysis.py` : rapprochement des parcelles 2023 et 2024 (`ID_PARCEL`, puis intersection géométrique) et calcul d'une matrice de transition par `CODE_CULTU`
- `v5 matrice de transition.py` : matrice de transition à partir de CSV RPG et d'un glossaire de codes culture (chemins Windows en dur)
- `Analyse donnee couverts.py` : indicateurs de couverts (CIPAN, CIE, légumineuses, biomasse) à partir de CSV de parcelles et d'un glossaire (chemins Windows en dur)
- `notebook/RPG.ipynb` : notebook d'exploration, conçu pour Google Colab (téléchargement RPG, extraction `ogr2ogr`, essais de matrices de transition, cultures dérobées)
- `LICENSE` : licence MIT

Le dossier `data/` est ignoré par git. Les GeoPackages RPG ne sont pas versionnés dans ce dépôt.

## Prérequis
- Python ≥ 3.10
- Pour `rpg_geospatial_analysis.py` : `geopandas`, `pandas` (et un moteur de lecture GeoPackage, par exemple `pyogrio`)
- Pour `Analyse donnee couverts.py` : `pandas`, `numpy`, `openpyxl`
- Pour `v5 matrice de transition.py` : `pandas`, `openpyxl`
- Pour le notebook : `pandas`, `geopandas`, GDAL/`ogr2ogr`, `7za`, et selon les cellules `dask`, `fiona`, `pyproj`, `shapely`, `dash`, `dash-cytoscape`

## Installation
```bash
python -m venv .venv
source .venv/bin/activate  # sous macOS/Linux
# .venv\Scripts\activate   # sous Windows

pip install --upgrade pip
pip install geopandas pandas pyogrio shapely numpy openpyxl jupyter
```

Sur macOS, `gdal` peut être nécessaire avant `geopandas`/`pyogrio` :
```bash
brew install gdal
```

## Données
Les scripts et le notebook s'appuient sur les attributs RPG suivants : `ID_PARCEL`, `SURF_PARC`, `CODE_CULTU`, `CODE_GROUP`, `CULTURE_D1`, `CULTURE_D2`, et la géométrie des parcelles.

`rpg_geospatial_analysis.py` attend ces fichiers dans `data/` :
- `PARCELLES_GRAPHIQUES_2023.gpkg`
- `PARCELLES_GRAPHIQUES_2024.gpkg`

Le notebook télécharge des archives RPG depuis `data.geopf.fr` :
- 2022 : `https://data.geopf.fr/telechargement/download/RPG/RPG_2-0__GPKG_LAMB93_FXX_2022-01-01/RPG_2-0__GPKG_LAMB93_FXX_2022-01-01.7z.001`
- 2023 : `https://data.geopf.fr/telechargement/download/RPG/RPG_2-2__GPKG_LAMB93_FXX_2023-01-01/RPG_2-2__GPKG_LAMB93_FXX_2023-01-01.7z`
- 2024 : `https://data.geopf.fr/telechargement/download/RPG/PARCELLES-RPG_3-0__GPKG_LAMB93_FXX_2024-01-01/PARCELLES-RPG_3-0__GPKG_LAMB93_FXX_2024-01-01.7z`

`v5 matrice de transition.py` et `Analyse donnee couverts.py` lisent des CSV et un glossaire situés sous `C:\Users\suzan\OneDrive\Documents\SGPE\`. Ces fichiers ne sont pas dans le dépôt : adapter les chemins avant exécution.

Les millésimes RPG restent soumis à leurs licences et conditions d'utilisation.

## Utilisation

### `rpg_geospatial_analysis.py`
Le script définit le pipeline suivant :
1. `prepare_data()` : charge les deux GeoPackages, fusionne sur `ID_PARCEL`, écrit `data/matching_parcels_2023_2024.csv` pour les parcelles dont `SURF_PARC` est identique, et exporte le reste en Parquet
2. `load_initial_data()` : recharge ces fichiers intermédiaires
3. `analyse_geospatial_data()` : intersection géométrique des parcelles non appariées
4. `combine_data()` : concatène les parcelles appariées et les intersections
5. `calculate_transition_matrix()` : agrège les surfaces par couple `CODE_CULTU_2023` / `CODE_CULTU_2024`

Dans l'état actuel du fichier, le bloc `__main__` n'exécute pas ce pipeline. Il lit `data/matching_parcels_2023_2024.csv` et affiche les codes culture uniques de 2023 et 2024. Les appels du pipeline sont présents en commentaires.

```bash
python rpg_geospatial_analysis.py
```

### Notebook
Ouvrir `notebook/RPG.ipynb` dans Jupyter ou Google Colab. Les premières cellules téléchargent et extraient les archives RPG, puis sélectionnent les colonnes utiles. Les cellules suivantes explorent plusieurs méthodes de comparaison (appariement par `ID_PARCEL`, grilles spatiales, cultures dérobées). Plusieurs cellules sont des essais Colab successifs, pas un enchaînement unique prêt à l'emploi.

```bash
jupyter lab notebook/RPG.ipynb
```

### Scripts CSV
Exécuter dans un environnement où les chemins de fichiers ont été adaptés :
```bash
python "v5 matrice de transition.py"
python "Analyse donnee couverts.py"
```

## Structure
```
.
├── Analyse donnee couverts.py
├── LICENSE
├── README.md
├── notebook/
│   └── RPG.ipynb
├── rpg_geospatial_analysis.py
└── v5 matrice de transition.py
```

## Licence
Sauf mention contraire, le code de ce dépôt est publié sous licence MIT. Les données RPG restent soumises à leurs licences et conditions d'utilisation propres.

## Citation
Si vous utilisez ce dépôt dans un travail ou une publication, merci de citer : « Analyse des rotations agricoles à partir du RPG (France), notebook et utilitaires Python » et de référencer la source des données RPG.

## Contact
Pour toute question ou suggestion, ouvrez une issue sur le dépôt ou proposez une *pull request*.
