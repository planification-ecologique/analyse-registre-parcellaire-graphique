# Documentation : code, hypothèses et résultats

Ce document résume ce que fait chaque partie du code, ce que contient chaque fichier d'hypothèses et chaque fichier de résultats. Pour l'installation et les commandes, voir le [README](README.md).

## Vue d'ensemble

L'analyse suit les cultures déclarées au Registre parcellaire graphique (RPG) de 2016 à 2025 sur toute la France métropolitaine, en trois étapes :

| Étape | Outil | Entrée | Sortie |
|---|---|---|---|
| 1. Construire la grille | `rpg_grille.py` | archives régionales du RPG (IGN, data.geopf.fr) | `data/grille/` : une culture par point et par an |
| 2. Analyser les rotations | `rpg_rotations.py` | `data/grille/` + fichiers d'hypothèses de `data/` | `resultats/*.csv` |
| 3. Visualiser | `notebook/rotations.ipynb` | `resultats/*.csv` (et la grille pour les cartes) | graphiques et cartes |

Pourquoi une grille ? Les identifiants de parcelles (`ID_PARCEL`) changent d'une année à l'autre et les parcelles sont redécoupées : on ne peut pas suivre une parcelle sur 10 ans. On relève donc la culture déclarée au centre de chaque case d'une grille fixe de 100 m (Lambert-93). Un point de la grille = 1 ha ; la France compte environ 29 millions de points agricoles.

---

## 1. Le code

### `rpg_grille.py` : construction de la grille

Pour chaque année et chaque région : télécharge l'archive régionale du RPG, n'extrait que la couche des parcelles, inscrit dans la grille nationale le code de la culture principale et des cultures dérobées de chaque parcelle, puis supprime l'archive.

- Un point prend la culture de la parcelle qui contient son centre (une parcelle de moins de 1 ha peut tomber entre deux points).
- Le traitement reprend là où il s'est arrêté (`avancement.json`) : la France entière se fait en une nuit.
- Options : `--annees 2016-2025`, `--regions R24`, `--res 100`.

### `rpg_rotations.py` : analyse

Charge la grille de toutes les années (une matrice points × années), puis calcule les résultats région par région et pour la France. Le script est découpé en sections numérotées :

| Section | Ce qu'elle calcule | Fichier produit |
|---|---|---|
| 0. Contrôle | surface de chaque groupe de cultures, chaque année | `verification_surfaces.csv` |
| 1. Transitions | surface qui passe de la culture A (année N) à la culture B (année N+1) | `transitions_par_region.csv`, `matrice_transitions_moyenne_france.csv` |
| 2. Enchaînements sur k ans | suites de k cultures (3 par défaut) les plus fréquentes, en fenêtres glissantes | `sequences_3ans_par_region.csv` |
| 3. Séquences complètes | suites de cultures sur les 10 ans les plus fréquentes | `sequences_completes_par_region.csv` |
| 4. Indicateurs | part de surfaces permanentes, monoculture, nombre de cultures différentes | `indicateurs_par_region.csv` |
| 5. Couverts déclarés | cultures dérobées déclarées : espèces, typologie, couples d'espèces, part de chaque culture couverte | `derobees_par_region.csv`, `couverts_*.csv` |
| 6. Familles de rotation | chaque point est rangé dans une famille selon les cultures portées sur 10 ans | `familles_rotation_par_region.csv`, `familles_exemples_3ans_france.csv` |
| 7. Intercultures | entre deux années, un couvert peut-il s'intercaler ? (calendrier de semis et de récolte) | `intercultures_par_region.csv` |
| 7 bis. Intercultures détaillées | même calcul en distinguant les cultures du calendrier (orge d'hiver / de printemps…) | `intercultures_par_culture.csv` |

Options : `--niveau groupe|culture` (groupes PAC ou codes cultures pour les sections 0 à 4), `--k 3`, `--top 20`, `--annees 2016-2025`, `--garder-permanentes`. Durée : environ 2 min 30 pour la France, 3,6 Go de mémoire.

### `notebook/rotations.ipynb` : visualisation

Lit les CSV de `resultats/`. Le paramètre `REGION` (en haut) choisit la région ou « France métropolitaine ».

| Section | Contenu |
|---|---|
| 1. Chiffres clés | surfaces permanentes, monoculture, diversité des cultures |
| 2. Rotations les plus fréquentes | familles de rotation (hors prairies, vignes, divers et jachère), puis enchaînements année par année |
| 3. Flux de cultures | deux diagrammes de Sankey : flux colorés par culture, puis par type de couvert possible ; moyenne sur 10 ans ou une paire d'années (`ANNEES`), par culture détaillée ou par groupe (`NIVEAU`) |
| 4. Évolution des surfaces | surface de chaque groupe par année |
| 5 et 6. Cartes | type de rotation dominant et culture dominante, en mailles de 5 km |
| 7. Intercultures | surfaces où un couvert est possible, part avec un couvert déclaré, principaux enchaînements |
| 8. Couverts déclarés | typologie, biomasse, espèces et couples d'espèces, part de chaque culture couverte |
| 9. Comparaison des régions | indicateurs côte à côte |

### Anciens fichiers (non utilisés par la chaîne actuelle)

| Fichier | Rôle |
|---|---|
| `Analyse donnee couverts.py` | ancien script d'analyse des couverts ; sa typologie (CIPAN, couvert recherché, biomasse) est reprise dans la section 5 |
| `v5 matrice de transition.py` | ancienne matrice de transition par appariement des `ID_PARCEL` entre deux années |
| `rpg_geospatial_analysis.py` | appariement des parcelles 2023 et 2024 par `ID_PARCEL` (première approche, avant la grille) |
| `notebook/RPG.ipynb` | notebook de départ du dépôt |

---

## 2. Les hypothèses

### `data/calendrier_cultures.csv` : dates de semis et de récolte

Une ligne par code culture (et une ligne par défaut par groupe PAC, `groupe:N`, pour les codes sans ligne propre).

| Colonne | Contenu |
|---|---|
| `semis_mois`, `recolte_mois` | mois de semis et de récolte (1 à 12) |
| `semis_annee_precedente` | 1 si la culture est semée l'année d'avant sa récolte (cultures d'hiver) |
| `sol_couvert` | 1 si le sol est couvert toute l'année (prairie, culture pérenne, jachère, luzerne, trèfle, sainfoin) |
| `source` | `tableur transition_matrix` : 44 codes repris de la feuille `Mois_R_S` du tableur `transition_matrix.xlsx` ; `proposé` : valeurs indicatives à faire valider (39 lignes) |

Les dates sont nationales : elles ne tiennent pas compte des différences entre régions ni entre années.

### Règles de classement des intercultures

Pour chaque point et chaque paire d'années N → N+1, on calcule l'écart en mois entre la récolte de la culture N et le semis de la culture N+1 :

| Catégorie | Règle | Exemples |
|---|---|---|
| Couvert d'été | culture N+1 semée à l'automne, écart ≥ 4 mois | colza → blé, blé → orge d'hiver |
| Couvert d'hiver long | culture N+1 semée au printemps, écart ≥ 7 mois | blé → maïs, blé → orge de printemps |
| Couvert d'hiver court | culture N+1 semée au printemps, écart de 5 ou 6 mois | maïs → maïs, tournesol → maïs |
| Interculture trop courte | écart plus court | maïs → blé, blé → colza |
| Sol déjà couvert | prairie, culture pérenne ou jachère en N ou N+1 | prairie → prairie |
| Calendrier inconnu | culture sans date dans le calendrier | |

Les seuils (4, 5 et 7 mois) sont des constantes en haut de la section intercultures de `rpg_rotations.py` (`DUREE_COUVERT_ETE`, `DUREE_COUVERT_HIVER_COURT`, `DUREE_COUVERT_HIVER_LONG`).

### `data/glossaire_couverts.csv` : classement des espèces de couverts

48 codes de cultures dérobées, avec leur famille, et pour chacun : légumineuse (oui/non), éligible CIPAN (piège à nitrates), CIE, CIMS, et deux notes de biomasse (`BIOMASSE 0-1`, `BIOMASSE 1-4`). Ces valeurs reprennent la logique de l'ancien script, mais le glossaire d'origine n'a pas été retrouvé : elles sont à faire valider.

Règles de la typologie (section 5) :
- **CIPAN** : les deux espèces déclarées sont des pièges à nitrates ;
- **couvert recherché** : deux espèces, pas toutes deux CIPAN ; parmi eux, **avec légumineuse** et **CIE** ;
- **biomasse forte** : somme des notes `BIOMASSE 0-1` ≥ 1, ou somme des notes `BIOMASSE 1-4` ≥ 5 ;
- le code « sans objet » n'est pas compté comme couvert.

### Règles des familles de rotation (dans `rpg_rotations.py`)

Seuls les points observés au moins 5 années sur 10 sont classés. Les règles sont testées dans l'ordre, en part des années observées :

| Famille | Règle |
|---|---|
| Prairies permanentes et estives | ≥ 50 % |
| Vignes ; vergers, fruits à coque, oliviers ; divers ; jachère | ≥ 50 % |
| Prairies temporaires et maïs | prairies temporaires ou fourrages ≥ 50 % et maïs ≥ 20 % |
| Prairies temporaires et fourrages | ≥ 50 % |
| Riz | ≥ 50 % |
| Légumes ou fleurs en rotation | légumes ou fleurs ≥ 20 %, pomme de terre non comptée |
| Maïs en quasi-monoculture | maïs ≥ 70 % |
| Sinon : blé – orge – colza, blé – maïs… | toutes les cultures présentes ≥ 20 % des années (jusqu'à 5), la pomme de terre comptant comme une grande culture |

Les familles regroupent les séquences qui contiennent les mêmes cultures, quel que soit leur ordre : blé → orge → colza et colza → blé → orge sont dans la même famille.

### Référentiels de l'IGN (`data/REF_*.csv`)

Listes officielles du RPG 2025, utilisées pour les libellés : codes cultures (`REF_CULTURES_2025.csv`), codes et groupes de cultures (`REF_CULTURES_GROUPES_CULTURES_2025.csv`), codes de cultures dérobées (`REF_CULTURES_DEROBEES_2025.csv`).

---

## 3. Les données intermédiaires (`data/grille/`, non versionnées)

| Fichier | Contenu |
|---|---|
| `rpg_100m_<année>.tif` | identifiant de la culture principale de chaque point (0 = pas de parcelle) |
| `derobee1_100m_<année>.tif`, `derobee2_100m_<année>.tif` | 1re et 2e culture dérobée déclarée (0 = aucune) ; pas de dérobées dans le millésime 2025 |
| `region_100m.tif` | numéro de région de chaque point |
| `codes.csv` | identifiant → code culture → groupe de cultures |
| `codes_derobees.csv` | identifiant → code de culture dérobée |
| `avancement.json`, `catalogue.json` | suivi du téléchargement (reprise possible) |

---

## 4. Les résultats (`resultats/`)

Toutes les surfaces sont en hectares. Chaque fichier contient les 13 régions et une ligne « France métropolitaine », sauf mention contraire.

| Fichier | Contenu | Colonnes principales |
|---|---|---|
| `verification_surfaces.csv` | surface de chaque groupe de cultures par année (contrôle par rapport aux surfaces déclarées) | région, culture, une colonne par année |
| `transitions_par_region.csv` | surface passant d'une culture en N à une culture en N+1 | région, annees, de, vers, surface_ha |
| `matrice_transitions_moyenne_france.csv` | même chose en moyenne annuelle, France, sous forme de matrice | de, une colonne par culture d'arrivée |
| `sequences_3ans_par_region.csv` | enchaînements sur 3 ans les plus fréquents | région, sequence, surface_ha, part_region_% |
| `sequences_completes_par_region.csv` | séquences sur 10 ans les plus fréquentes | région, sequence, surface_ha, part_region_% |
| `indicateurs_par_region.csv` | surface suivie, part permanente, part en monoculture, nombre moyen de cultures différentes | une ligne par région |
| `familles_rotation_par_region.csv` | surface de chaque famille de rotation | région, famille, type (règle ou grandes cultures), surface_ha, part_region_% |
| `familles_exemples_3ans_france.csv` | 5 enchaînements sur 3 ans les plus fréquents de chaque famille (France) | famille, sequence, surface_ha, part_famille_% |
| `intercultures_par_region.csv` | par paire d'années et par enchaînement de groupes : catégorie d'interculture, surface, surface avec un couvert déclaré | région, annees, de, vers, categorie, surface_ha, couvert_declare_ha |
| `intercultures_par_culture.csv` | même chose par culture détaillée (75 cultures : orge d'hiver, orge de printemps…), avec le groupe de chaque culture | … + groupe_de, groupe_vers |
| `derobees_par_region.csv` | surface de chaque culture dérobée déclarée, par année | région, annee, derobee, surface_ha |
| `couverts_par_culture.csv` | part de chaque culture principale déclarée avec une culture dérobée | région, annee, culture, surface_ha, avec_couvert_ha, part_avec_couvert_% |
| `couverts_typologie_par_region.csv` | typologie des couverts déclarés (CIPAN, recherché, légumineuse, biomasse) par année | région, indicateur, une colonne par année |
| `couverts_couples_par_region.csv` | couples d'espèces de couverts les plus étendus | région, annee, couple, nb_especes, surface_ha |

---

## 5. Limites à garder en tête

- **Couverts déclarés** : seuls les couverts déclarés comme cultures dérobées sont visibles. Jusqu'en 2022, il s'agit surtout de ceux comptés comme surfaces d'intérêt écologique (SIE) ; depuis 2023, presque rien n'oblige à les déclarer. Ce sont des minima.
- **Calendrier** : dates nationales et indicatives, et les catégories d'interculture en dépendent beaucoup : un mois de décalage sur le semis du blé ou la récolte du maïs fait changer de catégorie des centaines de milliers d'hectares.
- **Rupture de 2018** : une partie des prairies temporaires passe en prairies permanentes à cause d'un changement de nomenclature, pas d'un changement sur le terrain.
- **Petites parcelles** : une parcelle de moins de 1 ha peut tomber entre deux points ; les totaux restent justes en moyenne, mais les petites cultures (maraîchage) sont estimées moins finement.
- **Groupes PAC** : les familles de rotation et une partie des résultats restent au niveau du groupe, qui mêle par exemple orge d'hiver et orge de printemps ; seules les intercultures existent au niveau des cultures détaillées.
