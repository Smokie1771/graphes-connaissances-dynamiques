# Graphes de connaissances dynamiques – détection de communautés émergentes

Projet Graph Analytics – ING5 Data/IA, ECE 2026/2027 (Dr. Nisrine Zougagh)
**Alexander Reshotkin, Romain Mallet**

## Livrables

| # | Livrable (sujet §5) | Emplacement |
|---|---|---|
| 1 | Projet Python | `kg/` (package), `run_all.py`, notebook `Reshotkin_Mallet_Graphes_Connaissances_Dynamiques.ipynb` |
| 2 | Jeu de données structuré | `data/concepts.csv`, `data/relations.csv` (+ `outputs/graphs/snapshot_*.graphml`) |
| 3 | Trois représentations du graphe | `outputs/figures/01_…snapshot1…`, `07_…snapshot2…`, `07_…snapshot3…`, `08_trois_snapshots_categories.png` |
| 4 | Tableau comparatif des centralités | `outputs/tables/etape2_centralites_snapshot1.csv` |
| 5 | Analyse de connectivité | `outputs/tables/etape3_*.csv`, figures 04–05 |
| 6 | Communautés de chaque snapshot | `outputs/tables/etape4_communautes_snapshot{1,2,3}.csv`, figures 06, 09 |
| 7 | Modularité et interprétation | `outputs/tables/etape5_*.csv`, rapport §5–6 |
| 8 | Évolution des communautés | `outputs/tables/etape6_*.csv`, figures 11–13 |
| 9 | Rapport final | `report/Reshotkin_Mallet_Rapport_Graphes_Connaissances_Dynamiques.pdf` |

## Reproduire

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                  # étapes 1 à 6 -> outputs/ (≈ 1 min)
python scripts/build_notebook.py   # régénère et exécute le notebook
python scripts/build_report.py     # rapport HTML -> PDF (Chrome headless)
```

`data/layout.json` fige les positions des nœuds (choisies par `scripts/recherche_layout.py`)
pour que les trois snapshots soient comparables visuellement.

## Résultats clés

* Snapshot 1 : 20 concepts, 24 relations (23 arêtes non orientées), connexe, aucun nœud isolé.
* *Graphe de connaissances* : hub (degré 8) et passeur principal (intermédiarité 0,62) ; sa suppression
  coupe le réseau en 4 composantes (−43 % d'efficacité).
* Louvain : 4 communautés, Q = 0,450, sans correspondance avec les catégories (NMI 0,35).
* Dynamique : Q = 0,450 → 0,465 → 0,461 (quasi constante) alors qu'une communauté « LLM & Graph RAG »
  naît en S2 et se consolide en S3 ; score d'émergence 0,90 entre S1 et S3.
