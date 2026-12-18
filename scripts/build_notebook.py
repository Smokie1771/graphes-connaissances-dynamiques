"""Génère et exécute le notebook de présentation pas à pas.

    python scripts/build_notebook.py
Le notebook s'appuie sur le package kg/ (même code que run_all.py) et commente
chaque résultat. Il doit être lancé après run_all.py (il réaffiche les figures).
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "Reshotkin_Mallet_Graphes_Connaissances_Dynamiques.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Graphes de connaissances dynamiques et communautés émergentes

**ING5 Data/IA – ECE 2026/2027 – Projet Graph Analytics (Dr. Nisrine Zougagh)**
**Binôme : Alexander Reshotkin, Romain Mallet**

Ce notebook déroule les six étapes du sujet. Tout le calcul est dans le package `kg/` (réutilisable,
testé par `run_all.py`) ; ici on exécute chaque étape, on affiche les résultats et on les **interprète**.

| Étape | Contenu |
|---|---|
| 1 | Construction du graphe de connaissances (NetworkX) |
| 2 | Centralités : degré, intermédiarité, proximité |
| 3 | Connectivité : composantes, chemins, articulations, ponts, robustesse |
| 4 | Louvain et modularité (snapshot 1) |
| 5 | Graphe dynamique : 3 snapshots |
| 6 | Détection des communautés émergentes |
""")

code("""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import networkx as nx
import pandas as pd
from IPython.display import Image, display, Markdown

from kg.data import load_dataset, build_all_snapshots, to_undirected
from kg import centrality as cen, connectivity as con, communities as com

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.precision", 3)
FIG = ROOT / "outputs" / "figures"
print("NetworkX", nx.__version__)
""")

# ------------------------------------------------------------------ Étape 1
md("""
## Étape 1 – Construction du graphe de connaissances

**Structures de données.** Le jeu de données est stocké dans deux fichiers CSV (`data/concepts.csv`,
`data/relations.csv`). Chaque concept a un identifiant stable (`C1`…`C30`), un libellé, une catégorie et le
**snapshot d'apparition** ; chaque relation est un triplet *(source, prédicat, cible)* avec son snapshot.
Utiliser des identifiants évite les incohérences de libellés du sujet (« Regroupement » vs « Regroupement
(Clustering) », « Grands modèles de langage » vs « … (LLM) »).

**Modélisation.** Le graphe de connaissances est un `nx.DiGraph` (les relations sémantiques ont un sens).
Les analyses structurelles utilisent sa projection non orientée (une relation rapproche deux concepts quel
que soit son sens).
""")
code("""
concepts, relations = load_dataset()
S = build_all_snapshots()          # {1: DiGraph, 2: DiGraph, 3: DiGraph}
U = {k: to_undirected(G) for k, G in S.items()}
G1, U1 = S[1], U[1]
display(concepts.head(20))
print(f"Snapshot 1 : {G1.number_of_nodes()} nœuds, {G1.number_of_edges()} relations orientées, "
      f"{U1.number_of_edges()} arêtes non orientées")
print("Exemple de nœud :", G1.nodes["C5"])
print("Exemple d'arc   :", ("C1", "C2"), G1.edges["C1", "C2"])
""")
code("""
multi = [(G1.nodes[u]["label"], G1.nodes[v]["label"], d["relations"]) for u, v, d in U1.edges(data=True) if d["weight"] > 1]
print("Paires reliées par plusieurs relations :", multi)
print("Catégories :", pd.Series(nx.get_node_attributes(G1, "categorie")).value_counts().to_dict())
print("Types de relations :", pd.Series(nx.get_edge_attributes(G1, "relation")).value_counts().to_dict())
print("Nœuds isolés :", list(nx.isolates(U1)))
""")
md("""
**Réponses aux questions de l'étape 1**

* **Nombre de nœuds et de relations :** 20 concepts et 24 relations sémantiques. Les relations
  *Détection de communautés → utilise → Modularité* et *Modularité → évalue → Détection de communautés*
  relient la même paire : la projection non orientée compte donc **23 arêtes**, dont une de poids 2.
* **Catégories les plus représentées :** *Domaine* (7) et *Méthode* (6), puis *Technologie* (3) ; les
  quatre autres catégories n'ont qu'un concept chacune. La relation dominante est *utilise* (14 sur 24).
* **Nœuds isolés :** aucun ; tous les concepts ont au moins une relation (et le graphe est connexe, cf. étape 3).
* **Concepts reliant plusieurs domaines :** *Graphe de connaissances* (8 voisins dans 4 catégories : IA,
  XAI, recommandation, web sémantique, TALN via l'extraction…), *Détection de communautés* (relie
  l'analyse des réseaux sociaux, le clustering, les GNN, la modularité et Louvain) et *Apprentissage
  automatique* (relie IA, apprentissage profond, TALN et Big Data).
""")
code("""
display(Image(FIG / "01_graphe_snapshot1_categories.png", width=900))
display(pd.read_csv(ROOT / "outputs/tables/etape1_concepts_transverses.csv").head(8))
""")

# ------------------------------------------------------------------ Étape 2
md("""
## Étape 2 – Analyse de la centralité

* **Degré** : $C_D(v) = \\deg(v)/(n-1)$, nombre de voisins directs.
* **Intermédiarité** : $C_B(v) = \\sum_{s\\neq v\\neq t} \\sigma_{st}(v)/\\sigma_{st}$, normalisée ; part des
  plus courts chemins qui passent par $v$ (rôle de « passeur »).
* **Proximité** : $C_C(v) = (n-1)/\\sum_u d(v,u)$, inverse de la distance moyenne aux autres concepts.
""")
code("""
ct = cen.centrality_table(U1)
cols = ["id", "concept", "categorie", "degre", "degree_centrality", "betweenness", "closeness",
        "rang_degre", "rang_intermediarite", "rang_proximite"]
display(ct[cols])
agree = cen.rank_agreement(ct, k=5)
print("Corrélations de Spearman entre mesures :", {k: round(v, 2) for k, v in agree["spearman"].items()})
print("Concepts présents dans les 3 top-5 :", [G1.nodes[n]["label"] for n in agree["top_k_commun"]])
""")
code("""
display(Image(FIG / "02_centralites_top10.png", width=1000))
display(Image(FIG / "03_centralites_graphe.png", width=800))
""")
md("""
**Interprétation**

* **Degré le plus élevé :** *Graphe de connaissances* (8 voisins, $C_D=0{,}42$) domine nettement, devant
  *Détection de communautés* (5) et *Apprentissage automatique* (4).
* **Rôle de liaison (intermédiarité) :** *Graphe de connaissances* (0,62) : 62 % des plus courts chemins
  passent par lui. Viennent ensuite *Détection de communautés* (0,31), *GNN* (0,23, alors qu'il n'a que
  2 voisins !) et *Apprentissage automatique* (0,22). Les GNN sont le **pont** entre le monde des graphes
  de connaissances et celui de l'analyse de réseaux.
* **Les trois mesures concordent-elles ?** En partie : le hub *Graphe de connaissances* est 1er partout et
  *GNN* et *Détection de communautés* sont dans les trois top-5. Mais le degré et l'intermédiarité sont
  très corrélés (ρ = 0,86), alors que la proximité l'est moins (ρ ≈ 0,66–0,69). La proximité favorise les
  concepts **situés au centre** (GNN, IA, Analyse de centralité) même peu connectés, et pénalise le TALN
  (4e en degré, 11e en proximité et en intermédiarité : ses voisins sont redondants avec le hub).
* **Ce que cela révèle :** une organisation **en étoile autour d'un concept fédérateur** (le graphe de
  connaissances) complétée par quelques concepts-passerelles peu connectés mais stratégiques. Les
  domaines « généraux » (IA, ML) ne sont pas les plus centraux : dans ce corpus, c'est la
  *technologie* graphe de connaissances qui organise les savoirs.
""")

# ------------------------------------------------------------------ Étape 3
md("## Étape 3 – Analyse de la connectivité")
code("""
summary = con.components_summary(U1, G1)
for k in ["connexe", "n_composantes", "tailles_composantes", "densite", "diametre_lcc",
          "distance_moyenne_lcc", "efficacite_globale", "faiblement_connexe_oriente",
          "n_composantes_fortement_connexes", "cycles_orientes"]:
    print(f"{k:35s}", summary[k])
arts, bridges = con.articulation_and_bridges(U1)
print("\\nPoints d'articulation :", [G1.nodes[n]["label"] for n in arts])
print("Ponts :", [(G1.nodes[a]["label"], G1.nodes[b]["label"]) for a, b in bridges])
""")
code("""
pairs = [("C20", "C10"), ("C12", "C18"), ("C19", "C16"), ("C3", "C9"), ("C13", "C17"), ("C1", "C12")]
display(con.shortest_paths(U1, pairs))
""")
code("""
cand = sorted(set(arts) | set(ct.nlargest(5, "betweenness")["id"]), key=lambda x: int(x[1:]))
display(con.removal_impact(U1, cand))
display(con.targeted_attack(U1, list(ct.sort_values("betweenness", ascending=False)["id"][:5])))
display(Image(FIG / "04_connectivite_articulations_ponts.png", width=800))
display(Image(FIG / "05_impact_suppression.png", width=1000))
""")
md("""
**Interprétation**

* **Le graphe est-il entièrement connecté ?** Oui : une seule composante connexe de 20 nœuds (densité
  0,12, diamètre 6, distance moyenne 2,9). En lecture **orientée**, il est faiblement connexe mais
  presque acyclique : 19 composantes fortement connexes, la seule boucle étant
  *Détection de communautés ⇄ Modularité*. Les relations décrivent une hiérarchie (« inclut »,
  « utilise »), pas des échanges réciproques ; c'est pourquoi l'analyse se fait en non orienté.
* **Concepts reliant différents domaines :** les plus courts chemins entre domaines éloignés passent
  presque tous par *Graphe de connaissances* (ex. XAI → KG → Analyse de centralité → Réseaux sociaux) ;
  le chemin Apprentissage profond → Modularité (longueur 6 = diamètre) traverse ML, IA, KG, GNN et
  Détection de communautés.
* **Suppression d'un concept important :** retirer *Graphe de connaissances* coupe le réseau en
  **4 composantes** (Web sémantique + Ontologie, Recommandation et XAI se retrouvent isolés) et fait
  perdre **43 %** de l'efficacité globale. Retirer *Détection de communautés* isole Modularité et
  Louvain (−19 %). Retirer *GNN* ne déconnecte rien (un autre chemin existe via Analyse de centralité)
  mais allonge les chemins (−4 %). Une attaque ciblée sur les 5 concepts les plus intermédiaires
  réduit la plus grande composante de 20 à 3 concepts : le réseau est **robuste aux pannes aléatoires
  (beaucoup de feuilles) mais fragile face à une attaque ciblée**, signature des réseaux centralisés.
* **Concepts essentiels :** les 4 **points d'articulation** (*Graphe de connaissances*, *Détection de
  communautés*, *Apprentissage automatique*, *Web sémantique*) et les 7 **ponts**, dont 6 mènent à des
  feuilles (Ontologie, Louvain, Modularité, XAI, Recommandation, Apprentissage profond). Le seul pont
  « structurel » est *Graphe de connaissances – Web sémantique*.
""")

# ------------------------------------------------------------------ Étape 4
md("""
## Étape 4 – Communautés de Louvain et modularité (snapshot 1)

Louvain maximise la modularité
$Q = \\frac{1}{2m}\\sum_{ij}\\left[A_{ij} - \\frac{k_i k_j}{2m}\\right]\\delta(c_i, c_j)$ : la part des arêtes
internes aux communautés moins celle attendue dans un graphe aléatoire de mêmes degrés.
Comme Louvain est **stochastique** (ordre de visite des nœuds), on l'exécute avec **200 graines** et on
retient la partition de modularité maximale ; on mesure aussi sa fréquence.
""")
code("""
louv1 = com.louvain_best(U1)
comms1 = louv1["communities"]
names1 = [com.theme_name(U1, c) for c in comms1]
print(f"{len(comms1)} communautés, Q = {louv1['modularity']:.4f} ; "
      f"{louv1['n_partitions_distinctes']} partitions distinctes sur 200 graines, "
      f"partition retenue obtenue dans {louv1['frequence_meilleure']:.0%} des cas")
desc = com.describe_communities(U1, comms1, [f"K{i+1}" for i in range(len(comms1))])
desc.insert(1, "theme", names1)
display(desc[["communaute", "theme", "taille", "concepts", "aretes_internes", "aretes_sortantes", "categories"]])
print(com.partition_vs_categories(U1, comms1))
display(com.alternative_algorithms(U1))
display(com.modularity_by_resolution(U1))
display(Image(FIG / "06_communautes_snapshot1.png", width=800))
""")
md("""
**Interprétation**

* **4 communautés**, Q = **0,450** :
  * **K1 – Apprentissage automatique & données** (IA, ML, Apprentissage profond, Fouille de données,
    Clustering, Big Data) : la chaîne données → apprentissage ;
  * **K2 – Graphe de connaissances & TALN** (KG, TALN, Reconnaissance d'entités, Extraction de
    relations, Recommandation, XAI) : construction et usages des graphes de connaissances ;
  * **K3 – Analyse de réseaux & communautés** (GNN, Détection de communautés, Analyse de centralité,
    Modularité, Louvain, Réseaux sociaux) : la boîte à outils de ce projet ;
  * **K4 – Web sémantique** (Web sémantique, Ontologie) : petit groupe accroché au KG par un pont.
* **Correspondance avec les catégories :** **non**. Chaque communauté mélange domaines, méthodes et
  technologies (NMI = 0,35 ; ARI ≈ 0,05 ; une partition « par catégorie » aurait une modularité
  négative, −0,02). Les communautés regroupent des concepts **qui travaillent ensemble** (thèmes), les
  catégories regroupent des concepts **de même nature** : ce sont deux lectures complémentaires.
* **Signification de Q = 0,45 :** 74 % des arêtes sont internes aux communautés, nettement plus que
  ce que donnerait le hasard. Une valeur au-dessus de 0,3 est généralement considérée comme une structure
  communautaire marquée ; elle reste toutefois à relativiser sur un graphe de 20 nœuds peu dense, où même
  des graphes aléatoires peuvent atteindre des modularités élevées.
* **Robustesse :** l'algorithme glouton CNM retrouve exactement la même partition ; la propagation
  d'étiquettes donne Q = 0,40. Avec une résolution γ < 1, Louvain regroupe davantage
  (3 communautés) ; γ > 1 éclate le graphe en 6–7 groupes moins modulaires. γ = 1 est donc le bon choix.
""")

# ------------------------------------------------------------------ Étape 5
md("## Étape 5 – Graphe de connaissances dynamique (trois snapshots)")
code("""
parts, events, prev, prev_ids, next_id = {}, {}, None, None, 1
louv = {}
for k in (1, 2, 3):
    louv[k] = com.louvain_best(U[k])
    comms = louv[k]["communities"]
    if prev is None:
        ids = [f"K{i+1}" for i in range(len(comms))]; next_id = len(comms) + 1
    else:
        ids, events[k], next_id = com.track(prev, comms, prev_ids, next_id)
    parts[k] = (comms, ids, [com.theme_name(U[k], c) for c in comms], louv[k]["modularity"])
    prev, prev_ids = comms, ids
display(pd.read_csv(ROOT / "outputs/tables/etape5_metriques_globales_snapshots.csv")[
    ["snapshot", "n_noeuds", "n_relations", "n_aretes", "densite", "degre_moyen", "n_communautes", "modularite",
     "partitions_distinctes_200_graines", "frequence_partition_retenue", "part_aretes_inter_communautes"]])
for k in (1, 2, 3):
    print(f"\\nSnapshot {k} (Q = {parts[k][3]:.3f})")
    for c, i, n in zip(*parts[k][:3]):
        print(f"  {i} {n:38s}", ", ".join(U[k].nodes[x]["label"] for x in sorted(c, key=lambda x: int(x[1:]))))
""")
code("""
display(Image(FIG / "08_trois_snapshots_categories.png", width=1100))
display(Image(FIG / "09_communautes_trois_snapshots.png", width=1100))
display(Image(FIG / "10_metriques_globales.png", width=1000))
""")
md("""
**Interprétation**

* **Évolution du graphe :** 20 → 25 → 30 concepts et 24 → 32 → 42 relations. Les relations croissent plus
  vite que les concepts (degré moyen 2,30 → 2,48 → 2,73) mais la densité baisse (0,12 → 0,09) : le graphe
  grandit **par la périphérie**, chaque nouveau concept s'accrochant à 2 ou 3 concepts existants.
* **Nouveaux concepts :** S2 introduit *Transformer, LLM, KG embeddings, Recherche sémantique, Recherche
  d'information* ; S3 introduit *Graph RAG, Applications Graph RAG, Complétion de KG, KG temporel,
  Recommandation explicable*. **6 des 10 nouveaux concepts sont reliés directement au Graphe de
  connaissances**, les 4 autres sont à distance 2 de lui.
* **Nouvelles communautés ou renforcement ?** Les deux :
  * en S2 apparaît une **nouvelle communauté K5 « Apprentissage profond & LLM »** (IA, ML, Apprentissage
    profond + Transformer, LLM), formée en détachant la branche apprentissage de K1 ;
  * en S2, K2 se **réorganise** autour de la recherche sémantique (TALN + Recherche sémantique + Recherche
    d'information) tandis que le hub KG rejoint le Web sémantique, la recommandation, XAI et les embeddings
    (K4 « Graphe de connaissances & usages ») ;
  * en S3, les nouveaux concepts **renforcent** des communautés existantes (Complétion de KG et
    Recommandation explicable → K4 ; KG temporel → K3 ; Graph RAG → K5).
* **Communautés qui deviennent plus importantes :** K4 (2 → 6 → 8 concepts, celle du hub) et K5, qui
  passe d'un sous-ensemble de K1 à une communauté autonome centrée sur les LLM et le Graph RAG. K3
  (analyse de réseaux) est la plus stable (Jaccard 1,0 puis 0,86).
* **Concepts centraux dans plusieurs domaines :** *Graphe de connaissances* voit son degré passer de 8 à 14
  et son intermédiarité de 0,62 à 0,73 ; son coefficient de participation (répartition de ses voisins entre
  communautés) monte à 0,76 : il est le point de rencontre de **toutes** les communautés.
* **Modularité :** 0,450 → 0,465 → 0,461. Elle varie très peu alors que la structure change nettement :
  la modularité seule ne suffit pas à détecter ces évolutions (cf. étape 6).
* **Stabilité de Louvain :** en S2, deux partitions ont **exactement la même modularité** (66 % / 34 % des
  graines) ; en S3, 8 partitions distinctes apparaissent (Q entre 0,452 et 0,461). Les détails changent,
  mais dans 199 graines sur 200 le LLM est dans une communauté **distincte** de celle du Graphe de
  connaissances : la conclusion « un pôle LLM émerge » est robuste
  (`outputs/tables/etape5_stabilite_louvain_partitions.csv`).
""")

# ------------------------------------------------------------------ Étape 6
md("""
## Étape 6 – Détection des communautés de connaissances émergentes

### 6.1–6.4 Comparaison des communautés, naissances, croissances, fusions
Suivi des communautés : la communauté $D$ du snapshot $t$ hérite de l'identifiant de la communauté $C$ de
$t-1$ si au moins la moitié des membres de $C$ se retrouvent dans $D$ (**rétention** $|C\\cap D|/|C| \\ge 0{,}5$).
Sinon $D$ est une **naissance**. On détecte aussi les **absorptions** (D récupère ≥ 2 concepts d'une autre
communauté) et les fusions/scissions.
""")
code("""
display(pd.read_csv(ROOT / "outputs/tables/etape6_evenements_communautes.csv"))
print((ROOT / "outputs/tables/etape6_recouvrement_S1_S2.md").read_text(encoding="utf-8"))
print((ROOT / "outputs/tables/etape6_recouvrement_S2_S3.md").read_text(encoding="utf-8"))
display(Image(FIG / "11_evolution_communautes_flux.png", width=1000))
display(pd.read_csv(ROOT / "outputs/tables/etape6_liens_inter_communautes.csv"))
""")
md("""
* **S1 → S2 :** *naissance* de **K5** (3 concepts issus de K1 + Transformer et LLM) ; **K4** (Web
  sémantique) grandit en **absorbant** le hub KG, la Recommandation et XAI venus de K2 ; K2 et K1 se
  contractent (rétention exactement 0,5) ; K3 est inchangée.
* **S2 → S3 :** K3 et K4 **croissent** ; K5 se recentre sur LLM/Graph RAG pendant que IA et ML retournent
  dans K1 (absorption) ; K2 est stable.
* **Interconnexion :** la part d'arêtes inter-communautés passe de 26 % à 32 % ; le nombre de paires de
  communautés reliées passe de 4 à 8 : les communautés deviennent **plus interconnectées**, surtout via K4
  (le hub KG est relié à toutes les autres). Aucune fusion complète n'est observée.
""")
md("### 6.5 Évolution de la centralité des concepts")
code("""
display(pd.read_csv(ROOT / "outputs/tables/etape6_centralite_nouveaux_concepts.csv"))
w = pd.read_csv(ROOT / "outputs/tables/etape6_evolution_centralites.csv")
display(w[["label", "apparition", "degre_S1", "degre_S2", "degre_S3", "betweenness_S1", "betweenness_S2",
           "betweenness_S3", "participation_S3"]].head(10))
display(Image(FIG / "12_evolution_centralites.png", width=1000))
""")
md("""
* Le **Graphe de connaissances** renforce sa domination (intermédiarité 0,62 → 0,68 → 0,73) : chaque vague
  de nouveaux concepts se connecte à lui.
* Les anciens concepts-passerelles **perdent** de l'intermédiarité : GNN (0,23 → 0,10), Apprentissage
  automatique (0,22 → 0,13), Détection de communautés (0,31 → 0,22) : de nouveaux chemins
  contournent ces passages obligés.
* Parmi les nouveaux concepts, **KG temporel** entre d'emblée dans le top 5 de l'intermédiarité en S3
  (0,10, à égalité avec GNN) car il crée un raccourci KG ↔ Détection de communautés ; **Recherche sémantique** et **LLM**
  gagnent en degré et en participation entre S2 et S3 (0,50 → 0,67 pour la Recherche sémantique),
  signe qu'ils deviennent des points de jonction.
""")
md("### 6.6 Concepts qui connectent de nouveaux domaines")
code("""
display(pd.read_csv(ROOT / "outputs/tables/etape6_nouveaux_concepts_ponts.csv")[
    ["snapshot", "concept", "voisins", "communautes_t-1_reliees", "pont"]])
display(pd.read_csv(ROOT / "outputs/tables/etape6_groupes_nouveaux_concepts_ponts.csv"))
""")
md("""
* **Un nouveau concept peut-il connecter deux communautés auparavant distinctes ? Oui.**
  * **Graph RAG** (S3) est relié au LLM (K5) et au Graphe de connaissances (K4) ; avec *Applications de
    Graph RAG* il relie **trois** communautés de S2 (K2 recherche sémantique, K4 KG, K5 LLM).
  * **KG temporel** (S3) relie le Graphe de connaissances (K4) à la Détection de communautés (K3).
  * En S2, aucun nouveau concept pris **isolément** ne fait le pont, mais la **chaîne Transformer → LLM**
    relie l'Apprentissage profond (K1) au Graphe de connaissances (K2) : il faut analyser les *groupes*
    de nouveaux concepts, pas seulement les nœuds un par un.
""")
md("""
### 6.7 Stratégie de détection automatique des communautés émergentes

Pour chaque communauté $D$ du snapshot $t$, comparée à un snapshot de référence $t_{ref}$ :

| Indicateur | Définition | Lecture |
|---|---|---|
| part de nouveaux concepts $N$ | $|D \\cap V_{new}| / |D|$ | contenu inédit |
| part de nouvelles arêtes internes $E$ | arêtes internes apparues après $t_{ref}$ / arêtes internes | cohésion nouvelle |
| similarité $J$ | $\\max_C \\text{Jaccard}(D, C)$ sur les communautés de $t_{ref}$ | configuration déjà vue ? |
| croissance | $|D|/|C_{prec}| - 1$ | expansion |
| Δ intermédiarité | variation de la somme des intermédiarités des membres | poids structurel |

**Score d'émergence** $= (N + E + (1 - J))/3$ ; une communauté est **émergente** si score ≥ 0,5 **et**
$N \\ge 1/3$. On calcule le score sur une **fenêtre courte** ($t_{ref}=t-1$) et une **fenêtre longue**
($t_{ref}=t-2$).
""")
code("""
emer = pd.read_csv(ROOT / "outputs/tables/etape6_indicateurs_emergence.csv")
display(emer[["snapshot", "reference", "communaute", "nom", "nouveaux_concepts", "part_nouveaux_concepts",
              "part_nouvelles_aretes", "jaccard_max", "croissance", "score_emergence", "emergente"]])
display(Image(FIG / "13_scores_emergence.png", width=1100))
""")
md("""
**Résultats.**

* **S2 vs S1 :** deux communautés émergentes : **K5 « Apprentissage profond & LLM »** (0,51) et
  **K2 « TALN & recherche d'information »** (0,51) : l'IA générative et la recherche sémantique
  apparaissent comme nouveaux thèmes.
* **S3 vs S2 :** **K5 « LLM & Graph RAG »** obtient 0,49, **juste sous le seuil** : d'un snapshot à l'autre,
  elle garde 3 de ses 5 membres. Elle n'est donc pas « nouvelle » au sens strict.
* **S3 vs S1 (fenêtre longue) :** K5 atteint **0,90** (4 concepts sur 5 et 100 % des arêtes internes sont
  nouveaux) : c'est **la communauté émergente majeure** du corpus. K4 (KG & usages : embeddings,
  complétion, recommandation explicable) l'est aussi (0,57).

Une émergence peut être **progressive** : elle échappe à une comparaison entre snapshots consécutifs et
n'apparaît qu'avec une fenêtre plus longue. Une stratégie robuste combine donc plusieurs fenêtres
temporelles. Le seuil (0,5) est une convention : le cas K5 (0,49) montre qu'une décision binaire est fragile
et qu'il vaut mieux suivre le score comme une série temporelle.

### Questions de l'étape 6

* **Nouvelles communautés :** K5 (Apprentissage profond / LLM → LLM & Graph RAG) naît en S2 et se
  consolide en S3 ; K2 se refonde autour de la recherche sémantique en S2.
* **Concepts qui contribuent le plus :** *Transformer* et *LLM* (fondateurs de K5), *Graph RAG* et
  *Applications de Graph RAG* (qui ancrent K5 sur le KG et la recherche sémantique), *Recherche sémantique*
  (participation 0,67, à la jonction de K2, K4 et K5).
* **Un nouveau concept peut-il relier deux communautés ?** Oui : Graph RAG (K4–K5) et KG temporel (K3–K4).
* **Évolution de la centralité :** les nouveaux concepts entrent en périphérie (degré 2) puis, s'ils
  attirent des relations (LLM, Recherche sémantique), leur degré et leur participation augmentent ; le hub
  existant gagne encore en centralité (attachement préférentiel).
* **La modularité suffit-elle ? Non.** Elle évalue la qualité *globale* d'une partition à un instant donné :
  elle est restée quasi constante (0,450 / 0,465 / 0,461) alors qu'une communauté est née. Elle ne dit
  rien de la nouveauté, de l'identité des communautés dans le temps, ni de la stabilité de la partition.
* **Indicateurs supplémentaires proposés :** recouvrement/Jaccard entre snapshots, part de nouveaux
  concepts et de nouvelles arêtes, croissance, coefficient de participation et intermédiarité des
  nouveaux concepts, nombre de communautés reliées par les nouveaux concepts (et groupes de nouveaux
  concepts), part d'arêtes inter-communautés, **stabilité sur plusieurs graines** (consensus) et
  **fenêtres temporelles multiples**. Sur données réelles on ajouterait des indicateurs de dynamique
  (vitesse d'arrivée des publications, âge moyen des concepts).
""")
md("""
## Conclusion

L'analyse des graphes de connaissances dynamiques combine des outils complémentaires :

* **la centralité** identifie les concepts importants (le Graphe de connaissances, hub et passeur ; GNN et
  Détection de communautés, passerelles) mais chaque mesure capte une notion différente d'importance ;
* **la connectivité** révèle les points de fragilité (4 points d'articulation, 7 ponts ; −43 %
  d'efficacité sans le hub) ;
* **Louvain et la modularité** font apparaître des thèmes cohérents (4 puis 5 communautés, Q ≈ 0,45–0,47)
  qui ne recoupent pas les catégories : la structure relationnelle apporte une information que
  l'étiquetage ne donne pas ;
* **le suivi temporel** (recouvrement, nouveautés, score d'émergence multi-fenêtres) détecte l'émergence
  du pôle **LLM & Graph RAG**, que ni la modularité ni la comparaison de deux snapshots consécutifs ne
  suffisent à mettre en évidence.

**Limites :** très petit graphe (30 nœuds) où un seul lien modifie fortement les mesures ; relations non
pondérées et dont le sens est ignoré dans la projection non orientée ; Louvain stochastique et sujet à la
limite de résolution ; snapshots discrets et cumulatifs (aucun concept ne disparaît) ; seuils de suivi et
d'émergence fixés par convention. Le rapport détaille ces points.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbf.write(nb, NB)
print("Notebook écrit :", NB)
