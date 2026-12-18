"""Construit le rapport final (HTML -> PDF via Chrome headless).

    python scripts/build_report.py
Les tableaux sont lus dans outputs/tables (produits par run_all.py) : les chiffres du rapport
sont donc exactement ceux calculés par le code.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "outputs" / "tables"
REP = ROOT / "report"
REP.mkdir(exist_ok=True)
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def tab(name):
    return pd.read_csv(T / f"{name}.csv")


def html_table(df: pd.DataFrame, cols: dict, fmt: dict | None = None, cls="") -> str:
    fmt = fmt or {}
    head = "".join(f"<th>{v}</th>" for v in cols.values())
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt and pd.notna(v) and v != "":
                v = fmt[c].format(v)
            elif isinstance(v, float) and pd.isna(v):
                v = "–"
            elif isinstance(v, float) and v.is_integer():
                v = int(v)
            elif isinstance(v, (bool,)) or str(v) in ("True", "False"):
                v = "oui" if str(v) == "True" else "non"
            cells.append(f"<td>{v}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def fig(name, caption, width="100%"):
    return (f'<figure><img src="../outputs/figures/{name}" style="width:{width}">'
            f"<figcaption>{caption}</figcaption></figure>")


f3 = "{:.3f}".format
F3 = "{:.3f}"
F2 = "{:.2f}"
P0 = "{:.0%}"

glob = tab("etape5_metriques_globales_snapshots")
ct = tab("etape2_centralites_snapshot1")
rem = tab("etape3_suppression_noeuds_snapshot1")
sp = tab("etape3_plus_courts_chemins_snapshot1")
c1, c2, c3 = (tab(f"etape4_communautes_snapshot{k}") for k in (1, 2, 3))
alt1 = tab("etape4_algorithmes_alternatifs_snapshot1")
ev = tab("etape6_evenements_communautes")
emer = tab("etape6_indicateurs_emergence")
grp = tab("etape6_groupes_nouveaux_concepts_ponts")
evo = tab("etape6_evolution_centralites")
stab = tab("etape5_stabilite_louvain_partitions")

glob_t = html_table(glob, {
    "snapshot": "Snapshot", "n_noeuds": "Concepts", "n_relations": "Relations", "n_aretes": "Arêtes (non or.)",
    "densite": "Densité", "degre_moyen": "Degré moyen", "n_communautes": "Communautés", "modularite": "Modularité Q",
    "partitions_distinctes_200_graines": "Partitions distinctes /200", "frequence_partition_retenue": "Fréq. partition retenue",
    "part_aretes_inter_communautes": "Arêtes inter-comm."},
    {"densite": F3, "degre_moyen": F2, "modularite": F3, "frequence_partition_retenue": P0,
     "part_aretes_inter_communautes": P0})

ct_t = html_table(ct, {
    "concept": "Concept", "categorie": "Catégorie", "degre": "Degré", "degree_centrality": "C<sub>D</sub>",
    "rang_degre": "Rang", "betweenness": "C<sub>B</sub>", "rang_intermediarite": "Rang",
    "closeness": "C<sub>C</sub>", "rang_proximite": "Rang"},
    {"degree_centrality": F3, "betweenness": F3, "closeness": F3}, cls="small")

rem_t = html_table(rem, {"concept": "Concept supprimé", "n_composantes": "Composantes", "taille_lcc": "Taille plus grande comp.",
                         "perte_efficacite_%": "Perte d'efficacité", "noeuds_detaches": "Concepts déconnectés"},
                   {"perte_efficacite_%": "{:.1f} %"})
sp_t = html_table(sp, {"source": "De", "cible": "À", "longueur": "Longueur", "chemin": "Plus court chemin"}, cls="small")

comm_cols = {"communaute": "Id", "theme": "Thème", "taille": "Taille", "concepts": "Concepts",
             "aretes_internes": "Arêtes int.", "aretes_sortantes": "Arêtes ext.", "categories": "Catégories"}
c1_t = html_table(c1, comm_cols, cls="small")
comm_cols2 = {"communaute": "Id", "theme": "Thème", "taille": "Taille", "concepts": "Concepts",
              "nouveaux_concepts": "Dont nouveaux"}
c2_t = html_table(c2.fillna(""), comm_cols2, cls="small")
c3_t = html_table(c3.fillna(""), comm_cols2, cls="small")
alt_t = html_table(alt1, {"algorithme": "Algorithme", "n_communautes": "Communautés", "modularite": "Q"}, {"modularite": F3})
ev_t = html_table(ev, {"transition": "Transition", "communaute": "Communauté", "nom": "Thème", "evenement": "Évènement",
                       "apports (concepts)": "Concepts venus de"}, cls="small")
em = emer.copy()
em["fenetre"] = em.apply(lambda r: f"S{r.snapshot} vs S{r.reference}", axis=1)
em_t = html_table(em, {"fenetre": "Fenêtre", "communaute": "Id", "nom": "Thème", "part_nouveaux_concepts": "N",
                       "part_nouvelles_aretes": "E", "jaccard_max": "J", "croissance": "Croiss.",
                       "score_emergence": "Score", "emergente": "Émergente"},
                  {"part_nouveaux_concepts": F2, "part_nouvelles_aretes": F2, "jaccard_max": F2,
                   "croissance": "{:+.0%}", "score_emergence": F2}, cls="small")
grp_t = html_table(grp, {"snapshot": "Snapshot", "groupe_nouveaux": "Groupe de nouveaux concepts",
                         "concepts_anciens_relies": "Concepts existants reliés",
                         "communautes_t-1_reliees": "Communautés de t-1 reliées", "pont": "Pont"}, cls="small")
evo_k = evo[evo["label"].isin(["Graphe de connaissances", "Détection de communautés", "Apprentissage auto.", "GNN",
                               "KG temporel", "Recherche sémantique", "LLM", "Graph RAG"])]
evo_t = html_table(evo_k, {"label": "Concept", "apparition": "Apparu en", "degre_S1": "Deg S1", "degre_S2": "Deg S2",
                           "degre_S3": "Deg S3", "betweenness_S1": "C<sub>B</sub> S1", "betweenness_S2": "C<sub>B</sub> S2",
                           "betweenness_S3": "C<sub>B</sub> S3", "participation_S3": "Particip. S3"},
                   {"degre_S1": "{:.0f}", "degre_S2": "{:.0f}", "degre_S3": "{:.0f}", "betweenness_S1": F3,
                    "betweenness_S2": F3, "betweenness_S3": F3, "participation_S3": F2}, cls="small")
llm_out = stab[(stab.snapshot == 3)]
share_llm = (llm_out["frequence_200_graines"] * llm_out["LLM_hors_communaute_KG"].astype(bool)).sum()

html = f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8">
<title>Graphes de connaissances dynamiques – Rapport</title>
<style>
@page {{ size: A4; margin: 17mm 16mm 18mm 16mm; }}
body {{ font-family: "Segoe UI", system-ui, sans-serif; font-size: 10.2pt; line-height: 1.45; color: #191919; }}
h1 {{ font-size: 20pt; margin: 0 0 4px; color: #0e3d7e; }}
h2 {{ font-size: 14pt; color: #0e3d7e; border-bottom: 1.5px solid #cce3fd; padding-bottom: 3px; margin-top: 22px;
      break-after: avoid; }}
h3 {{ font-size: 11.5pt; margin: 14px 0 4px; break-after: avoid; }}
p {{ margin: 5px 0 7px; text-align: justify; }}
.meta {{ color: #666; margin-bottom: 14px; }}
.abstract {{ background: #f4f8fd; border-left: 3px solid #257de0; padding: 8px 12px; margin: 10px 0 16px; }}
table {{ border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 8.8pt; break-inside: auto; }}
table.small {{ font-size: 8pt; }}
th {{ background: #eef4fc; text-align: left; padding: 3px 5px; border-bottom: 1px solid #c2c2c2; }}
td {{ padding: 2.5px 5px; border-bottom: 1px solid #e7e7e7; vertical-align: top; }}
tr {{ break-inside: avoid; }}
figure {{ margin: 8px 0 12px; text-align: center; break-inside: avoid; }}
figcaption {{ font-size: 8.6pt; color: #666; margin-top: 3px; }}
code {{ font-family: Consolas, monospace; font-size: 9pt; background: #f4f4f4; padding: 0 3px; }}
ul {{ margin: 4px 0 8px; padding-left: 20px; }} li {{ margin: 2px 0; }}
.key {{ background: #fff8e6; border-left: 3px solid #f2a600; padding: 6px 10px; margin: 8px 0; }}
.pb {{ break-before: page; }}
</style></head><body>

<h1>Graphes de connaissances dynamiques et détection de communautés émergentes</h1>
<div class="meta">ING5 Data/IA – ECE 2026/2027 – Projet Graph Analytics (Dr. Nisrine Zougagh)<br>
<b>Alexander Reshotkin, Romain Mallet</b> – décembre 2026</div>

<div class="abstract"><b>Résumé.</b> Nous construisons avec NetworkX un graphe de connaissances de 20 concepts
d'intelligence artificielle, puis ses deux évolutions (25 et 30 concepts). Les centralités désignent le
<i>Graphe de connaissances</i> comme hub et passeur principal (intermédiarité 0,62), dont la suppression coupe le
réseau en 4 composantes. Louvain identifie 4 communautés thématiques (Q = 0,450) qui ne recoupent pas les
catégories fournies. Sur les trois snapshots, la modularité reste presque constante (0,450 / 0,465 / 0,461)
alors qu'une nouvelle communauté <b>« LLM &amp; Graph RAG »</b> naît puis se consolide. Nous proposons un score
d'émergence multi-fenêtres (nouveauté des concepts et des relations, dissimilarité avec les communautés
passées) qui la détecte (score 0,90 entre S1 et S3) et montrons que la modularité seule n'y suffit pas.</div>

<h2>1. Données et méthodologie</h2>
<h3>1.1 Jeu de données structuré</h3>
<p>Les concepts et relations du sujet sont stockés dans <code>data/concepts.csv</code> (identifiant, libellé,
libellé court, catégorie, snapshot d'apparition) et <code>data/relations.csv</code> (source, relation, cible,
snapshot). L'usage d'identifiants <code>C1…C30</code> lève les ambiguïtés de libellé du sujet (« Regroupement »
/ « Regroupement (Clustering) », « Grands modèles de langage » / « … (LLM) »). Le chargement vérifie l'unicité
des identifiants, l'existence des extrémités de chaque relation et l'absence de doublons. Le snapshot <i>k</i>
contient tous les éléments apparus jusqu'à <i>k</i> (les snapshots sont cumulatifs).</p>

<h3>1.2 Modélisation</h3>
<ul>
<li><b>Graphe de connaissances :</b> <code>nx.DiGraph</code> ; nœud = concept (attributs : libellé, catégorie,
apparition) ; arc = relation sémantique (attributs : prédicat, apparition). Il est exporté en GraphML.</li>
<li><b>Graphe d'analyse :</b> projection non orientée. Une relation rapproche deux concepts quel que soit
son sens de lecture ; c'est aussi le cadre de Louvain et des mesures demandées. Les deux relations
<i>Détection de communautés → utilise → Modularité</i> et <i>Modularité → évalue → Détection de communautés</i>
deviennent une seule arête de <b>poids 2</b> : le snapshot 1 compte 24 relations mais 23 arêtes.</li>
<li><b>Centralités et chemins</b> sont calculés sans pondération (chaque relation = distance 1) ;
<b>Louvain et la modularité</b> utilisent le poids.</li>
<li><b>Louvain</b> étant stochastique, il est exécuté avec 200 graines ; on retient la partition de
modularité maximale (à égalité, la plus fréquente) et on rapporte sa fréquence.</li>
</ul>

<h3>1.3 Implémentation</h3>
<p>Le projet Python est organisé en package (<code>kg/data.py</code>, <code>centrality.py</code>,
<code>connectivity.py</code>, <code>communities.py</code>, <code>viz.py</code>). <code>run_all.py</code> exécute
les six étapes et écrit 16 figures, 28 tableaux CSV et un résumé JSON dans <code>outputs/</code> ; le notebook
<code>Reshotkin_Mallet_Graphes_Connaissances_Dynamiques.ipynb</code> présente chaque étape avec ses
interprétations. Les positions des nœuds sont figées (<code>data/layout.json</code>) pour que les trois
snapshots soient visuellement comparables. Sur les figures, la couleur encode la catégorie (ou la communauté)
et la forme du nœud encode la catégorie, pour rester lisible en niveaux de gris et pour les daltoniens.</p>

{glob_t}
<p style="font-size:8.6pt;color:#666">Tableau 1 – Vue d'ensemble des trois snapshots.</p>

<h2>2. Étape 1 – Construction du graphe</h2>
{fig("01_graphe_snapshot1_categories.png", "Figure 1 – Graphe de connaissances, snapshot 1 (couleur et forme = catégorie, étiquettes = relations).", "88%")}
<ul>
<li><b>Taille :</b> 20 concepts, 24 relations orientées (23 arêtes non orientées) ; densité 0,12, degré moyen 2,3.</li>
<li><b>Catégories les plus représentées :</b> <i>Domaine</i> (7) et <i>Méthode</i> (6), puis <i>Technologie</i> (3) ;
<i>Mesure</i>, <i>Algorithme</i>, <i>Concept</i> et <i>Application</i> n'ont qu'un concept. Le prédicat dominant est
<i>utilise</i> (14 relations sur 24), devant <i>favorise</i> (4) et <i>inclut</i> (3).</li>
<li><b>Nœuds isolés :</b> aucun.</li>
<li><b>Concepts reliant plusieurs domaines :</b> <i>Graphe de connaissances</i> (8 voisins appartenant à 4
catégories : IA, XAI, recommandation, web sémantique, TALN par l'extraction d'information, analyse de réseaux),
<i>Détection de communautés</i> (réseaux sociaux, clustering, GNN, modularité, Louvain) et <i>Apprentissage
automatique</i> (IA, apprentissage profond, TALN, Big Data).</li>
</ul>

<h2>3. Étape 2 – Centralité</h2>
<p>Degré <i>C<sub>D</sub>(v) = deg(v)/(n−1)</i> ; intermédiarité <i>C<sub>B</sub>(v)</i> = part normalisée des plus
courts chemins passant par <i>v</i> ; proximité <i>C<sub>C</sub>(v) = (n−1)/Σ<sub>u</sub> d(v,u)</i>.</p>
{ct_t}
<p style="font-size:8.6pt;color:#666">Tableau 2 – Tableau comparatif des centralités (snapshot 1), trié par degré.</p>
{fig("02_centralites_top10.png", "Figure 2 – Les 10 concepts les plus centraux selon chaque mesure.")}
{fig("03_centralites_graphe.png", "Figure 3 – Taille ∝ degré, couleur ∝ intermédiarité.", "72%")}
<ul>
<li><b>Degré :</b> <i>Graphe de connaissances</i> (8) domine, devant <i>Détection de communautés</i> (5),
<i>Apprentissage automatique</i> (4) et <i>TALN</i> (3).</li>
<li><b>Rôle de liaison :</b> 62 % des plus courts chemins passent par le <i>Graphe de connaissances</i> ;
suivent <i>Détection de communautés</i> (0,31), <i>GNN</i> (0,23 avec seulement 2 voisins : c'est la passerelle
entre graphes de connaissances et analyse de réseaux) et <i>Apprentissage automatique</i> (0,22).</li>
<li><b>Les trois mesures concordent-elles ?</b> Partiellement. Le hub est 1<sup>er</sup> partout et GNN et
Détection de communautés sont dans les trois top-5. Degré et intermédiarité sont très corrélés (Spearman
ρ = 0,86) ; la proximité l'est moins (ρ ≈ 0,66–0,69) car elle favorise les nœuds <i>situés au centre</i> (GNN,
IA, Analyse de centralité) et pénalise le TALN (4<sup>e</sup> en degré, 11<sup>e</sup> en proximité), dont les
voisins sont redondants avec le hub.</li>
<li><b>Organisation des connaissances :</b> une structure <b>en étoile autour d'une technologie fédératrice</b>
(le graphe de connaissances), complétée par quelques concepts-passerelles peu connectés mais stratégiques.
Les domaines généraux (IA, ML) ne sont pas les plus centraux de ce corpus.</li>
</ul>

<h2>4. Étape 3 – Connectivité</h2>
<p>Le graphe est <b>connexe</b> (une composante de 20 nœuds, diamètre 6, distance moyenne 2,9, efficacité
globale 0,43). En lecture orientée, il est faiblement connexe mais quasi acyclique : 19 composantes
fortement connexes, la seule boucle étant <i>Détection de communautés ⇄ Modularité</i>. Les relations
décrivent une hiérarchie d'usage plutôt que des échanges réciproques, ce qui justifie la lecture non orientée.</p>
{fig("04_connectivite_articulations_ponts.png", "Figure 4 – Points d'articulation (losanges) et ponts (traits épais).", "68%")}
<p><b>4 points d'articulation</b> (Graphe de connaissances, Détection de communautés, Apprentissage automatique,
Web sémantique) et <b>7 ponts</b>. Six ponts mènent à une feuille (Ontologie, Louvain, Modularité, XAI,
Recommandation, Apprentissage profond) ; seul <i>Graphe de connaissances – Web sémantique</i> sépare deux
sous-graphes non triviaux.</p>
{sp_t}
<p style="font-size:8.6pt;color:#666">Tableau 3 – Exemples de plus courts chemins (snapshot 1).</p>
{rem_t}
<p style="font-size:8.6pt;color:#666">Tableau 4 – Impact de la suppression d'un concept (efficacité globale de référence 0,430).</p>
{fig("05_impact_suppression.png", "Figure 5 – Impact de la suppression de chaque concept candidat.", "92%")}
<ul>
<li><b>Que se passe-t-il quand on supprime un concept important ?</b> Sans le <i>Graphe de connaissances</i>, le
réseau éclate en 4 composantes (Web sémantique + Ontologie, Recommandation et XAI isolés) et perd 43 % de son
efficacité. Sans <i>Détection de communautés</i>, Modularité et Louvain sont isolés (−19 %). Supprimer <i>GNN</i>
ne déconnecte rien (un autre chemin passe par l'Analyse de centralité) mais allonge les chemins (−4 %).</li>
<li><b>Attaque ciblée :</b> en supprimant successivement les 5 concepts les plus intermédiaires, la plus
grande composante passe de 20 à 3 concepts. Le réseau est robuste aux suppressions aléatoires (beaucoup de
feuilles) mais fragile face à une attaque ciblée, signature d'un réseau centralisé.</li>
<li><b>Concepts essentiels à la connectivité :</b> les quatre points d'articulation, et d'abord le graphe de
connaissances. Au fil des snapshots, <i>Apprentissage automatique</i> cesse d'être un point d'articulation
(dès S2, la chaîne Apprentissage profond → Transformer → LLM → KG crée un cycle) et les ponts passent de 7 à 4 :
<b>les nouvelles connaissances rendent le réseau plus redondant</b>.</li>
</ul>

<h2>5. Étape 4 – Communautés et modularité (snapshot 1)</h2>
{fig("06_communautes_snapshot1.png", "Figure 6 – Communautés de Louvain du snapshot 1 (couleur = communauté, forme = catégorie).", "72%")}
{c1_t}
<p style="font-size:8.6pt;color:#666">Tableau 5 – Composition des 4 communautés (Q = 0,450 ; partition obtenue par 77 % des 200 graines).</p>
<ul>
<li><b>Thèmes :</b> K1 la chaîne <i>données → apprentissage</i> ; K2 la <i>construction et les usages des graphes de
connaissances</i> (extraction d'entités et de relations par le TALN, recommandation, explicabilité) ; K3 la
<i>boîte à outils d'analyse de réseaux</i> ; K4 le <i>web sémantique</i>, accroché au reste par un pont.</li>
<li><b>Correspondance avec les catégories :</b> non. Chaque communauté mélange domaines, méthodes et
technologies (NMI = 0,35, ARI ≈ 0,05). Une partition « par catégorie » aurait une modularité <i>négative</i>
(−0,02) : les catégories regroupent des concepts de même <i>nature</i>, les communautés des concepts qui
<i>travaillent ensemble</i>.</li>
<li><b>Signification de Q = 0,450 :</b> 74 % des arêtes sont internes aux communautés, nettement plus que pour un
graphe aléatoire de mêmes degrés. Au-delà de 0,3 on parle usuellement de structure communautaire marquée ;
sur un graphe de 20 nœuds peu dense, il faut toutefois relativiser (même un graphe aléatoire peu dense peut
atteindre une modularité élevée).</li>
<li><b>Robustesse :</b> l'algorithme glouton CNM retrouve exactement la même partition (Q = 0,450), la
propagation d'étiquettes une partition voisine (Q = 0,400). Une résolution γ &lt; 1 donne 3 communautés, γ &gt; 1
en donne 6 à 7, moins modulaires.</li>
</ul>
{alt_t}

<h2 class="pb">6. Étape 5 – Graphe de connaissances dynamique</h2>
{fig("08_trois_snapshots_categories.png", "Figure 7 – Les trois snapshots (positions identiques ; nouveaux concepts entourés, nouvelles relations en pointillés).")}
{fig("09_communautes_trois_snapshots.png", "Figure 8 – Communautés de Louvain de chaque snapshot (la couleur suit l'identifiant de la communauté dans le temps).")}
{fig("10_metriques_globales.png", "Figure 9 – Évolution des métriques globales.", "90%")}
<h3>Communautés des snapshots 2 et 3</h3>
{c2_t}
<p style="font-size:8.6pt;color:#666">Tableau 6 – Snapshot 2 (Q = 0,465).</p>
{c3_t}
<p style="font-size:8.6pt;color:#666">Tableau 7 – Snapshot 3 (Q = 0,461).</p>
<ul>
<li><b>Évolution du graphe :</b> 20 → 25 → 30 concepts, 24 → 32 → 42 relations. Le degré moyen augmente
(2,30 → 2,73) mais la densité baisse (0,12 → 0,09) : le graphe croît <b>par la périphérie</b>. Le diamètre (6) et
la distance moyenne (≈ 2,9) restent stables.</li>
<li><b>Nouveaux concepts :</b> S2 apporte Transformer, LLM, KG embeddings, Recherche sémantique et Recherche
d'information ; S3 apporte Graph RAG, Applications de Graph RAG, Complétion de KG, KG temporel et
Recommandation explicable. Six des dix sont reliés directement au Graphe de connaissances, les quatre autres
sont à distance 2.</li>
<li><b>Nouvelles communautés ou renforcement ?</b> Les deux. En S2, une communauté <b>nouvelle</b> (K5 « Apprentissage
profond &amp; LLM ») se détache de K1 ; K2 se réorganise autour de la recherche sémantique ; le hub rejoint le web
sémantique, la recommandation, XAI et les embeddings (K4). En S3, les nouveaux concepts <b>renforcent</b> des
communautés existantes (Complétion de KG et Recommandation explicable → K4, KG temporel → K3, Graph RAG → K5).</li>
<li><b>Communautés qui gagnent en importance :</b> K4, celle du hub (2 → 6 → 8 concepts), et K5, devenue un pôle
autonome LLM / Graph RAG. K3 (analyse de réseaux) est la plus stable.</li>
<li><b>Concepts centraux dans plusieurs domaines :</b> le Graphe de connaissances passe de 8 à 14 voisins, son
intermédiarité de 0,62 à 0,73 et son coefficient de participation (dispersion de ses voisins entre communautés)
de 0,66 à 0,76 : il est relié à <b>toutes</b> les communautés.</li>
<li><b>Modularité :</b> 0,450 → 0,465 → 0,461, presque constante alors que la structure change nettement.</li>
<li><b>Stabilité :</b> en S2, deux partitions ont exactement la même modularité (66 % / 34 % des graines) ; en S3,
8 partitions distinctes apparaissent (Q de 0,452 à 0,461). Les frontières varient, mais dans
{share_llm:.1%} des exécutions de S3 le LLM est dans une communauté distincte de celle du Graphe de
connaissances : la naissance d'un pôle LLM est robuste à l'aléa de Louvain.</li>
</ul>

<h2 class="pb">7. Étape 6 – Communautés émergentes</h2>
<h3>7.1 Suivi des communautés</h3>
<p>La communauté <i>D</i> de <i>t</i> hérite de l'identifiant de <i>C</i> (snapshot <i>t−1</i>) si au moins la moitié
des membres de <i>C</i> sont dans <i>D</i> (<i>rétention</i> |C∩D|/|C| ≥ 0,5) ; sinon <i>D</i> est une
<b>naissance</b>. On qualifie aussi la croissance, la contraction, la fusion (≥ 2 prédécesseurs) et l'<b>absorption</b>
(D reçoit ≥ 2 concepts d'une autre communauté). Les matrices de recouvrement et de Jaccard sont dans
<code>outputs/tables/etape6_recouvrement_*.md</code>.</p>
{ev_t}
<p style="font-size:8.6pt;color:#666">Tableau 8 – Évènements détectés entre snapshots.</p>
{fig("11_evolution_communautes_flux.png", "Figure 10 – Flux de concepts entre communautés (largeur = nombre de concepts ; gris = nouveaux concepts).", "92%")}
<p>Entre S1 et S2, la part d'arêtes inter-communautés passe de 26 % à 32 %, et le nombre de paires de communautés
reliées passe de 4 (S1) à 8 (S3) : les communautés deviennent <b>plus interconnectées</b>, principalement par K4.
Aucune fusion complète n'est observée ; on observe en revanche deux absorptions (K4 absorbe le hub de K2 en S2 ;
K1 récupère IA et ML de K5 en S3).</p>

<h3>7.2 Centralité des nouveaux concepts</h3>
{evo_t}
{fig("12_evolution_centralites.png", "Figure 11 – Évolution de la centralité de concepts choisis.", "95%")}
<p>Le hub renforce sa domination (attachement préférentiel), tandis que les anciennes passerelles perdent de
l'intermédiarité (GNN 0,23 → 0,10 ; Apprentissage automatique 0,22 → 0,13) car de nouveaux chemins les
contournent. Les nouveaux concepts entrent en périphérie (degré 2) ; ceux qui attirent des relations gagnent
en degré et en participation (Recherche sémantique : participation 0,50 → 0,67). <i>KG temporel</i> entre
directement dans le top 5 de l'intermédiarité (0,10) car il crée un raccourci entre le hub et la Détection de
communautés.</p>

<h3>7.3 Concepts qui relient des domaines auparavant distincts</h3>
{grp_t}
<p style="font-size:8.6pt;color:#666">Tableau 9 – Groupes connexes de nouveaux concepts et communautés de t−1 qu'ils relient.</p>
<p>Oui, un nouveau concept peut connecter deux communautés auparavant distinctes : <b>Graph RAG</b> relie le pôle
LLM (K5) au graphe de connaissances (K4) et, avec ses applications, à la recherche sémantique (K2) : <b>trois</b>
communautés. <b>KG temporel</b> relie K4 et K3. En S2, aucun nouveau concept pris isolément ne fait le pont, mais
la <b>chaîne Transformer → LLM</b> relie l'apprentissage profond (K1) au graphe de connaissances (K2). Il faut
donc raisonner sur les <i>groupes</i> de nouveaux concepts, pas seulement nœud par nœud.</p>

<h3>7.4 Stratégie de détection automatique</h3>
<p>Pour chaque communauté <i>D</i> du snapshot <i>t</i>, comparée à un snapshot de référence <i>t<sub>ref</sub></i> :
<b>N</b> = part de concepts apparus après <i>t<sub>ref</sub></i> ; <b>E</b> = part de ses arêtes internes apparues
après <i>t<sub>ref</sub></i> ; <b>J</b> = Jaccard maximal avec une communauté de <i>t<sub>ref</sub></i> ; plus la
croissance et la variation d'intermédiarité. <b>Score = (N + E + (1 − J)) / 3</b> ; <i>D</i> est déclarée
<b>émergente</b> si score ≥ 0,5 et N ≥ 1/3. Le score est calculé sur une <b>fenêtre courte</b> (<i>t</i> vs
<i>t−1</i>) et une <b>fenêtre longue</b> (<i>t</i> vs <i>t−2</i>).</p>
{em_t}
<p style="font-size:8.6pt;color:#666">Tableau 10 – Indicateurs et score d'émergence (N : nouveaux concepts, E : nouvelles arêtes internes, J : Jaccard max).</p>
{fig("13_scores_emergence.png", "Figure 12 – Scores d'émergence pour les trois fenêtres.")}
<div class="key"><b>Résultat principal.</b> En fenêtre courte, K5 est émergente en S2 (0,51), puis passe juste sous le
seuil en S3 (0,49) car elle conserve 3 de ses 5 membres. En fenêtre longue (S3 vs S1), <b>K5 « LLM &amp; Graph RAG »
obtient 0,90</b> (80 % de concepts nouveaux, 100 % d'arêtes internes nouvelles) : c'est la communauté émergente
majeure. K4 (embeddings, complétion, recommandation explicable) est émergente en fenêtre longue (0,57) et K2
(recherche sémantique) l'est dès S2 (0,51). Une émergence <b>progressive</b> échappe à la comparaison de deux
snapshots consécutifs : il faut plusieurs échelles de temps.</div>

<h3>7.5 Réponses aux questions de l'étape 6</h3>
<ul>
<li><b>Nouvelles communautés :</b> K5 (Apprentissage profond &amp; LLM, puis LLM &amp; Graph RAG), née en S2 et
consolidée en S3 ; K2 refondée autour de la recherche sémantique en S2.</li>
<li><b>Concepts qui contribuent le plus :</b> Transformer et LLM (fondateurs), Graph RAG et ses applications
(qui ancrent K5 sur le KG et la recherche sémantique), Recherche sémantique (jonction K2/K4/K5).</li>
<li><b>Un nouveau concept peut-il relier deux communautés distinctes ?</b> Oui : Graph RAG (K4–K5, et K2 avec ses
applications), KG temporel (K3–K4).</li>
<li><b>Évolution de la centralité :</b> entrée en périphérie, puis croissance pour les concepts qui attirent des
relations ; renforcement du hub ; érosion des anciennes passerelles.</li>
<li><b>La modularité suffit-elle ?</b> Non. Elle mesure la qualité <i>globale</i> d'une partition à un instant donné :
quasi constante (0,450 / 0,465 / 0,461) alors qu'une communauté naît. Elle ignore l'identité des communautés dans
le temps, la nouveauté de leur contenu et la stabilité de la partition. Une hausse de Q peut même provenir d'un
simple découpage différent.</li>
<li><b>Indicateurs supplémentaires :</b> recouvrement/Jaccard entre snapshots, part de nouveaux concepts et de
nouvelles relations internes, croissance, centralité et coefficient de participation des nouveaux concepts,
nombre de communautés reliées par des (groupes de) nouveaux concepts, part d'arêtes inter-communautés,
stabilité sur plusieurs graines (partition de consensus) et fenêtres temporelles multiples. Sur données
réelles : vitesse d'apparition des publications ou citations, âge moyen des concepts, persistance sur plusieurs
périodes.</li>
</ul>

<h2>8. Limites de l'approche</h2>
<ul>
<li><b>Taille du graphe :</b> 20 à 30 nœuds. Une seule relation suffit à déplacer un concept d'une communauté à
l'autre ou à modifier fortement l'intermédiarité ; les valeurs de modularité sont élevées « par construction » sur
des graphes si petits et peu denses.</li>
<li><b>Projection non orientée et non pondérée :</b> on perd le sens (« A inclut B » ≠ « B inclut A ») et la nature
des prédicats (inclut, utilise, favorise ont le même poids). Des variantes orientées (PageRank, Infomap, Leiden
orienté) ou pondérées par type de relation seraient pertinentes.</li>
<li><b>Louvain :</b> stochastique (plusieurs partitions de modularité égale en S2), limite de résolution (petites
communautés absorbées), communautés parfois mal connectées (problème corrigé par Leiden). Chaque snapshot est
partitionné indépendamment : les changements de frontières peuvent venir de l'algorithme plutôt que des
données. Des méthodes dynamiques (lissage temporel, partitions de consensus) réduiraient ce bruit.</li>
<li><b>Suivi et score d'émergence :</b> seuils conventionnels (rétention 0,5, score 0,5, N ≥ 1/3) ; le cas K5 en
fenêtre courte (0,49) montre la fragilité d'une décision binaire. Il vaudrait mieux suivre le score dans le
temps et calibrer les seuils sur des données annotées.</li>
<li><b>Snapshots :</b> trois états discrets, cumulatifs (aucun concept ni relation ne disparaît), sans date ni
volume : on ne mesure ni la vitesse d'émergence ni le déclin de thèmes. Les noms de thèmes sont attribués par
des règles explicites (<code>THEME_RULES</code>) qui n'influencent pas le calcul.</li>
<li><b>Données :</b> le jeu est fourni et construit manuellement ; son contenu détermine la centralité du hub (le
sujet est centré sur les graphes de connaissances). Sur un corpus réel, il faudrait extraire concepts et relations
automatiquement (reconnaissance d'entités, extraction de relations), avec le bruit que cela implique.</li>
</ul>

<h2>9. Conclusion générale</h2>
<p><b>Comment l'analyse des graphes de connaissances dynamiques permet-elle d'identifier les concepts importants,
de comprendre l'organisation des connaissances et de détecter l'émergence de nouvelles communautés ?</b></p>
<p>Chaque famille d'outils éclaire une facette différente. <b>Les centralités</b> identifient les concepts
importants, mais « important » a plusieurs sens : le degré repère les concepts très connectés, l'intermédiarité
les passeurs (le Graphe de connaissances, mais aussi les GNN avec seulement deux voisins), la proximité les
concepts centraux dans l'espace. Leur apport est d'objectiver l'intuition ; leur limite est leur sensibilité à la
taille et au contenu du graphe, et leur caractère statique. <b>La connectivité</b> (points d'articulation, ponts,
suppressions ciblées) révèle la fragilité d'une organisation centralisée : sans le hub, le réseau éclate en quatre
morceaux. Elle montre aussi que les nouvelles connaissances rendent le réseau plus redondant (7 → 4 ponts).
<b>Louvain et la modularité</b> font émerger des thèmes cohérents qui ne recoupent pas les catégories : la structure
relationnelle est une information propre. Mais la modularité ne juge qu'une partition à un instant donné, et Louvain
est instable sur de petits graphes. Enfin, <b>l'analyse temporelle</b> (suivi par recouvrement, évènements, centralité
et rôle de pont des nouveaux concepts, score d'émergence multi-fenêtres) met en évidence la naissance puis la
consolidation du pôle <b>« LLM &amp; Graph RAG »</b>, porté par Transformer, LLM et Graph RAG et rattaché au hub par
ce dernier. Ni la modularité, presque constante, ni une comparaison limitée à deux snapshots consécutifs ne
suffisaient à le voir. La détection d'émergence demande donc de <b>combiner</b> mesures structurelles,
suivi d'identité des communautés et plusieurs échelles de temps.</p>

<h2>Annexe – Livrables et reproductibilité</h2>
<ul>
<li><code>data/</code> : jeu de données structuré (concepts, relations, positions figées) ;
<code>outputs/graphs/</code> : les trois snapshots en GraphML (ouvrables dans Gephi).</li>
<li><code>kg/</code> : code ; <code>run_all.py</code> : exécution complète (≈ 1 min) ;
<code>scripts/build_notebook.py</code>, <code>scripts/build_report.py</code> : notebook et rapport.</li>
<li><code>outputs/figures/</code> : 16 figures (dont les trois représentations des snapshots
<code>01_…</code>, <code>07_…snapshot2</code>, <code>07_…snapshot3</code>) ; <code>outputs/tables/</code> : 28 tableaux
(centralités, connectivité, communautés par snapshot, stabilité de Louvain, évolution, émergence).</li>
<li>Environnement : Python 3.12, NetworkX 3.7, pandas, matplotlib, scikit-learn (<code>requirements.txt</code>).</li>
</ul>
</body></html>"""

out_html = REP / "rapport.html"
out_html.write_text(html, encoding="utf-8")
pdf = REP / "Reshotkin_Mallet_Rapport_Graphes_Connaissances_Dynamiques.pdf"
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", out_html.as_uri()], check=True, capture_output=True, timeout=180)
print("Rapport :", pdf, f"({pdf.stat().st_size // 1024} Ko)")
