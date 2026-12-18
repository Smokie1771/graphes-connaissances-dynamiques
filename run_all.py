"""Exécute l'ensemble du projet (étapes 1 à 6) et écrit tous les résultats dans outputs/.

    python run_all.py

Sorties :
    outputs/figures/*.png   figures du rapport
    outputs/tables/*.csv    tableaux de résultats (et *.md pour lecture rapide)
    outputs/graphs/*.graphml  les trois snapshots (ouvrables dans Gephi)
    outputs/results.json    chiffres clés (repris dans le rapport)
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd

from kg import centrality as cen
from kg import communities as com
from kg import connectivity as con
from kg import viz
from kg.data import ROOT, build_all_snapshots, load_dataset, to_undirected

OUT = ROOT / "outputs"
FIG, TAB, GRA = OUT / "figures", OUT / "tables", OUT / "graphs"
for d in (FIG, TAB, GRA):
    d.mkdir(parents=True, exist_ok=True)

R: dict = {}  # résultats clés -> results.json


def save(df: pd.DataFrame, name: str, floatfmt=".3f"):
    df.to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8-sig")
    (TAB / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=floatfmt), encoding="utf-8")


def lab(U, n):
    return U.nodes[n]["label"]


# =========================================================================== #
# Étape 1 – Construction du graphe de connaissances                           #
# =========================================================================== #
concepts, relations = load_dataset()
S = build_all_snapshots()
U = {k: to_undirected(G) for k, G in S.items()}
for k, G in S.items():
    H = G.copy()
    for _, d in H.nodes(data=True):
        d["apparition"] = int(d["apparition"])
    nx.write_graphml(H, GRA / f"snapshot_{k}.graphml")

pos = viz.fixed_layout(U[3])
G1, U1 = S[1], U[1]
cat_counts = Counter(nx.get_node_attributes(G1, "categorie").values())
rel_counts = Counter(nx.get_edge_attributes(G1, "relation").values())
multi = [(u, v, d["relations"]) for u, v, d in U1.edges(data=True) if d["weight"] > 1]

# concepts reliant plusieurs domaines : voisins appartenant à >= 2 catégories différentes
# et intermédiarité > 0 (le concept est sur des chemins entre d'autres concepts)
btw1 = nx.betweenness_centrality(U1)
cross = []
for n in G1:
    cats = {G1.nodes[v]["categorie"] for v in U1.neighbors(n)}
    doms = sorted({lab(U1, v) for v in U1.neighbors(n) if G1.nodes[v]["categorie"] == "Domaine"})
    cross.append({"id": n, "concept": G1.nodes[n]["concept"], "categorie": G1.nodes[n]["categorie"],
                  "degre": U1.degree(n), "categories_voisines": len(cats),
                  "domaines_voisins": ", ".join(doms), "intermediarite": btw1[n]})
cross = pd.DataFrame(cross).sort_values(["categories_voisines", "intermediarite"], ascending=False)
save(cross, "etape1_concepts_transverses")

R["etape1"] = {
    "n_noeuds": G1.number_of_nodes(), "n_relations_orientees": G1.number_of_edges(),
    "n_aretes_non_orientees": U1.number_of_edges(),
    "paires_multi_relations": [(lab(U1, u), lab(U1, v), r) for u, v, r in multi],
    "categories": dict(cat_counts.most_common()), "types_relations": dict(rel_counts.most_common()),
    "noeuds_isoles": list(nx.isolates(U1)),
    "degre_moyen": 2 * U1.number_of_edges() / U1.number_of_nodes(),
    "densite": nx.density(U1),
}
viz.figure_snapshot(G1, pos, FIG / "01_graphe_snapshot1_categories.png",
                    "Graphe de connaissances – snapshot 1 (20 concepts, 24 relations sémantiques)")
for k in (2, 3):
    viz.figure_snapshot(S[k], pos, FIG / f"07_graphe_snapshot{k}_categories.png",
                        f"Graphe de connaissances – snapshot {k} ({S[k].number_of_nodes()} concepts, "
                        f"{S[k].number_of_edges()} relations ; nouveautés en gras / pointillés)")

# =========================================================================== #
# Étape 2 – Centralités                                                       #
# =========================================================================== #
ct = cen.centrality_table(U1)
ct.insert(1, "label", [lab(U1, n) for n in ct["id"]])
save(ct, "etape2_centralites_snapshot1")
agree = cen.rank_agreement(ct, k=5)
dd = cen.directed_degrees(G1)
save(dd, "etape2_degres_orientes_snapshot1")
R["etape2"] = {
    "top5": {m: [lab(U1, n) for n in ct.nlargest(5, m)["id"]] for m in
             ("degree_centrality", "betweenness", "closeness")},
    "spearman": agree["spearman"], "top5_commun": [lab(U1, n) for n in agree["top_k_commun"]],
    "valeurs_top": ct.head(6)[["label", "degre", "degree_centrality", "betweenness", "closeness"]]
    .to_dict(orient="records"),
}
viz.figure_centrality_bars(ct, FIG / "02_centralites_top10.png")
viz.figure_centrality_graph(U1, pos, btw1, nx.degree_centrality(U1), FIG / "03_centralites_graphe.png",
                            "Concepts centraux – snapshot 1")

# =========================================================================== #
# Étape 3 – Connectivité                                                      #
# =========================================================================== #
conn = {k: con.components_summary(U[k], S[k]) for k in (1, 2, 3)}
arts, bridges = con.articulation_and_bridges(U1)
pairs = [("C20", "C10"), ("C12", "C18"), ("C19", "C16"), ("C3", "C9"), ("C13", "C17"), ("C1", "C12")]
sp = con.shortest_paths(U1, pairs)
save(sp, "etape3_plus_courts_chemins_snapshot1")
sp3 = con.shortest_paths(U[3], pairs + [("C22", "C18"), ("C27", "C10"), ("C30", "C26")])
save(sp3, "etape3_plus_courts_chemins_snapshot3")
top_btw = list(ct.nlargest(5, "betweenness")["id"])
cand = sorted(set(arts) | set(top_btw), key=lambda x: int(x[1:]))
rem = con.removal_impact(U1, cand)
rem.insert(1, "label", [lab(U1, n) for n in rem["id"]])
save(rem, "etape3_suppression_noeuds_snapshot1")
attack = con.targeted_attack(U1, list(ct.sort_values("betweenness", ascending=False)["id"][:5]))
save(attack, "etape3_attaque_ciblee_snapshot1")
conn_tab = pd.DataFrame([{"snapshot": k, **{kk: v for kk, v in c.items()
                                            if kk not in ("plus_grande_composante", "cycles_orientes")}}
                         for k, c in conn.items()])
save(conn_tab, "etape3_connectivite_globale")
arts_k = {k: con.articulation_and_bridges(U[k]) for k in (1, 2, 3)}
R["etape3"] = {
    "global": conn,
    "points_articulation": [lab(U1, n) for n in arts],
    "ponts": [(lab(U1, a), lab(U1, b)) for a, b in bridges],
    "articulations_par_snapshot": {k: [lab(U[k], n) for n in v[0]] for k, v in arts_k.items()},
    "n_ponts_par_snapshot": {k: len(v[1]) for k, v in arts_k.items()},
    "ponts_par_snapshot": {k: [(lab(U[k], a), lab(U[k], b)) for a, b in v[1]] for k, v in arts_k.items()},
}
viz.figure_connectivity(U1, pos, arts, bridges, FIG / "04_connectivite_articulations_ponts.png",
                        "Points d'articulation et ponts – snapshot 1")
viz.figure_removal(rem, U1.number_of_nodes(), FIG / "05_impact_suppression.png",
                   "Impact de la suppression d'un concept – snapshot 1")

# =========================================================================== #
# Étapes 4 & 5 – Louvain et modularité sur chaque snapshot                    #
# =========================================================================== #
louv = {k: com.louvain_best(U[k]) for k in (1, 2, 3)}
parts = {}
events = {}
next_id = 1
prev, prev_ids = None, None
for k in (1, 2, 3):
    comms = louv[k]["communities"]
    if prev is None:
        ids = [f"K{i + 1}" for i in range(len(comms))]
        next_id = len(comms) + 1
    else:
        ids, ev, next_id = com.track(prev, comms, prev_ids, next_id)
        events[k] = ev
    names = [com.theme_name(U[k], c) for c in comms]
    parts[k] = (comms, ids, names, louv[k]["modularity"])
    prev, prev_ids = comms, ids

for k in (1, 2, 3):
    comms, ids, names, q = parts[k]
    desc = com.describe_communities(U[k], comms, ids)
    desc.insert(1, "theme", names)
    save(desc, f"etape4_communautes_snapshot{k}")
    alt = com.alternative_algorithms(U[k])
    save(alt, f"etape4_algorithmes_alternatifs_snapshot{k}")

alt_rows = []
for k in (1, 2, 3):
    for rank, (p, f, q) in enumerate(louv[k]["toutes_partitions"], 1):
        alt_rows.append({"snapshot": k, "rang": rank, "frequence_200_graines": f, "modularite": q,
                         "retenue": p == com._canon(parts[k][0]),
                         "n_communautes": len(p),
                         # le pôle LLM forme-t-il un groupe distinct du hub « Graphe de connaissances » ?
                         "LLM_hors_communaute_KG": None if k == 1 else any("C22" in c and "C5" not in c for c in p),
                         "communaute_du_LLM": "" if k == 1 else ", ".join(lab(U[k], n) for c in p if "C22" in c for n in c),
                         "communautes": " | ".join(", ".join(lab(U[k], n) for n in c) for c in p)})
save(pd.DataFrame(alt_rows), "etape5_stabilite_louvain_partitions")

res = com.modularity_by_resolution(U1)
save(res, "etape4_resolution_snapshot1")
vs_cat = {k: com.partition_vs_categories(U[k], parts[k][0]) for k in (1, 2, 3)}

c1, ids1, names1, q1 = parts[1]
viz.figure_communities(U1, pos, c1, ids1, names1, FIG / "06_communautes_snapshot1.png",
                       f"Communautés de Louvain – snapshot 1 ({len(c1)} communautés, Q = {q1:.3f})")
viz.figure_three_snapshots(S, pos, FIG / "08_trois_snapshots_categories.png",
                           {k: {"n": S[k].number_of_nodes(), "m": S[k].number_of_edges()} for k in S})
viz.figure_communities_snapshots(U, pos, parts, FIG / "09_communautes_trois_snapshots.png")
for k in (2, 3):
    ck, idk, nk, qk = parts[k]
    viz.figure_communities(U[k], pos, ck, idk, nk, FIG / f"09_communautes_snapshot{k}.png",
                           f"Communautés de Louvain – snapshot {k} ({len(ck)} communautés, Q = {qk:.3f})")

glob = pd.DataFrame([{
    "snapshot": k, "n_noeuds": U[k].number_of_nodes(), "n_relations": S[k].number_of_edges(),
    "n_aretes": U[k].number_of_edges(), "densite": nx.density(U[k]),
    "degre_moyen": 2 * U[k].number_of_edges() / U[k].number_of_nodes(),
    "n_communautes": len(parts[k][0]), "modularite": parts[k][3],
    "partitions_distinctes_200_graines": louv[k]["n_partitions_distinctes"],
    "frequence_partition_retenue": louv[k]["frequence_meilleure"],
    "Q_min_runs": louv[k]["modularite_min"], "Q_moyenne_runs": louv[k]["modularite_moyenne_runs"],
    "NMI_communautes_vs_categories": vs_cat[k]["NMI"], "ARI_communautes_vs_categories": vs_cat[k]["ARI"],
    "Q_partition_par_categorie": vs_cat[k]["modularite_partition_par_categorie"],
    "part_aretes_inter_communautes": sum(1 for u, v in U[k].edges if
                                         com.membership(parts[k][0])[u] != com.membership(parts[k][0])[v])
    / U[k].number_of_edges(),
} for k in (1, 2, 3)])
save(glob, "etape5_metriques_globales_snapshots")
viz.figure_global_metrics(glob, FIG / "10_metriques_globales.png")

R["etape4"] = {
    "communautes_s1": {i: {"nom": n, "concepts": [lab(U1, x) for x in sorted(c, key=lambda x: int(x[1:]))]}
                       for c, i, n in zip(c1, ids1, names1)},
    "modularite_s1": q1, "louvain_stabilite": {k: {kk: v for kk, v in louv[k].items() if kk not in ("communities", "toutes_partitions")}
                                               for k in louv},
    "vs_categories": vs_cat,
    "resolution": res.to_dict(orient="records"),
}
R["etape5"] = {
    "par_snapshot": glob.to_dict(orient="records"),
    "communautes": {k: {i: {"nom": n, "concepts": [lab(U[k], x) for x in sorted(c, key=lambda x: int(x[1:]))]}
                        for c, i, n in zip(*parts[k][:3])} for k in (1, 2, 3)},
    "evenements": events,
}

# =========================================================================== #
# Étape 6 – Communautés émergentes                                            #
# =========================================================================== #
# 6.1 recouvrement entre snapshots consécutifs (et S1 -> S3)
for a, b in [(1, 2), (2, 3), (1, 3)]:
    ov = com.overlap_matrix(parts[a][0], parts[b][0])
    ov.index = [f"S{a}:{i}" for i in parts[a][1]]
    ov.columns = [f"S{b}:{i}" for i in parts[b][1]]
    jac = pd.DataFrame([[com.jaccard(p, c) for c in parts[b][0]] for p in parts[a][0]],
                       index=ov.index, columns=ov.columns)
    ov.reset_index(names="").to_csv(TAB / f"etape6_recouvrement_S{a}_S{b}.csv", index=False, encoding="utf-8-sig")
    (TAB / f"etape6_recouvrement_S{a}_S{b}.md").write_text(
        "Concepts partagés :\n\n" + ov.to_markdown() + "\n\nIndice de Jaccard :\n\n" +
        jac.to_markdown(floatfmt=".2f"), encoding="utf-8")

ev_rows = []
for k, evs in events.items():
    names_k = dict(zip(parts[k][1], parts[k][2]))
    for e in evs:
        ev_rows.append({"transition": f"S{k - 1} → S{k}", "communaute": e["communaute_t"] or "-",
                        "nom": names_k.get(e["communaute_t"], "-"), "evenement": e["type"],
                        "predecesseurs": ", ".join(e["predecesseurs"]) or "-",
                        "apports (concepts)": ", ".join(f"{a}:{n}" for a, n in e["apports_de"].items())})
ev_df = pd.DataFrame(ev_rows)
save(ev_df, "etape6_evenements_communautes")

# flux pour le diagramme alluvial
apparition = {n: U[3].nodes[n]["apparition"] for n in U[3]}
links = Counter()
for k in (1, 2):
    m_a = {n: cid for c, cid in zip(parts[k][0], parts[k][1]) for n in c}
    m_b = {n: cid for c, cid in zip(parts[k + 1][0], parts[k + 1][1]) for n in c}
    for n, cb in m_b.items():
        links[(k, m_a.get(n, "new"), cb)] += 1
viz.figure_sankey(parts, {"links": links, "apparition": apparition}, FIG / "11_evolution_communautes_flux.png")

# 6.3 / 6.5 évolution de la centralité
evo = []
btw = {k: nx.betweenness_centrality(U[k]) for k in (1, 2, 3)}
for k in (1, 2, 3):
    deg, clo = nx.degree_centrality(U[k]), nx.closeness_centrality(U[k])
    pc = com.participation_coefficient(U[k], parts[k][0])
    m = {n: cid for c, cid in zip(parts[k][0], parts[k][1]) for n in c}
    for n in U[k]:
        evo.append({"snapshot": k, "id": n, "label": lab(U[k], n), "apparition": U[k].nodes[n]["apparition"],
                    "degre": U[k].degree(n), "degree_centrality": deg[n], "betweenness": btw[k][n],
                    "closeness": clo[n], "participation": pc[n], "communaute": m[n]})
evo = pd.DataFrame(evo)
save(evo, "etape6_evolution_centralites_long")
wide = evo.pivot_table(index=["id", "label", "apparition"], columns="snapshot",
                       values=["degre", "betweenness", "closeness", "participation"])
wide.columns = [f"{a}_S{b}" for a, b in wide.columns]
wide = wide.reset_index().sort_values("betweenness_S3", ascending=False)
wide["delta_intermediarite_S1_S3"] = wide["betweenness_S3"] - wide["betweenness_S1"]
save(wide, "etape6_evolution_centralites")
new_c = evo[(evo["apparition"] > 1)].sort_values(["id", "snapshot"])
save(new_c[["id", "label", "apparition", "snapshot", "degre", "betweenness", "closeness", "participation",
            "communaute"]], "etape6_centralite_nouveaux_concepts")
viz.figure_centrality_evolution(evo, [("C5", "Graphe de connaissances"), ("C7", "Détection de communautés"),
                                      ("C22", "LLM"), ("C24", "Recherche sémantique"),
                                      ("C23", "KG embeddings")], FIG / "12_evolution_centralites.png")

# 6.6 nouveaux concepts qui relient des communautés auparavant distinctes
bridging = []
for k in (2, 3):
    b = com.bridging_new_concepts(U[k], parts[k - 1][0], parts[k - 1][1])
    b.insert(0, "snapshot", k)
    bridging.append(b)
bridging = pd.concat(bridging, ignore_index=True)
save(bridging, "etape6_nouveaux_concepts_ponts")
groups = pd.concat([com.bridging_new_groups(U[k], parts[k - 1][0], parts[k - 1][1]) for k in (2, 3)],
                   ignore_index=True)
save(groups, "etape6_groupes_nouveaux_concepts_ponts")

inter = []
for k in (1, 2, 3):
    il = com.inter_community_links(U[k], parts[k][0], parts[k][1])
    il.insert(0, "snapshot", k)
    inter.append(il)
inter = pd.concat(inter, ignore_index=True)
save(inter, "etape6_liens_inter_communautes")

# 6.7 stratégie automatique : indicateurs + score
emer = []
for k, ref in ((2, 1), (3, 2), (3, 1)):
    e = com.emergence_indicators(U[k], parts[k][0], parts[k][1], parts[ref][0], btw[k], btw[ref], t_ref=ref)
    e.insert(0, "snapshot", k)
    e.insert(1, "reference", ref)
    e.insert(2, "nom", [dict(zip(parts[k][1], parts[k][2]))[c] for c in e["communaute"]])
    emer.append(e)
emer = pd.concat(emer, ignore_index=True)
save(emer, "etape6_indicateurs_emergence")
viz.figure_emergence(emer, FIG / "13_scores_emergence.png")

R["etape6"] = {
    "evenements": ev_df.to_dict(orient="records"),
    "emergence": emer.to_dict(orient="records"),
    "nouveaux_concepts_ponts": bridging.to_dict(orient="records"),
    "groupes_ponts": groups.to_dict(orient="records"),
    "liens_inter": inter.to_dict(orient="records"),
    "centralite_nouveaux": new_c.to_dict(orient="records"),
    "top_delta_btw": wide.sort_values("delta_intermediarite_S1_S3", ascending=False)
    .head(5)[["label", "betweenness_S1", "betweenness_S3"]].to_dict(orient="records"),
}

(OUT / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=2, default=lambda o: str(o)),
                                  encoding="utf-8")
print("Terminé :", len(list(FIG.glob("*.png"))), "figures,", len(list(TAB.glob("*.csv"))), "tableaux")
