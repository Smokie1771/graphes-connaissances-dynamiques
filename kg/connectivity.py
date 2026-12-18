"""Étape 3 : connectivité, plus courts chemins, articulations, ponts, robustesse."""
from __future__ import annotations

import networkx as nx
import pandas as pd


def components_summary(U: nx.Graph, G: nx.DiGraph | None = None) -> dict:
    comps = sorted(nx.connected_components(U), key=len, reverse=True)
    lcc = U.subgraph(comps[0])
    out = {
        "n_noeuds": U.number_of_nodes(),
        "n_aretes": U.number_of_edges(),
        "connexe": nx.is_connected(U),
        "n_composantes": len(comps),
        "tailles_composantes": [len(c) for c in comps],
        "plus_grande_composante": sorted(comps[0], key=lambda x: int(x[1:])),
        "noeuds_isoles": sorted(nx.isolates(U)),
        "densite": nx.density(U),
        "diametre_lcc": nx.diameter(lcc),
        "distance_moyenne_lcc": nx.average_shortest_path_length(lcc),
        "efficacite_globale": nx.global_efficiency(U),
        "clustering_moyen": nx.average_clustering(U),
    }
    if G is not None:  # lecture orientée
        sccs = list(nx.strongly_connected_components(G))
        out["faiblement_connexe_oriente"] = nx.is_weakly_connected(G)
        out["n_composantes_fortement_connexes"] = len(sccs)
        out["cycles_orientes"] = [sorted(c) for c in sccs if len(c) > 1]
    return out


def shortest_paths(U: nx.Graph, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for s, t in pairs:
        if nx.has_path(U, s, t):
            all_sp = list(nx.all_shortest_paths(U, s, t))
            p = all_sp[0]
            rows.append({
                "source": U.nodes[s]["concept"], "cible": U.nodes[t]["concept"],
                "longueur": len(p) - 1, "n_chemins_minimaux": len(all_sp),
                "chemin": " → ".join(U.nodes[n]["label"] for n in p),
            })
        else:
            rows.append({"source": U.nodes[s]["concept"], "cible": U.nodes[t]["concept"],
                         "longueur": None, "n_chemins_minimaux": 0, "chemin": "aucun"})
    return pd.DataFrame(rows)


def articulation_and_bridges(U: nx.Graph) -> tuple[list[str], list[tuple[str, str]]]:
    arts = sorted(nx.articulation_points(U), key=lambda x: int(x[1:]))
    bridges = sorted((tuple(sorted(e, key=lambda x: int(x[1:]))) for e in nx.bridges(U)),
                     key=lambda e: (int(e[0][1:]), int(e[1][1:])))
    return arts, bridges


def removal_impact(U: nx.Graph, nodes: list[str]) -> pd.DataFrame:
    """Suppression d'un nœud à la fois : effet sur composantes, LCC et efficacité."""
    base_eff = nx.global_efficiency(U)
    rows = []
    for n in nodes:
        H = U.copy()
        H.remove_node(n)
        comps = sorted(nx.connected_components(H), key=len, reverse=True)
        detached = [sorted(c) for c in comps[1:]]
        rows.append({
            "id": n, "concept": U.nodes[n]["concept"],
            "n_composantes": len(comps),
            "taille_lcc": len(comps[0]),
            "part_lcc": len(comps[0]) / H.number_of_nodes(),
            "efficacite_globale": nx.global_efficiency(H),
            "perte_efficacite_%": 100 * (base_eff - nx.global_efficiency(H)) / base_eff,
            "noeuds_detaches": ", ".join(U.nodes[x]["label"] for c in detached for x in c),
        })
    return pd.DataFrame(rows).sort_values("perte_efficacite_%", ascending=False) \
                             .reset_index(drop=True)


def targeted_attack(U: nx.Graph, order: list[str]) -> pd.DataFrame:
    """Suppressions cumulées (attaque ciblée) dans l'ordre donné."""
    H = U.copy()
    rows = [{"etape": 0, "supprime": "-", "taille_lcc": len(max(nx.connected_components(H), key=len)),
             "n_composantes": nx.number_connected_components(H)}]
    for i, n in enumerate(order, 1):
        H.remove_node(n)
        rows.append({"etape": i, "supprime": U.nodes[n]["label"],
                     "taille_lcc": len(max(nx.connected_components(H), key=len)),
                     "n_composantes": nx.number_connected_components(H)})
    return pd.DataFrame(rows)
