"""Étapes 4 à 6 : Louvain, modularité, suivi temporel et détection des communautés émergentes."""
from __future__ import annotations

from collections import Counter

import networkx as nx
import pandas as pd
from networkx.algorithms.community import (greedy_modularity_communities,
                                           louvain_communities, modularity)
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

N_SEEDS = 200


def _canon(partition) -> tuple:
    """Forme canonique d'une partition (indépendante de l'ordre)."""
    return tuple(sorted(tuple(sorted(c, key=lambda x: int(x[1:]))) for c in partition))


def louvain_best(U: nx.Graph, n_seeds: int = N_SEEDS, resolution: float = 1.0) -> dict:
    """Louvain est stochastique (ordre de visite des nœuds) : on l'exécute avec
    ``n_seeds`` graines, on retient la partition de modularité maximale (à égalité :
    la plus fréquente) et on mesure la stabilité du résultat."""
    runs = Counter()
    qs = {}
    for s in range(n_seeds):
        p = _canon(louvain_communities(U, weight="weight", resolution=resolution, seed=s))
        runs[p] += 1
        if p not in qs:
            qs[p] = modularity(U, [set(c) for c in p], weight="weight")
    best = max(runs, key=lambda p: (round(qs[p], 10), runs[p]))
    # communautés triées par taille décroissante puis par plus petit identifiant
    comms = sorted((set(c) for c in best), key=lambda c: (-len(c), min(int(x[1:]) for x in c)))
    return {
        "communities": comms,
        "modularity": qs[best],
        "n_partitions_distinctes": len(runs),
        "frequence_meilleure": runs[best] / n_seeds,
        "modularite_min": min(qs.values()),
        "modularite_max": max(qs.values()),
        "modularite_moyenne_runs": sum(qs[p] * c for p, c in runs.items()) / n_seeds,
        "toutes_partitions": [(p, runs[p] / n_seeds, qs[p]) for p, _ in runs.most_common()],
    }


def membership(comms: list[set]) -> dict[str, int]:
    return {n: i for i, c in enumerate(comms) for n in c}


def community_hub(U: nx.Graph, c: set) -> str:
    """Concept le plus connecté à l'intérieur de la communauté (sert de nom)."""
    sub = U.subgraph(c)
    return max(c, key=lambda n: (sub.degree(n, weight="weight"), U.degree(n), -int(n[1:])))


# Nom thématique d'une communauté : règles ordonnées sur la présence de concepts
# « ancres ». Les règles ne décident PAS de la partition (Louvain s'en charge) ; elles
# servent uniquement à donner un nom lisible et stable aux figures et tableaux.
THEME_RULES = [
    ({"C26"}, "LLM & Graph RAG"),
    ({"C22"}, "Apprentissage profond & LLM"),
    ({"C7"}, "Analyse de réseaux & communautés"),
    ({"C5", "C4"}, "Graphe de connaissances & TALN"),
    ({"C5"}, "Graphe de connaissances & usages"),
    ({"C4", "C25"}, "TALN & recherche d'information"),
    ({"C4"}, "TALN"),
    ({"C11"}, "Web sémantique"),
    ({"C2"}, "Apprentissage automatique & données"),
    ({"C15"}, "Fouille de données & Big Data"),
]


def theme_name(U: nx.Graph, c: set) -> str:
    for anchors, name_ in THEME_RULES:
        if anchors <= c:
            return name_
    return U.nodes[community_hub(U, c)]["label"]


def describe_communities(U: nx.Graph, comms: list[set], names: list[str] | None = None) -> pd.DataFrame:
    rows = []
    m = membership(comms)
    for i, c in enumerate(comms):
        sub = U.subgraph(c)
        internal = sub.number_of_edges()
        external = sum(1 for u, v in U.edges if (m[u] == i) != (m[v] == i))
        cats = Counter(U.nodes[n]["categorie"] for n in c)
        rows.append({
            "communaute": names[i] if names else f"K{i + 1}",
            "taille": len(c),
            "hub": U.nodes[community_hub(U, c)]["concept"],
            "concepts": ", ".join(U.nodes[n]["label"] for n in sorted(c, key=lambda x: int(x[1:]))),
            "aretes_internes": internal,
            "aretes_sortantes": external,
            "densite_interne": nx.density(sub) if len(c) > 1 else 0.0,
            "conductance": nx.conductance(U, c) if 0 < len(c) < U.number_of_nodes() else 0.0,
            "categories": ", ".join(f"{k} ({v})" for k, v in cats.most_common()),
            "nouveaux_concepts": ", ".join(U.nodes[n]["label"] for n in sorted(c, key=lambda x: int(x[1:]))
                                           if U.nodes[n]["apparition"] == U.graph.get("snapshot")
                                           and U.graph.get("snapshot", 1) > 1),
        })
    return pd.DataFrame(rows)


def partition_vs_categories(U: nx.Graph, comms: list[set]) -> dict:
    nodes = list(U.nodes)
    m = membership(comms)
    y_comm = [m[n] for n in nodes]
    y_cat = [U.nodes[n]["categorie"] for n in nodes]
    cat_part = [{n for n in nodes if U.nodes[n]["categorie"] == c} for c in set(y_cat)]
    return {
        "NMI": normalized_mutual_info_score(y_cat, y_comm),
        "ARI": adjusted_rand_score(y_cat, y_comm),
        "modularite_partition_par_categorie": modularity(U, cat_part, weight="weight"),
    }


def alternative_algorithms(U: nx.Graph) -> pd.DataFrame:
    """Comparaison de Louvain avec d'autres méthodes (contrôle de robustesse)."""
    rows = []
    for name_, comms in [
        ("Glouton CNM (greedy modularity)", greedy_modularity_communities(U, weight="weight")),
        ("Propagation d'étiquettes", nx.community.label_propagation_communities(U)),
    ]:
        comms = [set(c) for c in comms]
        rows.append({"algorithme": name_, "n_communautes": len(comms),
                     "modularite": modularity(U, comms, weight="weight"),
                     "communautes": " | ".join(", ".join(U.nodes[n]["label"] for n in
                                               sorted(c, key=lambda x: int(x[1:]))) for c in comms)})
    return pd.DataFrame(rows)


def modularity_by_resolution(U: nx.Graph, resolutions=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0)) -> pd.DataFrame:
    rows = []
    for r in resolutions:
        res = louvain_best(U, n_seeds=50, resolution=r)
        rows.append({"resolution": r, "n_communautes": len(res["communities"]),
                     "modularite_Q(gamma=1)": res["modularity"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
#  Suivi temporel des communautés (étape 6)                                   #
# --------------------------------------------------------------------------- #
def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def overlap_matrix(prev: list[set], curr: list[set]) -> pd.DataFrame:
    """Nombre de concepts partagés entre chaque communauté de t-1 et de t."""
    return pd.DataFrame([[len(p & c) for c in curr] for p in prev])


def track(prev: list[set], curr: list[set], prev_ids: list[str], next_id: int,
          retention_min: float = 0.5) -> tuple[list[str], list[dict], int]:
    """Associe les communautés de t à celles de t-1.

    * rétention(C -> D) = |C ∩ D| / |C| : part des membres de C retrouvés dans D.
    * successeur de C = la communauté D qui contient le plus de membres de C.
    * D hérite de l'identifiant de son prédécesseur principal si au moins une
      communauté de t-1 a une rétention >= ``retention_min`` vers D ; sinon D est
      une **nouvelle** communauté (nouvel identifiant).
    Évènements détectés : continuation, croissance, fusion, scission, naissance,
    disparition.
    """
    events = []
    succ = {}
    for i, C in enumerate(prev):
        j = max(range(len(curr)), key=lambda j: (len(C & curr[j]), -len(curr[j])))
        succ[i] = (j, len(C & curr[j]) / len(C))
    ids = []
    for j, D in enumerate(curr):
        preds = [i for i, (jj, r) in succ.items() if jj == j and r >= retention_min]
        if preds:
            main = max(preds, key=lambda i: (len(prev[i] & D), len(prev[i])))
            ids.append(prev_ids[main])
        else:
            ids.append(f"K{next_id}")
            next_id += 1
    # garantir l'unicité si deux communautés de t revendiquent le même parent
    seen = set()
    for j, cid in enumerate(ids):
        if cid in seen:
            ids[j] = f"K{next_id}"
            next_id += 1
        seen.add(ids[j])

    for j, D in enumerate(curr):
        preds = [i for i, (jj, r) in succ.items() if jj == j and r >= retention_min]
        contributors = [i for i in range(len(prev)) if prev[i] & D]
        if not preds:
            etype = "naissance"
        elif len(preds) >= 2:
            etype = "fusion"
        else:
            p = prev[preds[0]]
            etype = "croissance" if len(D) > len(p) else ("contraction" if len(D) < len(p) else "continuation")
        # absorption : D récupère >= 2 concepts d'une communauté qui n'est pas son prédécesseur
        absorbed = [prev_ids[i] for i in contributors if i not in preds and len(prev[i] & D) >= 2]
        if absorbed:
            etype += " + absorption de " + ", ".join(absorbed)
        events.append({"communaute_t": ids[j], "type": etype,
                       "predecesseurs": [prev_ids[i] for i in preds],
                       "apports_de": {prev_ids[i]: len(prev[i] & D) for i in contributors}})
    for i, C in enumerate(prev):
        j, r = succ[i]
        if r < retention_min:
            pieces = {ids[jj]: len(C & curr[jj]) for jj in range(len(curr)) if C & curr[jj]}
            events.append({"communaute_t": None, "type": "scission/dissolution",
                           "predecesseurs": [prev_ids[i]], "apports_de": pieces})
    return ids, events, next_id


def participation_coefficient(U: nx.Graph, comms: list[set]) -> dict[str, float]:
    """P_i = 1 - Σ_s (k_is / k_i)^2 (Guimerà & Amaral) : 0 = tous les voisins dans une
    seule communauté, proche de 1 = voisins répartis sur plusieurs communautés."""
    m = membership(comms)
    out = {}
    for n in U.nodes:
        k = U.degree(n)
        if k == 0:
            out[n] = 0.0
            continue
        cnt = Counter(m[v] for v in U.neighbors(n))
        out[n] = 1 - sum((c / k) ** 2 for c in cnt.values())
    return out


def bridging_new_concepts(U_t: nx.Graph, prev_comms: list[set], prev_ids: list[str]) -> pd.DataFrame:
    """Pour chaque concept apparu en t : à quelles communautés de t-1 ses voisins
    appartenaient-ils ? Un nouveau concept relié à >= 2 communautés distinctes de t-1
    établit un pont entre des domaines auparavant séparés."""
    m_prev = membership(prev_comms)
    t = U_t.graph["snapshot"]
    rows = []
    for n in sorted(U_t.nodes, key=lambda x: int(x[1:])):
        if U_t.nodes[n]["apparition"] != t:
            continue
        old_nb = [v for v in U_t.neighbors(n) if v in m_prev]
        reached = sorted({prev_ids[m_prev[v]] for v in old_nb})
        rows.append({"id": n, "concept": U_t.nodes[n]["concept"],
                     "voisins": ", ".join(U_t.nodes[v]["label"] for v in U_t.neighbors(n)),
                     "communautes_t-1_reliees": ", ".join(reached),
                     "n_communautes_reliees": len(reached),
                     "pont": len(reached) >= 2})
    return pd.DataFrame(rows)


def bridging_new_groups(U_t: nx.Graph, prev_comms: list[set], prev_ids: list[str]) -> pd.DataFrame:
    """Groupes de nouveaux concepts connectés entre eux (composantes connexes du
    sous-graphe des nouveautés) : un pont peut passer par une CHAÎNE de nouveaux
    concepts (ex. Transformer -> LLM), invisible si l'on regarde les nœuds un par un."""
    m_prev = membership(prev_comms)
    t = U_t.graph["snapshot"]
    new = [n for n in U_t if U_t.nodes[n]["apparition"] == t]
    rows = []
    for grp in nx.connected_components(U_t.subgraph(new)):
        old_nb = {v for n in grp for v in U_t.neighbors(n) if v in m_prev}
        reached = sorted({prev_ids[m_prev[v]] for v in old_nb}, key=lambda s: int(s[1:]))
        rows.append({"snapshot": t,
                     "groupe_nouveaux": ", ".join(U_t.nodes[n]["label"] for n in sorted(grp, key=lambda x: int(x[1:]))),
                     "concepts_anciens_relies": ", ".join(U_t.nodes[v]["label"] for v in sorted(old_nb, key=lambda x: int(x[1:]))),
                     "communautes_t-1_reliees": ", ".join(reached), "n_communautes_reliees": len(reached),
                     "pont": len(reached) >= 2})
    return pd.DataFrame(rows).sort_values("n_communautes_reliees", ascending=False)


def inter_community_links(U: nx.Graph, comms: list[set], ids: list[str]) -> pd.DataFrame:
    m = membership(comms)
    cnt = Counter()
    for u, v in U.edges:
        a, b = m[u], m[v]
        if a != b:
            cnt[tuple(sorted((ids[a], ids[b]), key=lambda s: int(s[1:])))] += 1
    return pd.DataFrame([{"paire": f"{a} – {b}", "aretes": c} for (a, b), c in
                         sorted(cnt.items(), key=lambda kv: -kv[1])])


def emergence_indicators(U_t: nx.Graph, comms_t: list[set], ids_t: list[str],
                         prev_comms: list[set], btw_t: dict[str, float],
                         btw_prev: dict[str, float], t_ref: int | None = None) -> pd.DataFrame:
    """Indicateurs d'émergence pour chaque communauté du snapshot t (t >= 2).

    * part_nouveaux_concepts  : |nouveaux nœuds de D| / |D|
    * part_nouvelles_aretes   : arêtes internes de D apparues en t / arêtes internes
    * jaccard_max             : similarité de D avec la communauté de t-1 la plus proche
                                (faible = configuration inédite)
    * croissance              : |D| / |C_prec| - 1, C_prec = communauté de t-1 dont D
                                contient le plus de membres
    * delta_intermediarite    : variation de la somme des intermédiarités des membres de D
                                (les nouveaux concepts partent de 0)
    * score_emergence         : moyenne de (part_nouveaux, part_nouvelles_aretes,
                                1 - jaccard_max) -> dans [0, 1]
    Règle de décision : émergente si score >= 0.5 ET part_nouveaux_concepts >= 1/3.

    ``t_ref`` = snapshot de référence (par défaut t-1). Avec t_ref = t-2 on obtient une
    fenêtre longue : « nouveau » = apparu après t_ref, ce qui capte une émergence
    progressive étalée sur plusieurs snapshots.
    """
    t = U_t.graph["snapshot"]
    t_ref = t - 1 if t_ref is None else t_ref
    rows = []
    for cid, D in zip(ids_t, comms_t):
        new_nodes = {n for n in D if U_t.nodes[n]["apparition"] > t_ref}
        sub = U_t.subgraph(D)
        internal = list(sub.edges(data=True))
        new_edges = [e for e in internal if e[2]["apparition"] > t_ref]
        jac = max((jaccard(D, C) for C in prev_comms), default=0.0)
        pred = max(prev_comms, key=lambda C: len(C & D))
        p_new = len(new_nodes) / len(D)
        p_new_e = len(new_edges) / len(internal) if internal else 0.0
        score = (p_new + p_new_e + (1 - jac)) / 3
        rows.append({
            "communaute": cid, "taille": len(D),
            "nouveaux_concepts": ", ".join(U_t.nodes[n]["label"] for n in sorted(new_nodes, key=lambda x: int(x[1:]))),
            "part_nouveaux_concepts": p_new,
            "part_nouvelles_aretes": p_new_e,
            "jaccard_max": jac,
            "croissance": len(D) / len(pred) - 1 if pred & D else float("nan"),
            "delta_intermediarite": sum(btw_t[n] for n in D) - sum(btw_prev.get(n, 0.0) for n in D),
            "score_emergence": score,
            "emergente": bool(score >= 0.5 and p_new >= 1 / 3),
        })
    return pd.DataFrame(rows).sort_values("score_emergence", ascending=False).reset_index(drop=True)
