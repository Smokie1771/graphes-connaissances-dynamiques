"""Étape 2 : mesures de centralité sur la projection non orientée."""
from __future__ import annotations

import networkx as nx
import pandas as pd
from scipy.stats import spearmanr


def centrality_table(U: nx.Graph) -> pd.DataFrame:
    """Degré, intermédiarité et proximité normalisés + rangs.

    * degree_centrality      = deg(v) / (n-1)
    * betweenness_centrality = part des plus courts chemins passant par v,
      normalisée par (n-1)(n-2)/2 (graphe non orienté)
    * closeness_centrality   = (r-1) / somme des distances vers les r-1 nœuds
      atteignables, corrigée par (r-1)/(n-1) (formule de Wasserman-Faust,
      wf_improved=True) : utile si le graphe n'est pas connexe.
    Les mesures sont calculées sans pondération : chaque relation = distance 1.
    """
    deg = nx.degree_centrality(U)
    btw = nx.betweenness_centrality(U, normalized=True)
    clo = nx.closeness_centrality(U)
    df = pd.DataFrame({
        "id": list(U.nodes),
        "concept": [U.nodes[n]["concept"] for n in U.nodes],
        "categorie": [U.nodes[n]["categorie"] for n in U.nodes],
        "degre": [U.degree(n) for n in U.nodes],
        "degree_centrality": [deg[n] for n in U.nodes],
        "betweenness": [btw[n] for n in U.nodes],
        "closeness": [clo[n] for n in U.nodes],
    })
    for col, short in [("degree_centrality", "rang_degre"),
                       ("betweenness", "rang_intermediarite"),
                       ("closeness", "rang_proximite")]:
        df[short] = df[col].rank(ascending=False, method="min").astype(int)
    return df.sort_values(["degree_centrality", "betweenness"], ascending=False) \
             .reset_index(drop=True)


def rank_agreement(df: pd.DataFrame, k: int = 5) -> dict:
    """Concordance des trois mesures : corrélations de Spearman + recouvrement des top-k."""
    pairs = [("degree_centrality", "betweenness"),
             ("degree_centrality", "closeness"),
             ("betweenness", "closeness")]
    rho = {f"{a} ~ {b}": float(spearmanr(df[a], df[b]).statistic) for a, b in pairs}
    tops = {m: set(df.nlargest(k, m)["id"]) for m in
            ("degree_centrality", "betweenness", "closeness")}
    common = set.intersection(*tops.values())
    return {"spearman": rho, "top_k": {m: sorted(v) for m, v in tops.items()},
            "top_k_commun": sorted(common), "k": k}


def directed_degrees(G: nx.DiGraph) -> pd.DataFrame:
    """Degrés entrant / sortant (lecture sémantique : qui est 'utilisé' vs qui 'utilise')."""
    return pd.DataFrame({
        "id": list(G.nodes),
        "concept": [G.nodes[n]["concept"] for n in G.nodes],
        "degre_entrant": [G.in_degree(n) for n in G.nodes],
        "degre_sortant": [G.out_degree(n) for n in G.nodes],
    }).sort_values("degre_entrant", ascending=False).reset_index(drop=True)
