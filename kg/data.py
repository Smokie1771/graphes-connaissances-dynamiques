"""Chargement du jeu de données et construction des trois snapshots du graphe.

Choix de modélisation
---------------------
* Le graphe de connaissances « brut » est un **graphe orienté** (nx.DiGraph) : chaque
  relation sémantique (sujet -> prédicat -> objet) est un arc qui porte l'attribut
  ``relation`` (inclut, utilise, favorise...). C'est la représentation fidèle d'un KG.
* Les analyses structurelles demandées (centralités, connectivité, Louvain, modularité)
  portent sur la **version non orientée** : une relation sémantique relie deux concepts
  quel que soit son sens de lecture (« A utilise B » rapproche A et B autant que
  « B est utilisé par A »). C'est aussi le cadre classique de Louvain.
* Lors du passage au non orienté, deux relations entre la même paire de concepts
  (ex. Détection de communautés -utilise-> Modularité et Modularité -évalue->
  Détection de communautés) fusionnent en une seule arête de **poids 2** : le lien est
  doublement attesté. Le poids n'est utilisé que pour Louvain / la modularité ; les
  centralités et plus courts chemins sont calculés sur le graphe non pondéré (chaque
  relation compte pour une distance de 1).
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

CATEGORIES = [  # ordre fixe -> couleur fixe (jamais recyclée)
    "Domaine", "Méthode", "Technologie", "Application",
    "Mesure", "Algorithme", "Concept", "Modèle",
]


def load_dataset(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    concepts = pd.read_csv(data_dir / "concepts.csv")
    relations = pd.read_csv(data_dir / "relations.csv")
    # contrôles d'intégrité : identifiants uniques, extrémités connues, pas de boucle
    assert concepts["id"].is_unique, "identifiant de concept dupliqué"
    known = set(concepts["id"])
    unknown = (set(relations["source"]) | set(relations["cible"])) - known
    assert not unknown, f"relations vers des concepts inconnus : {unknown}"
    assert (relations["source"] != relations["cible"]).all(), "boucle détectée"
    assert not relations.duplicated(["source", "relation", "cible"]).any()
    return concepts, relations


def build_snapshot(k: int, concepts: pd.DataFrame | None = None,
                   relations: pd.DataFrame | None = None) -> nx.DiGraph:
    """Snapshot k (1, 2 ou 3) : tous les concepts et relations introduits jusqu'à k."""
    if concepts is None or relations is None:
        concepts, relations = load_dataset()
    G = nx.DiGraph(name=f"Snapshot {k}", snapshot=k)
    for row in concepts[concepts["snapshot"] <= k].itertuples(index=False):
        G.add_node(row.id, concept=row.concept, label=row.label_court,
                   categorie=row.categorie, apparition=int(row.snapshot))
    for row in relations[relations["snapshot"] <= k].itertuples(index=False):
        G.add_edge(row.source, row.cible, relation=row.relation,
                   apparition=int(row.snapshot))
    return G


def build_all_snapshots() -> dict[int, nx.DiGraph]:
    concepts, relations = load_dataset()
    return {k: build_snapshot(k, concepts, relations) for k in (1, 2, 3)}


def to_undirected(G: nx.DiGraph) -> nx.Graph:
    """Projection non orientée ; poids = nombre de relations entre les deux concepts."""
    U = nx.Graph(name=G.graph.get("name"), snapshot=G.graph.get("snapshot"))
    U.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        if U.has_edge(u, v):
            U[u][v]["weight"] += 1
            U[u][v]["relations"].append(d["relation"])
            U[u][v]["apparition"] = min(U[u][v]["apparition"], d["apparition"])
        else:
            U.add_edge(u, v, weight=1, relations=[d["relation"]],
                       apparition=d["apparition"])
    return U


def label(G: nx.Graph, n: str) -> str:
    return G.nodes[n]["label"]


def name(G: nx.Graph, n: str) -> str:
    return G.nodes[n]["concept"]
