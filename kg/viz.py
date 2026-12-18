"""Figures du projet (matplotlib, export PNG 200 dpi).

Conventions graphiques
* Catégories : 8 couleurs catégorielles dans un ordre FIXE (palette validée daltonisme)
  + une forme de nœud par catégorie (double encodage, la couleur n'est jamais seule)
  + étiquette sur chaque nœud.
* Communautés : la couleur suit l'identifiant de communauté (K1 -> couleur 1...),
  donc une communauté garde sa couleur d'un snapshot à l'autre.
* Positions des nœuds identiques dans tous les snapshots (mise en page calculée une
  fois sur le snapshot 3) pour rendre les comparaisons visuelles immédiates.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from .data import CATEGORIES

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SHAPES = ["o", "s", "^", "D", "v", "p", "h", "8"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
EDGE = "#b4b4b4"
CAT_COLOR = dict(zip(CATEGORIES, SLOTS))
CAT_SHAPE = dict(zip(CATEGORIES, SHAPES))
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlecolor": INK, "figure.facecolor": "white",
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def community_color(cid: str) -> str:
    return SLOTS[(int(cid[1:]) - 1) % len(SLOTS)]


def fixed_layout(U_full: nx.Graph) -> dict:
    """Positions figées dans data/layout.json : mise en page « ressort » (spring layout)
    choisie parmi 400 graines pour maximiser l'écart minimal nœud-nœud et nœud-arête
    (cf. scripts/recherche_layout.py). À défaut, Kamada-Kawai."""
    import json
    from .data import DATA_DIR
    f = DATA_DIR / "layout.json"
    if f.exists():
        raw = json.loads(f.read_text())
        P = np.array([raw[n] for n in U_full])
        lo, hi = P.min(0), P.max(0)
        return {n: (np.array(raw[n]) - lo) / (hi - lo) * np.array([2.8, 2.0]) - np.array([1.4, 1.0])
                for n in U_full}
    return {n: np.array(p) for n, p in nx.kamada_kawai_layout(U_full).items()}


def _labels(ax, G, pos, nodes=None, size=8, bold=()):
    for n in (nodes or G.nodes):
        x, y = pos[n]
        ax.text(x, y - 0.065, G.nodes[n]["label"], ha="center", va="top", fontsize=size,
                color=INK, fontweight="bold" if n in bold else "normal",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75), zorder=5)


def _frame(ax, pos):
    xs, ys = zip(*pos.values())
    ax.set_xlim(min(xs) - 0.18, max(xs) + 0.18)
    ax.set_ylim(min(ys) - 0.16, max(ys) + 0.1)
    ax.set_axis_off()


def draw_categories(ax, G: nx.DiGraph, pos, title: str, highlight_new: bool = False,
                    edge_labels: bool = False, node_size: int = 420):
    t = G.graph.get("snapshot", 1)
    new_edges = [(u, v) for u, v, d in G.edges(data=True) if highlight_new and d["apparition"] == t and t > 1]
    old_edges = [e for e in G.edges if e not in new_edges]
    nx.draw_networkx_edges(G, pos, edgelist=old_edges, ax=ax, edge_color=EDGE, width=1.2,
                           arrows=True, arrowsize=10, node_size=node_size, connectionstyle="arc3,rad=0.06")
    if new_edges:
        nx.draw_networkx_edges(G, pos, edgelist=new_edges, ax=ax, edge_color=INK, width=1.8,
                               style="dashed", arrows=True, arrowsize=11, node_size=node_size,
                               connectionstyle="arc3,rad=0.06")
    for cat in CATEGORIES:
        nodes = [n for n in G if G.nodes[n]["categorie"] == cat]
        if not nodes:
            continue
        new = [n for n in nodes if highlight_new and G.nodes[n]["apparition"] == t and t > 1]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, ax=ax, node_color=CAT_COLOR[cat],
                               node_shape=CAT_SHAPE[cat], node_size=node_size,
                               edgecolors="white", linewidths=2)
        if new:
            nx.draw_networkx_nodes(G, pos, nodelist=new, ax=ax, node_color="none",
                                   node_shape=CAT_SHAPE[cat], node_size=node_size * 1.9,
                                   edgecolors=INK, linewidths=1.6)
    if edge_labels:
        nx.draw_networkx_edge_labels(G, pos, ax=ax, font_size=6.5, font_color=INK2,
                                     edge_labels={(u, v): d["relation"] for u, v, d in G.edges(data=True)},
                                     bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5),
                                     connectionstyle="arc3,rad=0.06")
    _labels(ax, G, pos, bold=[n for n in G if highlight_new and G.nodes[n]["apparition"] == t and t > 1])
    ax.set_title(title, loc="left")
    _frame(ax, pos)


def category_legend(fig_or_ax, G, extra_new=False, loc="lower center", ncol=4, **kw):
    present = [c for c in CATEGORIES if any(G.nodes[n]["categorie"] == c for n in G)]
    handles = [Line2D([0], [0], marker=CAT_SHAPE[c], color="w", markerfacecolor=CAT_COLOR[c],
                      markersize=10, label=f"{c} ({sum(G.nodes[n]['categorie'] == c for n in G)})")
               for c in present]
    if extra_new:
        handles += [Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
                           markeredgecolor=INK, markersize=13, label="Nouveau concept"),
                    Line2D([0], [0], color=INK, ls="--", lw=1.6, label="Nouvelle relation")]
    fig_or_ax.legend(handles=handles, loc=loc, ncol=ncol, frameon=False, fontsize=9, **kw)


def figure_snapshot(G: nx.DiGraph, pos, path: Path, title: str, edge_labels=True):
    fig, ax = plt.subplots(figsize=(13, 9.5))
    t = G.graph.get("snapshot", 1)
    draw_categories(ax, G, pos, title, highlight_new=t > 1, edge_labels=edge_labels, node_size=520)
    category_legend(ax, G, extra_new=t > 1, loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.0))
    fig.savefig(path)
    plt.close(fig)


def figure_three_snapshots(snaps: dict, pos, path: Path, stats: dict):
    fig, axes = plt.subplots(1, 3, figsize=(24, 8.5))
    for ax, (k, G) in zip(axes, snaps.items()):
        s = stats[k]
        draw_categories(ax, G, pos, f"Snapshot {k} : {s['n']} concepts, {s['m']} relations",
                        highlight_new=k > 1, node_size=330)
    category_legend(fig, snaps[3], extra_new=True, ncol=10, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(path)
    plt.close(fig)


def draw_communities(ax, U: nx.Graph, pos, comms, ids, title, node_size=420, size_by=None):
    m = {n: cid for c, cid in zip(comms, ids) for n in c}
    inter = [(u, v) for u, v in U.edges if m[u] != m[v]]
    intra = [(u, v) for u, v in U.edges if m[u] == m[v]]
    nx.draw_networkx_edges(U, pos, edgelist=inter, ax=ax, edge_color=EDGE, width=1.0, style="dotted")
    nx.draw_networkx_edges(U, pos, edgelist=intra, ax=ax, edge_color=[community_color(m[u]) for u, v in intra],
                           width=[1.6 * U[u][v]["weight"] for u, v in intra], alpha=0.9)
    sizes = [node_size if size_by is None else 150 + 2200 * size_by[n] for n in U]
    for cat in CATEGORIES:
        nodes = [n for n in U if U.nodes[n]["categorie"] == cat]
        if nodes:
            nx.draw_networkx_nodes(U, pos, nodelist=nodes, ax=ax, node_shape=CAT_SHAPE[cat],
                                   node_color=[community_color(m[n]) for n in nodes],
                                   node_size=[sizes[list(U).index(n)] for n in nodes],
                                   edgecolors="white", linewidths=2)
    _labels(ax, U, pos)
    ax.set_title(title, loc="left")
    _frame(ax, pos)


def community_legend(fig_or_ax, ids, names, loc="lower center", ncol=5, **kw):
    pairs = sorted(zip(ids, names), key=lambda p: int(p[0][1:]))
    handles = [Patch(fc=community_color(i), label=f"{i} · {n}") for i, n in pairs]
    fig_or_ax.legend(handles=handles, loc=loc, ncol=ncol, frameon=False, fontsize=9, **kw)


def figure_communities(U, pos, comms, ids, names, path, title):
    fig, ax = plt.subplots(figsize=(13, 9.5))
    draw_communities(ax, U, pos, comms, ids, title, node_size=520)
    community_legend(ax, ids, names, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.0, "Couleur = communauté Louvain ; forme = catégorie d'origine ; "
             "arêtes pleines = intra-communauté (épaisseur = poids), pointillées = inter-communautés",
             ha="center", color=INK2, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def figure_communities_snapshots(Us, pos, parts, path):
    fig, axes = plt.subplots(1, 3, figsize=(24, 8.5))
    all_ids = []
    all_names = {}
    for ax, k in zip(axes, (1, 2, 3)):
        comms, ids, names, q = parts[k]
        draw_communities(ax, Us[k], pos, comms, ids,
                         f"Snapshot {k} : {len(comms)} communautés, Q = {q:.3f}", node_size=330)
        for i, n in zip(ids, names):
            if i not in all_names:
                all_ids.append(i)
            all_names[i] = n
    all_ids.sort(key=lambda s: int(s[1:]))
    community_legend(fig, all_ids, [all_names[i] for i in all_ids], ncol=5, bbox_to_anchor=(0.5, -0.03))
    fig.savefig(path)
    plt.close(fig)


def hbar(ax, labels, values, title, fmt="{:.2f}", color=SLOTS[0], highlight=()):
    y = np.arange(len(labels))[::-1]
    cols = [color if l not in highlight else SLOTS[1] for l in labels]
    ax.barh(y, values, color=cols, height=0.7, edgecolor="white", linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v + max(values) * 0.015, yi, fmt.format(v), va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, labels, fontsize=9, color=INK)
    ax.set_xlim(0, max(values) * 1.18)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left")


def figure_centrality_bars(df, path, top=10):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
    for ax, (col, t) in zip(axes, [("degree_centrality", "Centralité de degré"),
                                   ("betweenness", "Centralité d'intermédiarité"),
                                   ("closeness", "Centralité de proximité")]):
        d = df.nlargest(top, col)
        hbar(ax, list(d["label"]), list(d[col]), f"{t} (top {top})", fmt="{:.3f}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_centrality_graph(U, pos, btw, deg, path, title):
    fig, ax = plt.subplots(figsize=(13, 9.5))
    nx.draw_networkx_edges(U, pos, ax=ax, edge_color=EDGE, width=1.1)
    vals = np.array([btw[n] for n in U])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
    sizes = [180 + 3200 * deg[n] for n in U]
    sc = ax.scatter([pos[n][0] for n in U], [pos[n][1] for n in U], s=sizes, c=vals, cmap=cmap,
                    vmin=0, vmax=vals.max(), edgecolors="white", linewidths=2, zorder=3)
    _labels(ax, U, pos, bold=[n for n in U if btw[n] >= sorted(vals)[-3]])
    cb = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.01)
    cb.set_label("Centralité d'intermédiarité", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left")
    fig.text(0.42, 0.06, "Taille du nœud ∝ centralité de degré ; couleur = intermédiarité (clair → foncé)",
             ha="center", color=INK2, fontsize=9)
    _frame(ax, pos)
    fig.savefig(path)
    plt.close(fig)


def figure_connectivity(U, pos, arts, bridges, path, title):
    fig, ax = plt.subplots(figsize=(13, 9.5))
    bset = {frozenset(b) for b in bridges}
    normal = [e for e in U.edges if frozenset(e) not in bset]
    nx.draw_networkx_edges(U, pos, edgelist=normal, ax=ax, edge_color=EDGE, width=1.1)
    nx.draw_networkx_edges(U, pos, edgelist=bridges, ax=ax, edge_color=SLOTS[1], width=3.2)
    others = [n for n in U if n not in arts]
    nx.draw_networkx_nodes(U, pos, nodelist=others, ax=ax, node_color="#9c9c9c", node_size=380,
                           edgecolors="white", linewidths=2)
    nx.draw_networkx_nodes(U, pos, nodelist=arts, ax=ax, node_color=SLOTS[0], node_shape="D",
                           node_size=700, edgecolors="white", linewidths=2)
    _labels(ax, U, pos, bold=arts)
    ax.legend(handles=[
        Line2D([0], [0], marker="D", color="w", markerfacecolor=SLOTS[0], markersize=12,
               label=f"Point d'articulation ({len(arts)})"),
        Line2D([0], [0], color=SLOTS[1], lw=3.2, label=f"Pont ({len(bridges)})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#9c9c9c", markersize=10,
               label="Autre concept")],
        loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    ax.set_title(title, loc="left")
    _frame(ax, pos)
    fig.savefig(path)
    plt.close(fig)


def figure_removal(df, n_total, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    d = df.sort_values("perte_efficacite_%", ascending=False)
    hbar(axes[0], list(d["label"]), list(d["perte_efficacite_%"]),
         "Perte d'efficacité globale après suppression (%)", fmt="{:.1f} %")
    hbar(axes[1], list(d["label"]), list(d["taille_lcc"]),
         f"Taille de la plus grande composante restante (sur {n_total - 1})", fmt="{:.0f}")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_sankey(parts, flows, path):
    """Diagramme de flux (alluvial) : communautés de S1 -> S2 -> S3.
    Les nouveaux concepts entrent par une source grise « nouveaux concepts »."""
    fig, ax = plt.subplots(figsize=(16, 8.5))
    xcol = {1: 0.0, 2: 1.0, 3: 2.0}
    w = 0.09
    gap = 0.6
    ypos = {}
    for k in (1, 2, 3):
        comms, ids, names, _ = parts[k]
        order = sorted(range(len(ids)), key=lambda i: int(ids[i][1:]))
        y = 0.0
        for i in order:
            ypos[(k, ids[i])] = (y, y + len(comms[i]))
            y += len(comms[i]) + gap
        if k < 3:  # bloc des concepts qui apparaîtront au snapshot suivant, sous la colonne k
            n_new = sum(1 for c in parts[k + 1][0] for n in c if flows["apparition"][n] == k + 1)
            y += gap
            ypos[(k + 1, "new")] = (y, y + n_new)
    # rectangles
    for (k, cid), (y0, y1) in ypos.items():
        x = xcol[k] - (1.0 if cid == "new" else 0)
        col = "#c2c2c2" if cid == "new" else community_color(cid)
        ax.add_patch(plt.Rectangle((x - w / 2, y0), w, y1 - y0, fc=col, ec="white", lw=2, zorder=3))
        if cid == "new":
            ax.text(x - w / 2 - 0.02, (y0 + y1) / 2, f"Nouveaux concepts\nintroduits en S{k} ({int(y1 - y0)})",
                    ha="right", va="center", fontsize=8.5, color=INK2)
        else:
            nm = dict(zip(parts[k][1], parts[k][2]))[cid]
            ax.text(x + w / 2 + 0.015, (y0 + y1) / 2, f"{cid} · {nm} ({int(y1 - y0)})",
                    ha="left", va="center", fontsize=8.5, color=INK, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    # bandes
    offs_out = {key: ypos[key][0] for key in ypos}
    offs_in = {key: ypos[key][0] for key in ypos}
    for (k, src, dst), cnt in sorted(flows["links"].items(),
                                     key=lambda kv: (kv[0][0], kv[0][1] == "new", int(kv[0][2][1:]))):
        a, b = (k, src), (k + 1, dst)
        if src == "new":
            a = (k + 1, "new")
            x0 = xcol[k] + w / 2
        else:
            x0 = xcol[k] + w / 2
        x1 = xcol[k + 1] - w / 2
        y0a = offs_out[a]; offs_out[a] += cnt
        y1a = offs_in[b]; offs_in[b] += cnt
        xs = np.linspace(x0, x1, 40)
        s = (1 - np.cos(np.linspace(0, np.pi, 40))) / 2
        top0, top1 = y0a + cnt, y1a + cnt
        upper = top0 + (top1 - top0) * s
        lower = y0a + (y1a - y0a) * s
        col = "#c2c2c2" if src == "new" else community_color(src)
        ax.add_patch(Polygon(np.r_[np.c_[xs, upper], np.c_[xs[::-1], lower[::-1]]],
                             closed=True, fc=col, alpha=0.35, ec="none", zorder=1))
    for k in (1, 2, 3):
        ax.text(xcol[k], -1.2, f"Snapshot {k}", ha="center", fontweight="bold", color=INK)
    ax.set_xlim(-0.45, 2.75)
    ymax = max(v[1] for v in ypos.values())
    ax.set_ylim(ymax + 0.5, -2)
    ax.set_axis_off()
    ax.set_title("Évolution des communautés : flux de concepts entre snapshots (largeur = nombre de concepts)",
                 loc="left")
    fig.savefig(path)
    plt.close(fig)


def figure_centrality_evolution(evo, concepts, path):
    """Petits multiples : une mesure par panneau, mêmes 5 concepts, étiquettes directes."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, (col, t) in zip(axes, [("degree_centrality", "Degré"), ("betweenness", "Intermédiarité"),
                                   ("closeness", "Proximité")]):
        for i, (cid, lab) in enumerate(concepts):
            d = evo[evo["id"] == cid].sort_values("snapshot")
            ax.plot(d["snapshot"], d[col], color=SLOTS[i], lw=2, marker="o", ms=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=lab)
        ax.set_xticks([1, 2, 3], ["S1", "S2", "S3"])
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"Centralité de {t.lower()}" if t != "Degré" else "Centralité de degré", loc="left")
        ax.set_xlim(0.8, 3.2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def figure_global_metrics(df, path):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for ax, (col, t, fmt) in zip(axes, [("n_noeuds", "Concepts", "{:.0f}"),
                                        ("n_aretes", "Arêtes (non orientées)", "{:.0f}"),
                                        ("n_communautes", "Communautés (Louvain)", "{:.0f}"),
                                        ("modularite", "Modularité Q", "{:.3f}")]):
        x = np.arange(len(df))
        ax.bar(x, df[col], color=SLOTS[0], width=0.6, edgecolor="white", linewidth=2)
        for xi, v in zip(x, df[col]):
            ax.text(xi, v * 1.01, fmt.format(v), ha="center", va="bottom", fontsize=9, color=INK2)
        ax.set_xticks(x, [f"S{k}" for k in df["snapshot"]])
        ax.set_title(t, loc="left")
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, df[col].max() * 1.15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_emergence(df, path):
    panels = [(2, 1), (3, 2), (3, 1)]
    fig, axes = plt.subplots(1, 3, figsize=(21, 4.8), sharex=True)
    for ax, (k, ref) in zip(axes, panels):
        d = df[(df["snapshot"] == k) & (df["reference"] == ref)].sort_values("score_emergence", ascending=False)
        labels = [f"{r.communaute} · {r.nom}" for r in d.itertuples()]
        y = np.arange(len(d))[::-1]
        cols = [community_color(c) for c in d["communaute"]]
        ax.barh(y, d["score_emergence"], color=cols, height=0.65, edgecolor="white", linewidth=2)
        for yi, (v, e) in zip(y, zip(d["score_emergence"], d["emergente"])):
            ax.text(v + 0.01, yi, f"{v:.2f}" + ("  ▲ émergente" if e else ""), va="center",
                    fontsize=9, color=INK, fontweight="bold" if e else "normal")
        ax.axvline(0.5, color=INK2, ls="--", lw=1)
        ax.text(0.505, -0.75, "seuil 0,5", color=INK2, fontsize=8.5, va="center")
        ax.set_yticks(y, labels, fontsize=9, color=INK)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 1)
        ax.set_ylim(-1, len(d) - 0.4)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        win = "fenêtre courte" if k - ref == 1 else "fenêtre longue"
        ax.set_title(f"S{k} comparé à S{ref} ({win})", loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
