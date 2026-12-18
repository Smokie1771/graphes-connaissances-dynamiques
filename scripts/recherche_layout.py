"""Recherche d'une mise en page lisible (exécuté une fois ; résultat figé dans data/layout.json).

Lancer depuis la racine : python scripts/recherche_layout.py"""
import sys; sys.path.insert(0,'.')
import numpy as np, networkx as nx, json
from kg.data import build_all_snapshots, to_undirected
U = to_undirected(build_all_snapshots()[3])
nodes=list(U); E=list(U.edges)
def score(pos):
    P=np.array([pos[n] for n in nodes]); P=(P-P.min(0))/(P.max(0)-P.min(0))  # normalise to unit box
    P[:,0]*=1.4  # landscape aspect
    d=np.linalg.norm(P[:,None]-P[None],axis=-1); np.fill_diagonal(d,9)
    # labels sit under nodes: penalise near vertical neighbours more
    dn=d.min()
    idx={n:i for i,n in enumerate(nodes)}
    de=9
    for u,v in E:
        a,b=P[idx[u]],P[idx[v]]
        for n in nodes:
            if n in (u,v): continue
            p=P[idx[n]]; t=np.clip(np.dot(p-a,b-a)/np.dot(b-a,b-a),0,1)
            de=min(de,np.linalg.norm(p-(a+t*(b-a))))
    return min(dn, 1.6*de), dn, de
best=None
init=nx.kamada_kawai_layout(U)
for s in range(400):
    pos=nx.spring_layout(U,seed=s,k=0.9/np.sqrt(len(U)),iterations=300, pos=init if s%2==0 else None)
    sc=score(pos)
    if best is None or sc[0]>best[0][0]: best=(sc,s,pos)
print(best[0],best[1])
json.dump({n:list(map(float,p)) for n,p in best[2].items()}, open('data/layout.json','w'), indent=1)
