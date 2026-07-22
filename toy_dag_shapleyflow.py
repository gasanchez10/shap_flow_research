"""
=======================================================================
 DEMO DIDACTICA DE SHAPLEY FLOW SOBRE EL DAG DE JUGUETE
        s1 --> x
                \
                 x --> f          (es decir: s1->x, s2->x, x->f)
        s2 --> x
=======================================================================

COMO USARLO
-----------
1) Ajusta REPO_PATH al directorio donde esta flow.py.
2) Ejecuta:            python toy_dag_shapleyflow.py
   O con depurador:    python -m pdb toy_dag_shapleyflow.py
3) Los BREAKPOINTS sugeridos estan documentados en el PDF que acompana
   este script (seccion "Donde poner breakpoints"). Los puntos calientes
   dentro de flow.py son:
        flow.py:239   Graph.reset            <- se fijan baseline/target
        flow.py:732   permutacion de fuentes <- aqui entra el AZAR
        flow.py:546   dfs, permutacion hijos <- azar en cada nodo
        flow.py:552   c.val = c.f(...)       <- se RECALCULA el hijo
        flow.py:543   credit(node, val)      <- delta que llega al sumidero
        flow.py:517   edge_credit[...] += val<- se ACUMULA el credito
        flow.py:535   self.credit(from_node) <- propagacion hacia arriba
        flow.py:766   v[node2] /= nruns      <- promedio final

 Todo lo impreso aqui fue verificado ejecutando el repositorio.
"""

import os, sys, io, contextlib

# Apunta al flow.py "de verdad": la MISMA carpeta donde vive este script.
# Se resuelve solo, asi funciona aunque muevas o clones el repo en otra ruta.
REPO_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_PATH)

import numpy as np
import pandas as pd
from flow import (Graph, Node, CausalLinks, CreditFlow, GraphExplainer,
                  get_source_nodes, topo_sort)

# ---------------------------------------------------------------------
# BREAKPOINTS: se activan solo si la variable de entorno SHAPLEY_DEBUG
# esta definida. La config de VSCode "Debug toy DAG" la pone (F5).
# En una ejecucion normal (python toy_dag_shapleyflow.py) NO se detiene.
# Para desactivarlos del todo: PYTHONBREAKPOINT=0 python toy_dag_shapleyflow.py
# ---------------------------------------------------------------------
DEBUG = bool(os.environ.get("SHAPLEY_DEBUG"))


def sep(t):
    print("\n" + "=" * 70); print(t); print("=" * 70)


# =====================================================================
# PARTE 0 -- CONSTRUIR EL DAG Y MIRAR SU ESTADO INICIAL
# =====================================================================
# Mecanismos:  x = s1 + s2      (suma)
#              f = 1 si x >= 1  (UMBRAL -> no lineal, el orden importara)
# Input:       fondo    s1=0, s2=0   -> x=0, f=0
#              primer   s1=1, s2=1   -> x=2, f=1
# Total a explicar: f(x)-f(x') = 1

def build_toy(nonlinear=True):
    s1 = Node('s1')                                   # fuente (sin args)
    s2 = Node('s2')                                   # fuente (sin args)
    x  = Node('x', lambda a, b: a + b, [s1, s2])      # x = s1 + s2
    fn = (lambda v: (v >= 1).astype(float)) if nonlinear else (lambda v: 1.0 * v)
    f  = Node('f', fn, [x], is_target_node=True)      # el MODELO (sumidero)
    baseline = {'s1': lambda: np.array([0.0]), 's2': lambda: np.array([0.0])}
    target   = {'s1': lambda: np.array([1.0]), 's2': lambda: np.array([1.0])}
    return Graph([s1, s2, x, f], baseline, target)


sep("PARTE 0 -- estructura del grafo y estado tras Graph.reset()")
g = build_toy()
print("graph.nodes        :", [n.name for n in g])
print("orden topologico   :", [n.name for n in topo_sort(g)])
print("fuentes (indeg=0)  :", [n.name for n in get_source_nodes(g)])

if DEBUG: breakpoint()  # BREAKPOINT Parte 0: pulsa F11 para entrar a Graph.reset (flow.py:239)
g.reset()      # <<< BREAKPOINT util: flow.py:239
print("\nestado tras reset() -- baseline/target de cada nodo:")
for n in topo_sort(g):
    print(f"   {n.name:3s} baseline={n.baseline} target={n.target} "
          f"args={[a.name for a in n.args]}")
print("\n   => a explicar: f(x)-f(x') = "
      f"{float([n for n in g if n.is_target_node][0].target[0])} - "
      f"{float([n for n in g if n.is_target_node][0].baseline[0])}")


# =====================================================================
# PARTE 1 -- TRAZA COMPLETA (verbose) DE LOS DOS ORDENES DE FUENTES
# =====================================================================
# Con 2 fuentes hay 2! = 2 ordenes. x tiene 1 hijo y s1,s2 tienen 1 hijo,
# asi que el UNICO azar es el orden de las fuentes.

def one_verbose_run():
    """Una corrida (nruns=1) devolviendo (orden, traza, creditos)."""
    cf = CreditFlow(build_toy(), nruns=1, verbose=True, silent=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cf.run()
    txt = buf.getvalue()
    orden = txt.split("using order")[1].split("\n")[0].strip()
    cred = {f"{a.name}->{b.name}": float(v[0])
            for a, d in cf.edge_credit.items() for b, v in d.items()}
    return orden, txt, cred


sep("PARTE 1 -- traza verbose de CADA uno de los 2 ordenes")
vistos = {}
for _ in range(60):                       # repetimos hasta ver los 2 ordenes
    if DEBUG and not vistos: breakpoint()  # BREAKPOINT Parte 1: F11 dentro de one_verbose_run() -> cf.run() (una pasada, nruns=1)
    orden, txt, cred = one_verbose_run()
    if orden not in vistos:
        vistos[orden] = (txt, cred)
    if len(vistos) == 2:
        break

for orden, (txt, cred) in vistos.items():
    print(f"\n########## ORDEN DE FUENTES {orden} ##########")
    print(txt.strip())
    print("   creditos de esta corrida:",
          {k: round(v, 2) for k, v in cred.items()})


# =====================================================================
# PARTE 2 -- EXACTO (promedio de los 2 ordenes) vs MONTE CARLO
# =====================================================================
sep("PARTE 2 -- valor exacto y convergencia Monte Carlo")

exacto = {}
for orden, (txt, cred) in vistos.items():
    for k, v in cred.items():
        exacto[k] = exacto.get(k, 0.0) + v / 2.0     # promedio de los 2 ordenes
print("EXACTO (promediando los 2 ordenes a mano):")
for k, v in sorted(exacto.items()):
    print(f"   {k:10s} = {v:+.3f}")

print("\nEstimador Monte Carlo de CreditFlow (nruns creciente):")
for nruns in [1, 2, 10, 100, 1000, 10000]:
    reps = []
    for r in range(30):
        cf = CreditFlow(build_toy(), nruns=nruns, silent=True)
        cf.run()
        c = {f"{a.name}->{b.name}": float(v[0])
             for a, d in cf.edge_credit.items() for b, v in d.items()}
        reps.append(c.get('s1->x', 0.0))
    reps = np.array(reps)
    print(f"   nruns={nruns:6d}  s1->x: media={reps.mean():.4f}  "
          f"desv={reps.std():.4f}  rango=[{reps.min():.2f},{reps.max():.2f}]")


# =====================================================================
# PARTE 3 -- CONTRASTE: MODELO LINEAL (el orden deja de importar)
# =====================================================================
sep("PARTE 3 -- contraste con f LINEAL (f = x): el orden NO importa")
cf = CreditFlow(build_toy(nonlinear=False), nruns=1, silent=True)
cf.run()
for a, d in cf.edge_credit.items():
    for b, v in d.items():
        print(f"   {a.name:3s} -> {b.name:3s} : {float(v[0]):+.3f}")
print("   => con 1 sola corrida ya es exacto: cada fuente aporta su cambio (1.0)")


# =====================================================================
# PARTE 4 -- PIPELINE REAL: DATOS SINTETICOS + MECANISMO AJUSTADO
# =====================================================================
# Aqui NO regalamos el mecanismo de x: lo APRENDEMOS de datos, como hace
# el codigo de verdad (fit_missing_links). Ademas el codigo detecta que x
# no queda perfectamente determinado por s1,s2 y AGREGA un nodo de ruido.
sep("PARTE 4 -- datos sinteticos + fit_missing_links + GraphExplainer")

rng = np.random.default_rng(7)
n = 2000
d_s1 = rng.normal(0, 1, n)
d_s2 = rng.normal(0, 1, n)
d_eps = rng.normal(0, 0.5, n)                 # ruido exogeno de x
d_x = 1.0 * d_s1 + 2.0 * d_s2 + d_eps         # MECANISMO VERDADERO
df = pd.DataFrame({'s1': d_s1, 's2': d_s2, 'x': d_x})
print(f"datos sinteticos: n={n}, mecanismo verdadero x = 1.0*s1 + 2.0*s2 + N(0,0.5)")

def model_f(xv):                               # el modelo a explicar
    return 3.0 * xv

n_s1, n_s2, n_x = Node('s1'), Node('s2'), Node('x')
n_f = Node('f', model_f, [n_x], is_target_node=True)
g2 = Graph([n_s1, n_s2, n_x, n_f])

links = CausalLinks()
links.add_causes_effects(['s1', 's2'], 'x')    # sin modelo => se ajustara
if DEBUG: breakpoint()  # BREAKPOINT Parte 4: F11 para entrar a add_links (flow.py:99)
g2.add_links(links)                            # <<< BREAKPOINT flow.py:99
print("x.args =", [a.name for a in n_x.args], "| x.f antes de ajustar =", n_x.f)

if DEBUG: breakpoint()  # BREAKPOINT Parte 4: F11 para entrar a fit_missing_links (flow.py:133)
g2.fit_missing_links(df, method='linear')      # <<< BREAKPOINT flow.py:133
print("x.f despues de ajustar =", n_x.f)

bg = df.iloc[[0]][['s1', 's2', 'x']]
fg = df.iloc[[1]][['s1', 's2', 'x']]
print("\nbackground :", dict(bg.round(4).iloc[0]))
print("foreground :", dict(fg.round(4).iloc[0]))

expl = GraphExplainer(g2, bg, nruns=3000, silent=True)
if DEBUG: breakpoint()  # BREAKPOINT Parte 4: F11 para entrar a shap_values (flow.py:1208)
cf2 = expl.shap_values(fg)                     # <<< BREAKPOINT flow.py:1208
print("\nnodos tras prepare_graph (ojo el nodo de ruido AUTOMATICO):",
      [nd.name for nd in expl.graph])

print("\n--- edge_credit ---")
tot_in_x = 0.0
for a, d in cf2.edge_credit.items():
    for b, v in d.items():
        val = float(v[0])
        print(f"   {a.name:10s} -> {b.name:10s} : {val:+.4f}")
        if b.name == 'x':
            tot_in_x += val

f_bg = float(model_f(bg['x'].values)[0])
f_fg = float(model_f(fg['x'].values)[0])
print(f"\nCHEQUEOS:")
print(f"   f(fg)-f(bg)          = {f_fg - f_bg:+.4f}")
print(f"   suma de aristas ->x  = {tot_in_x:+.4f}   (conservacion en x)")
print("   => deben coincidir con x->f (eficiencia + conservacion de flujo)")


# =====================================================================
# PARTE 5 -- HALLAZGO DE REPRODUCIBILIDAD
# =====================================================================
# Graph.__init__ (flow.py:86) hace  self.nodes = list(set(nodes)).
# Node no define __hash__/__eq__, asi que el set usa identidad (direccion
# de memoria) y el ORDEN de graph.nodes cambia entre construcciones.
# Consecuencia: get_source_nodes() devuelve las fuentes en orden variable,
# y por tanto np.random.seed(k) NO garantiza reproducir una corrida.
sep("PARTE 5 -- por que np.random.seed NO basta para reproducir")
nodes_orders, src_orders = set(), set()
for i in range(200):
    gg = build_toy()
    nodes_orders.add(tuple(nd.name for nd in gg))
    src_orders.add(tuple(nd.name for nd in get_source_nodes(gg)))
    if i < 6:
        print(f"   grafo {i}: graph.nodes={[nd.name for nd in gg]}  "
              f"fuentes={[nd.name for nd in get_source_nodes(gg)]}")
print(f"\n   (200 construcciones del MISMO grafo)")
print(f"   ordenes distintos de graph.nodes : {len(nodes_orders)}")
print(f"   ordenes distintos de fuentes     : {src_orders}")
print("   => flow.py:86 hace  self.nodes = list(set(nodes))  y Node no define")
print("      __hash__, asi que el set ordena por direccion de memoria. El input")
print("      a np.random.permutation(sources) cambia entre construcciones, de modo")
print("      que fijar np.random.seed NO garantiza reproducir una corrida.")

print("\nFIN.")
