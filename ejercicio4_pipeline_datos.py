"""
=======================================================================
 EJERCICIO 4 -- PIPELINE REAL: DATOS SINTETICOS + MECANISMO AJUSTADO
=======================================================================
4a) Aqui NO regalamos el mecanismo de x: lo APRENDEMOS de datos, como hace
    el codigo de verdad (fit_missing_links). background/foreground son 2
    FILAS REALES del dataset (con su ruido natural) -> aparece un nodo de
    ruido automatico.
4b) MISMO mecanismo ya ajustado, pero con baseline={s1:0,s2:0} y
    target={s1:1,s2:1} "limpios" (como en los Ejercicios 1-3), calculando
    x EXACTAMENTE como lo predice el mecanismo ajustado (no un dato
    observado) -> sin residuo, por lo tanto SIN nodo de ruido. Esto aisla
    el error de estimacion de la regresion del reparto de credito en si.

Ejecutar:            python ejercicio4_pipeline_datos.py
Con depurador VSCode: config "Ejercicio 4: pipeline con datos"
Resultado guardado en: resultados/ejercicio4_pipeline_datos.txt
                       resultados/ejercicio4_resultados.json  (4a)
                       resultados/ejercicio4b_resultados.json (4b)
"""
import numpy as np
import pandas as pd
from toy_common import sep, DEBUG, start_logging, guardar_json
from flow import Node, Graph, CausalLinks, GraphExplainer

start_logging("ejercicio4_pipeline_datos")

sep("EJERCICIO 4a -- datos reales (2 filas) + fit_missing_links + GraphExplainer")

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
if DEBUG: breakpoint()  # BREAKPOINT: F11 para entrar a add_links (flow.py)
g2.add_links(links)
print("x.args =", [a.name for a in n_x.args], "| x.f antes de ajustar =", n_x.f)

if DEBUG: breakpoint()  # BREAKPOINT: F11 para entrar a fit_missing_links (flow.py)
g2.fit_missing_links(df, method='linear')
print("x.f despues de ajustar =", n_x.f)

bg = df.iloc[[0]][['s1', 's2', 'x']]
fg = df.iloc[[1]][['s1', 's2', 'x']]
print("\nbackground :", dict(bg.round(4).iloc[0]))
print("foreground :", dict(fg.round(4).iloc[0]))

expl = GraphExplainer(g2, bg, nruns=3000, silent=True)
if DEBUG: breakpoint()  # BREAKPOINT: F11 para entrar a shap_values (flow.py)
cf2 = expl.shap_values(fg)
print("\nnodos tras prepare_graph (ojo el nodo de ruido AUTOMATICO):",
      [nd.name for nd in expl.graph])

print("\n--- edge_credit ---")
tot_in_x = 0.0
edge_credit_final = {}
for a, d in cf2.edge_credit.items():
    for b, v in d.items():
        val = float(v[0])
        print(f"   {a.name:10s} -> {b.name:10s} : {val:+.4f}")
        edge_credit_final[f"{a.name}->{b.name}"] = val
        if b.name == 'x':
            tot_in_x += val

f_bg = float(model_f(bg['x'].values)[0])
f_fg = float(model_f(fg['x'].values)[0])
print(f"\nCHEQUEOS:")
print(f"   f(fg)-f(bg)          = {f_fg - f_bg:+.4f}")
print(f"   suma de aristas ->x  = {tot_in_x:+.4f}   (conservacion en x)")
print("   => deben coincidir con x->f (eficiencia + conservacion de flujo)")

guardar_json("ejercicio4_resultados", {
    "nodos_grafo": [nd.name for nd in expl.graph],
    "background": {k: float(v) for k, v in dict(bg.round(6).iloc[0]).items()},
    "foreground": {k: float(v) for k, v in dict(fg.round(6).iloc[0]).items()},
    "edge_credit": edge_credit_final,
    "chequeos": {
        "f_fg_menos_f_bg": f_fg - f_bg,
        "suma_aristas_a_x": tot_in_x,
    },
})


# =====================================================================
# EJERCICIO 4b -- MISMO mecanismo ajustado, baseline=0/target=1 LIMPIOS
# =====================================================================
# En vez de 2 filas reales del dataset (con su ruido natural), usamos
# baseline={s1:0,s2:0} y target={s1:1,s2:1} -- igual que en los Ejercicios
# 1-3 -- pero calculando x EXACTAMENTE como lo predice el mecanismo YA
# AJUSTADO (no un dato observado). Al no haber residuo, el nodo de ruido
# automatico NO deberia aparecer esta vez.
#
# Se re-ajusta un grafo INDEPENDIENTE (mismo df, mismo metodo => mismo
# resultado, el fit es determinista) para no reusar g2/n_x de la Parte 4a,
# que el GraphExplainer de arriba ya muto al agregarle el nodo de ruido.
sep("EJERCICIO 4b -- baseline=0/target=1 limpios, sobre el mecanismo ajustado")

n_s1b, n_s2b, n_xb = Node('s1'), Node('s2'), Node('x')
n_fb = Node('f', model_f, [n_xb], is_target_node=True)
g2b = Graph([n_s1b, n_s2b, n_xb, n_fb])
links_b = CausalLinks()
links_b.add_causes_effects(['s1', 's2'], 'x')
g2b.add_links(links_b)
g2b.fit_missing_links(df, method='linear')      # mismo df -> mismo ajuste (determinista)

x_en_baseline = float(n_xb.f(np.array([0.0]), np.array([0.0]))[0])
x_en_target = float(n_xb.f(np.array([1.0]), np.array([1.0]))[0])
print(f"x.f(s1=0, s2=0) = {x_en_baseline:.6f}   (baseline limpio, sin residuo)")
print(f"x.f(s1=1, s2=1) = {x_en_target:.6f}   (target limpio, sin residuo)")

bg2 = pd.DataFrame({'s1': [0.0], 's2': [0.0], 'x': [x_en_baseline]})
fg2 = pd.DataFrame({'s1': [1.0], 's2': [1.0], 'x': [x_en_target]})
print("\nbackground limpio :", dict(bg2.iloc[0]))
print("foreground limpio :", dict(fg2.iloc[0]))

expl_b = GraphExplainer(g2b, bg2, nruns=3000, silent=True)
if DEBUG: breakpoint()  # BREAKPOINT: F11 para entrar a shap_values (flow.py), variante limpia
cf2b = expl_b.shap_values(fg2)
print("\nnodos tras prepare_graph (sin datos reales -> NO deberia haber nodo de ruido):",
      [nd.name for nd in expl_b.graph])

print("\n--- edge_credit (variante limpia, baseline=0/target=1) ---")
tot_in_x_b = 0.0
edge_credit_b = {}
for a, d in cf2b.edge_credit.items():
    for b, v in d.items():
        val = float(v[0])
        print(f"   {a.name:10s} -> {b.name:10s} : {val:+.4f}")
        edge_credit_b[f"{a.name}->{b.name}"] = val
        if b.name == 'x':
            tot_in_x_b += val

f_bg_b = float(model_f(bg2['x'].values)[0])
f_fg_b = float(model_f(fg2['x'].values)[0])
print(f"\nCHEQUEOS (variante limpia):")
print(f"   f(fg)-f(bg)          = {f_fg_b - f_bg_b:+.4f}")
print(f"   suma de aristas ->x  = {tot_in_x_b:+.4f}   (conservacion en x)")
print("   => con el mecanismo VERDADERO (x=1*s1+2*s2, f=3*x) esperariamos")
print("      s1->x=+3.0, s2->x=+6.0; la diferencia con lo obtenido es el")
print("      error de estimacion de la regresion ajustada, no del algoritmo.")

guardar_json("ejercicio4b_resultados", {
    "descripcion": "baseline=0/target=1 limpios (no filas reales); x calculado via el mecanismo ya ajustado",
    "x_en_baseline": x_en_baseline,
    "x_en_target": x_en_target,
    "nodos_grafo": [nd.name for nd in expl_b.graph],
    "edge_credit": edge_credit_b,
    "chequeos": {
        "f_fg_menos_f_bg": f_fg_b - f_bg_b,
        "suma_aristas_a_x": tot_in_x_b,
    },
    "referencia_mecanismo_verdadero": {"s1->x": 3.0, "s2->x": 6.0},
})

print("\nFIN Ejercicio 4 (variantes 4a y 4b).")
