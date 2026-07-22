"""
=======================================================================
 EJERCICIO 1 -- ESTRUCTURA DEL DAG + TRAZA VERBOSE DE LOS 2 ORDENES
        s1 --> x
                \
                 x --> f          (s1->x, s2->x, x->f)
        s2 --> x
=======================================================================
Mecanismos:  x = s1 + s2      (suma)
             f = 1 si x >= 1  (UMBRAL -> no lineal, el orden importara)

Que muestra:
1) La estructura del grafo y el estado tras Graph.reset() (baseline/target).
2) Con 2 fuentes hay 2! = 2 ordenes posibles. Este ejercicio los captura
   AMBOS y te deja ver, paso a paso (verbose), como cada orden reparte
   el credito de forma distinta (por el umbral no lineal de f).

Ejecutar:            python ejercicio1_estructura_traza.py
Con depurador VSCode: config "Ejercicio 1: estructura + traza"
Resultado guardado en: resultados/ejercicio1_estructura_traza.txt
"""
from toy_common import (sep, build_toy, DEBUG, start_logging, capturar_ambos_ordenes,
                        parsear_traza, formatear_eventos, guardar_json)
from flow import get_source_nodes, topo_sort

start_logging("ejercicio1_estructura_traza")

# --- estructura del grafo y estado tras reset() ---
sep("EJERCICIO 1a -- estructura del grafo y estado tras Graph.reset()")
g = build_toy()
print("graph.nodes        :", [n.name for n in g])
print("orden topologico   :", [n.name for n in topo_sort(g)])
print("fuentes (indeg=0)  :", [n.name for n in get_source_nodes(g)])

if DEBUG: breakpoint()  # BREAKPOINT: pulsa F11 para entrar a Graph.reset (flow.py)
g.reset()
print("\nestado tras reset() -- baseline/target de cada nodo:")
for n in topo_sort(g):
    print(f"   {n.name:3s} baseline={n.baseline} target={n.target} "
          f"args={[a.name for a in n.args]}")
print("\n   => a explicar: f(x)-f(x') = "
      f"{float([n for n in g if n.is_target_node][0].target[0])} - "
      f"{float([n for n in g if n.is_target_node][0].baseline[0])}")

# --- traza verbose de cada uno de los 2 ordenes ---
sep("EJERCICIO 1b -- traza verbose de CADA uno de los 2 ordenes posibles")
vistos = capturar_ambos_ordenes()

resumen_creditos = {}
for i, (orden, (txt, cred)) in enumerate(vistos.items()):
    print(f"\n########## ORDEN DE FUENTES {orden} ##########")
    print(txt.strip())
    print("   creditos de esta corrida:",
          {k: round(v, 2) for k, v in cred.items()})

    eventos = parsear_traza(txt)
    print(f"\n   --- MEMORIA ESTRUCTURADA: como se construyo cada valor de arco (orden {orden}) ---")
    print("   " + formatear_eventos(eventos).replace("\n", "\n   "))

    clave = orden.strip("[]").replace(", ", "_")
    guardar_json(f"ejercicio1_eventos_{i}_{clave}", {
        "orden": orden,
        "eventos": eventos,          # la "memoria" paso a paso: valores + acumulacion de credito
        "credito_final": cred,
    })
    resumen_creditos[orden] = cred

guardar_json("ejercicio1_resumen_creditos", resumen_creditos)

print("\nFIN Ejercicio 1.")
