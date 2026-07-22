"""
=======================================================================
 EJERCICIO 3 -- CONTRASTE: MECANISMO LINEAL vs NO LINEAL
=======================================================================
Que muestra:
1) Con f NO LINEAL (umbral, x>=1), UNA sola corrida (nruns=1) puede dar
   resultados distintos cada vez que la corres (el orden de las fuentes
   importa, tal como en el Ejercicio 1).
2) Con f LINEAL (f = x), el orden deja de importar del todo: una sola
   corrida ya es EXACTA, siempre, sin importar el orden sorteado.

Ejecutar:            python ejercicio3_lineal_vs_nolineal.py
Resultado guardado en: resultados/ejercicio3_lineal_vs_nolineal.txt
"""
from toy_common import (sep, build_toy, DEBUG, start_logging, capturar_ambos_ordenes,
                        parsear_traza, formatear_eventos, guardar_json)
from flow import CreditFlow

start_logging("ejercicio3_lineal_vs_nolineal")

# --- recordatorio: f NO lineal, los 2 ordenes posibles dan credito distinto ---
sep("EJERCICIO 3a -- f NO LINEAL (umbral): los 2 ordenes posibles (nruns=1 c/u)")
vistos = capturar_ambos_ordenes()   # garantiza ver AMBOS ordenes, no deja al azar

resumen_no_lineal = {}
for orden, (txt, cred) in vistos.items():
    print(f"   orden {orden}:", {k: round(v, 3) for k, v in cred.items()})
    resumen_no_lineal[orden] = {
        "credito_final": cred,
        "eventos": parsear_traza(txt),   # memoria paso a paso de esta corrida
    }
print("   => nota como 's1->x' y 's2->x' se INVIERTEN segun el orden")
print("      (el orden de las fuentes, sorteado al azar, cambia el reparto)")

# --- f LINEAL: el orden deja de importar ---
sep("EJERCICIO 3b -- f LINEAL (f = x): el orden NO importa")
if DEBUG: breakpoint()  # BREAKPOINT: F11 dentro de cf.run() con f lineal
cf = CreditFlow(build_toy(nonlinear=False), nruns=1, silent=True)
cf.run()
cred_lineal = {}
for a, d in cf.edge_credit.items():
    for b, v in d.items():
        val = float(v[0])
        print(f"   {a.name:3s} -> {b.name:3s} : {val:+.3f}")
        cred_lineal[f"{a.name}->{b.name}"] = val
print("   => con 1 sola corrida ya es exacto: cada fuente aporta su cambio (1.0)")
print("      (repite este bloque las veces que quieras: el resultado nunca cambia)")

guardar_json("ejercicio3_resultados", {
    "no_lineal_por_orden": resumen_no_lineal,
    "lineal": cred_lineal,
})

print("\nFIN Ejercicio 3.")
