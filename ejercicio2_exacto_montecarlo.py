"""
=======================================================================
 EJERCICIO 2 -- VALOR EXACTO (promedio de los 2 ordenes) vs MONTE CARLO
=======================================================================
Usa el MISMO DAG no lineal del Ejercicio 1 (f = 1 si x>=1).

Que muestra:
1) El valor EXACTO de Shapley Flow: como solo hay 2 ordenes posibles,
   promediarlos a mano (sin muestrear al azar) da el resultado exacto.
2) Que el estimador Monte Carlo interno de CreditFlow (parametro nruns)
   CONVERGE a ese mismo valor exacto a medida que nruns crece.

Ejecutar:            python ejercicio2_exacto_montecarlo.py
Resultado guardado en: resultados/ejercicio2_exacto_montecarlo.txt
"""
import numpy as np
from toy_common import sep, build_toy, start_logging, capturar_ambos_ordenes, guardar_json
from flow import CreditFlow

start_logging("ejercicio2_exacto_montecarlo")

sep("EJERCICIO 2 -- valor exacto y convergencia Monte Carlo")

# --- exacto: promediar a mano los 2 unicos ordenes posibles ---
vistos = capturar_ambos_ordenes()  # recalculado de forma independiente (mismo mecanismo que Ejercicio 1)

exacto = {}
for orden, (txt, cred) in vistos.items():
    for k, v in cred.items():
        exacto[k] = exacto.get(k, 0.0) + v / 2.0     # promedio de los 2 ordenes
print("EXACTO (promediando los 2 ordenes a mano):")
for k, v in sorted(exacto.items()):
    print(f"   {k:10s} = {v:+.3f}")

# --- convergencia del estimador Monte Carlo ---
print("\nEstimador Monte Carlo de CreditFlow (nruns creciente):")
convergencia = []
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
    convergencia.append({
        "nruns": nruns,
        "media": float(reps.mean()),
        "desv": float(reps.std()),
        "min": float(reps.min()),
        "max": float(reps.max()),
        "replicas_s1_x": [float(v) for v in reps],  # los 30 valores, no solo el resumen
    })

print(f"\n   => referencia EXACTA: s1->x = {exacto.get('s1->x', 0.0):+.4f} "
      f"(la media Monte Carlo deberia acercarse a este valor)")

guardar_json("ejercicio2_resultados", {
    "exacto": exacto,
    "montecarlo_s1_x_por_nruns": convergencia,
})

print("\nFIN Ejercicio 2.")
