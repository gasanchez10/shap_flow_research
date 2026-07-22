"""
Utilidades compartidas por los ejercicios ejercicioN_*.py (DAG de juguete
de Shapley Flow: s1,s2 -> x -> f). No es un ejercicio en si mismo.
"""
import json
import os
import re
import sys

# Apunta al flow.py "de verdad": la MISMA carpeta donde vive este archivo.
REPO_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_PATH)

import numpy as np
from flow import Graph, Node, CreditFlow

# ---------------------------------------------------------------------
# BREAKPOINTS: se activan solo si SHAPLEY_DEBUG esta definida (las
# configs de VSCode "Ejercicio N: ..." la ponen). En ejecucion normal
# (python ejercicioN_*.py) NO se detienen.
# ---------------------------------------------------------------------
DEBUG = bool(os.environ.get("SHAPLEY_DEBUG"))

RESULTS_DIR = os.path.join(REPO_PATH, "resultados")


def sep(t):
    print("\n" + "=" * 70); print(t); print("=" * 70)


def build_toy(nonlinear=True):
    """DAG de juguete:  x = s1 + s2 ;  f = 1 si x>=1 (no lineal) o f=x (lineal)."""
    s1 = Node('s1')                                   # fuente (sin args)
    s2 = Node('s2')                                   # fuente (sin args)
    x  = Node('x', lambda a, b: a + b, [s1, s2])      # x = s1 + s2
    fn = (lambda v: (v >= 1).astype(float)) if nonlinear else (lambda v: 1.0 * v)
    f  = Node('f', fn, [x], is_target_node=True)      # el MODELO (sumidero)
    baseline = {'s1': lambda: np.array([0.0]), 's2': lambda: np.array([0.0])}
    target   = {'s1': lambda: np.array([1.0]), 's2': lambda: np.array([1.0])}
    return Graph([s1, s2, x, f], baseline, target)


class _Tee:
    """Escribe a la vez en varios streams (consola + archivo), sin tocar los print()."""
    def __init__(self, *streams):
        self._streams = streams

    def write(self, s):
        for st in self._streams:
            st.write(s)

    def flush(self):
        for st in self._streams:
            st.flush()


def start_logging(nombre):
    """
    Duplica todo lo impreso (stdout) tambien a resultados/<nombre>.txt
    Llamar UNA vez, al inicio del script del ejercicio.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{nombre}.txt")
    log_file = open(path, "w")
    sys.stdout = _Tee(sys.stdout, log_file)
    print(f"(esta salida tambien queda guardada en: {path})")
    return path


def guardar_json(nombre, obj):
    """
    Guarda un objeto (dict/list de valores nativos de Python) como JSON en
    resultados/<nombre>.json -- para tener los VALORES calculados como datos
    estructurados (no solo texto impreso), reutilizables luego en analisis.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{nombre}.json")
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    print(f"(estructurado guardado en: {path})")
    return path


# --- patrones para parsear las lineas que imprime flow.py con verbose=True ---
_RE_ORDEN = re.compile(r"using order \[(.*?)\]")
_RE_ACTIVA_FUENTE = re.compile(r"^turn on edge from external source to (\S+)$")
_RE_CAMBIO_VALOR = re.compile(r"^(\S+) changes from ([\-\d\.]+) to ([\-\d\.]+)$")
_RE_ACTIVA_ARISTA = re.compile(r"^turn on edge (\S+)->(\S+)$")
_RE_CREDITO = re.compile(r"^assign ([\-\d\.]+) credits? to (\S+)->(\S+)$")


def parsear_traza(txt):
    """
    Convierte la traza verbose (texto) de UNA corrida de CreditFlow en una
    "memoria" estructurada: una lista de eventos, EN EL ORDEN EXACTO en que
    ocurrieron, incluyendo -- para cada arista -- el credito acumulado hasta
    ese punto (no solo el delta de ese paso). Esto es exactamente el registro
    de "como se fue calculando el valor de cada arco".

    No reimplementa el algoritmo: parsea la salida REAL de flow.py, asi que
    nunca puede divergir de lo que el algoritmo de verdad hizo.

    Devuelve: list[dict], cada dict con al menos {"paso": int, "tipo": str}.
    """
    eventos = []
    acumulado = {}  # arista (str "A->B") -> credito acumulado EN ESTA corrida
    paso = 0

    for linea in txt.strip().split("\n"):
        linea = linea.strip()
        if not linea:
            continue

        m = _RE_ORDEN.search(linea)
        if m:
            orden = [s.strip() for s in m.group(1).split(",")]
            eventos.append({"paso": paso, "tipo": "orden_sorteado", "orden": orden})
            paso += 1
            continue

        m = _RE_ACTIVA_FUENTE.match(linea)
        if m:
            eventos.append({"paso": paso, "tipo": "activa_fuente", "nodo": m.group(1)})
            paso += 1
            continue

        m = _RE_CAMBIO_VALOR.match(linea)
        if m:
            eventos.append({
                "paso": paso, "tipo": "cambio_valor", "nodo": m.group(1),
                "valor_antes": float(m.group(2)), "valor_despues": float(m.group(3)),
            })
            paso += 1
            continue

        m = _RE_ACTIVA_ARISTA.match(linea)
        if m:
            eventos.append({"paso": paso, "tipo": "activa_arista",
                             "origen": m.group(1), "destino": m.group(2)})
            paso += 1
            continue

        m = _RE_CREDITO.match(linea)
        if m:
            delta = float(m.group(1))
            arista = f"{m.group(2)}->{m.group(3)}"
            acumulado[arista] = acumulado.get(arista, 0.0) + delta
            eventos.append({
                "paso": paso, "tipo": "credito_arista", "arista": arista,
                "delta": delta, "acumulado_en_esta_corrida": acumulado[arista],
            })
            paso += 1
            continue

        # linea reconocida pero no estructurada explicitamente (ej. "background ...")
        eventos.append({"paso": paso, "tipo": "otro", "texto": linea})
        paso += 1

    return eventos


def formatear_eventos(eventos):
    """Version legible en humano de parsear_traza(): una tabla paso a paso."""
    filas = []
    for e in eventos:
        p = f"[{e['paso']:02d}]"
        t = e["tipo"]
        if t == "orden_sorteado":
            filas.append(f"{p} SORTEO   orden de fuentes = {e['orden']}")
        elif t == "activa_fuente":
            filas.append(f"{p} FUENTE   se activa (baseline->target): {e['nodo']}")
        elif t == "cambio_valor":
            filas.append(f"{p} VALOR    {e['nodo']}: {e['valor_antes']} -> {e['valor_despues']}")
        elif t == "activa_arista":
            filas.append(f"{p} ARISTA   se activa {e['origen']} -> {e['destino']}")
        elif t == "credito_arista":
            filas.append(f"{p} CREDITO  {e['arista']:8s}  delta={e['delta']:+.3f}  "
                          f"acumulado_en_esta_corrida={e['acumulado_en_esta_corrida']:.3f}")
        else:
            filas.append(f"{p} ?        {e.get('texto', '')}")
    return "\n".join(filas)


def capturar_ambos_ordenes(intentos=60):
    """
    Repite corridas de CreditFlow (nruns=1, verbose) hasta capturar los 2
    UNICOS ordenes posibles de las 2 fuentes (2! = 2). Usado por Ejercicio 1
    (para mostrar la traza) y Ejercicio 2 (para promediar "a mano").

    Devuelve: {orden_str: (traza_texto, creditos_dict)}
    """
    import io
    import contextlib

    vistos = {}
    for _ in range(intentos):
        if DEBUG and not vistos:
            breakpoint()  # BREAKPOINT: F11 dentro de cf.run() (una pasada, nruns=1)
        cf = CreditFlow(build_toy(), nruns=1, verbose=True, silent=False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cf.run()
        txt = buf.getvalue()
        orden = txt.split("using order")[1].split("\n")[0].strip()
        cred = {f"{a.name}->{b.name}": float(v[0])
                for a, d in cf.edge_credit.items() for b, v in d.items()}
        if orden not in vistos:
            vistos[orden] = (txt, cred)
        if len(vistos) == 2:
            break
    return vistos
