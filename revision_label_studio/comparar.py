import glob, itertools
import pandas as pd
from sklearn.metrics import cohen_kappa_score

def estado(clase):
    return clase.str.endswith("___healthy").map({True: "sana", False: "enferma"})

def cultivo(clase):
    return clase.str.split("___").str[0]

def comparar(a, b):
    return f"{(a == b).mean():6.1%}  kappa {cohen_kappa_score(a, b):.2f}"

clave = pd.read_csv("revision_label_studio/clave.csv")
clave["estado_dataset"], clave["cultivo_dataset"] = estado(clave.etiqueta_dataset), cultivo(clave.etiqueta_dataset)
clave["estado_modelo"], clave["cultivo_modelo"] = estado(clave.prediccion_modelo), cultivo(clave.prediccion_modelo)
# Errores del modelo que una persona puede detectar: cambian el estado o el cultivo
clave["error_detectable"] = (clave.tipo == "error") & ((clave.estado_dataset != clave.estado_modelo) | (clave.cultivo_dataset != clave.cultivo_modelo))

revisores = {}
for f in sorted(glob.glob("revision_label_studio/export_*.csv")):
    nombre = f.split("export_")[-1][:-4]
    ex = pd.read_csv(f)
    ex["archivo"] = ex["image"].str.extract(r"(revision_\d{3}\.jpg)", expand=False)
    ex["cultivo_revisor"] = ex["cultivo"].str.split(" (", regex=False).str[0]
    d = clave.merge(ex[["archivo", "estado", "cultivo_revisor"]], on="archivo")
    revisores[nombre] = d.set_index("archivo")
    m = d.estado != "no se puede determinar"
    det = d[d.error_detectable]
    print(f"\n== {nombre}: {len(d)} imágenes revisadas ({(~m).sum()} 'no se puede determinar')")
    print(f"Estado vs dataset:   {comparar(d.estado[m], d.estado_dataset[m])}")
    print(f"Estado vs modelo:    {comparar(d.estado[m], d.estado_modelo[m])}")
    print(f"Cultivo vs dataset:  {comparar(d.cultivo_revisor, d.cultivo_dataset)}")
    print(f"Cultivo vs modelo:   {comparar(d.cultivo_revisor, d.cultivo_modelo)}")
    print(f"Errores del modelo detectables (cambian estado o cultivo): {len(det)} de {(d.tipo == 'error').sum()}")
    print(f"  el revisor coincide con el dataset en {((det.estado == det.estado_dataset) & (det.cultivo_revisor == det.cultivo_dataset)).sum()}, "
          f"con el modelo en {((det.estado == det.estado_modelo) & (det.cultivo_revisor == det.cultivo_modelo)).sum()}")
for a, b in itertools.combinations(revisores, 2):
    A, B = revisores[a], revisores[b]
    c = A.index.intersection(B.index)
    print(f"\n{a} vs {b} ({len(c)} imágenes): estado {comparar(A.loc[c, 'estado'], B.loc[c, 'estado'])} | "
          f"cultivo {comparar(A.loc[c, 'cultivo_revisor'], B.loc[c, 'cultivo_revisor'])}")