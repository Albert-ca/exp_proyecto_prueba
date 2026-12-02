import csv
from pathlib import Path
def save_list(ruta_raw,lista_csv,listmem):
    with open(ruta_raw+lista_csv,'w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(listmem)

def save_list_pc(ruta_raw,lista_csv,listmem):
    with open(Path(ruta_raw) / lista_csv,'w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(listmem)