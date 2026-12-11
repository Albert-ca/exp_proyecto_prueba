import csv
from pathlib import Path


def load_list(path_data_raw,archivo_csv):
    #cargando columnas data ingesta
    with open(path_data_raw+archivo_csv,'r') as f:
        columnas_df=f.readline().strip().split(',') #lista columnas
    return columnas_df


def load_list_pc(path_data_raw, archivo_csv):
    """Carga la primera fila del CSV como una lista de nombres."""
    with open(Path(path_data_raw) / archivo_csv, 'r', newline='') as f:
        return next(csv.reader(f), [])
