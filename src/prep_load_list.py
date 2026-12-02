def load_list(path_data_raw,archivo_csv):
    #cargando columnas data ingesta
    with open(path_data_raw+archivo_csv,'r') as f:
        columnas_df=f.readline().strip().split(',') #lista columnas
    return columnas_df