from pathlib import Path
import joblib

def load_model(path_models,nombre_modelo):
    model=joblib.load(path_models + nombre_modelo + '.pkl')  
    return model

def load_model_pc(path_models,nombre_modelo):
    model=joblib.load(Path(path_models) / (nombre_modelo + '.pkl'))  
    return model
