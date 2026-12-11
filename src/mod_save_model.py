from pathlib import Path
import joblib
def save_model(modelf,path_models,nombre_modelo):
    joblib.dump(modelf, path_models + nombre_modelo + '.pkl')
    print("modelo guardado")
    
def save_model_pc(modelf,path_models,nombre_modelo):
    joblib.dump(modelf, Path(path_models) / (nombre_modelo + '.pkl'))
    print("modelo guardado")
