"""SmartEnergy Prediction — inférence Chilled Water, sans réentraînement."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
FEATURE_COLS = ['hour', 'day_of_week', 'month', 'day', 'is_weekend', 'lag_1', 'lag_24', 'lag_168', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'rolling_mean_24', 'rolling_std_24', 'rolling_mean_168', 'airTemperature', 'lag_0', 'lag_2', 'lag_3', 'lag_6', 'rolling_mean_3', 'rolling_mean_6', 'rolling_mean_12', 'diff_1', 'diff_3']
TARGET_COLS = [f"target_h{h}" for h in range(1, 7)]
HORIZONS = list(range(1, 7))
HISTORY_HOURS = 175

def clean_consumption(frame):
    """Conserver la mesure originale et imputer uniquement depuis le passé."""
    out = frame.copy()
    out["consumption_original"] = out["consumption"]
    out["was_missing"] = out["consumption"].isna()
    out["consumption"] = out["consumption"].ffill(limit=6)
    return out

def make_features(frame):
    """Créer exactement les 25 entrées utilisées à l'entraînement et en production."""
    out = frame.copy()
    ts = out["timestamp"].dt
    out["hour"] = ts.hour
    out["day_of_week"] = ts.day_of_week
    out["month"] = ts.month
    out["day"] = ts.day
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    y = out["consumption"]
    for lag in [1, 24, 168, 0, 2, 3, 6]:
        out[f"lag_{lag}"] = y.shift(lag)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["day_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7)
    out["day_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7)
    past = y.shift(1)
    for window in [24, 168, 3, 6, 12]:
        out[f"rolling_mean_{window}"] = past.rolling(window).mean()
    out["rolling_std_24"] = past.rolling(24).std()
    out["diff_1"] = y.diff(1)
    out["diff_3"] = y.diff(3)
    return out

def build_input(history, air_temperature=None):
    """175 horodatages horaires jusqu'à t inclus; température extérieure à t ou None."""
    frame = pd.DataFrame(history)[["timestamp", "consumption"]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    if frame["timestamp"].isna().any() or frame["timestamp"].duplicated().any():
        raise ValueError("Les timestamps doivent être valides et uniques.")
    if frame["timestamp"].dt.tz is not None:
        raise ValueError("Utiliser des timestamps sans fuseau, dans la convention du dataset.")
    frame = frame.sort_values("timestamp").tail(HISTORY_HOURS).reset_index(drop=True)
    if len(frame) != HISTORY_HOURS or not frame["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Fournir 175 timestamps horaires consécutifs jusqu'à t inclus.")
    frame["consumption"] = pd.to_numeric(frame["consumption"], errors="raise").astype(float)
    if np.isinf(frame["consumption"]).any() or (frame["consumption"] < 0).any():
        raise ValueError("Consommation négative ou infinie.")
    frame["airTemperature"] = np.nan
    if air_temperature is not None:
        temp = float(air_temperature)
        if np.isinf(temp):
            raise ValueError("Température infinie.")
        frame.loc[frame.index[-1], "airTemperature"] = temp
    features = make_features(clean_consumption(frame))
    row = features.iloc[[-1]][FEATURE_COLS]
    required = [col for col in FEATURE_COLS if col != "airTemperature"]
    if row[required].isna().any(axis=None):
        raise ValueError("Historique insuffisant après traitement des valeurs manquantes.")
    return row, frame["timestamp"].iloc[-1]


class ChilledWaterPredictor:
    """Charger une fois les modèles de confiance, puis appeler predict pour chaque demande."""
    def __init__(self, bundle_dir=None, model_name=None):
        self.bundle_dir = Path(bundle_dir) if bundle_dir is not None else Path(__file__).resolve().parent
        self.config = json.loads((self.bundle_dir / "chilledwater_model_config.json").read_text(encoding="utf-8"))
        self.model_name = model_name or self.config["recommended_model"]
        if self.model_name not in self.config["model_files"]:
            raise ValueError("Modèle inconnu. Choix : " + ", ".join(self.config["model_files"]))
        if self.config["feature_cols"] != FEATURE_COLS:
            raise ValueError("Configuration incompatible avec le prétraitement.")
        self.model = joblib.load(self.bundle_dir / self.config["model_files"][self.model_name])

    def predict(self, history, air_temperature=None):
        row, origin = build_input(history, air_temperature)
        values = np.asarray(self.model.predict(row), dtype=float)
        if values.shape != (1, 6) or not np.isfinite(values).all():
            raise ValueError("Sortie du modèle invalide.")
        return {"building": self.config["building"], "energy_type": "chilledwater",
                "model": self.model_name, "origin": origin.isoformat(),
                "forecasts": [{"horizon_hours": h,
                               "timestamp": (origin + pd.Timedelta(hours=h)).isoformat(),
                               "consumption": float(values[0, h-1])} for h in HORIZONS]}
