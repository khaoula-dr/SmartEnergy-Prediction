
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

from predict_chilledwater import (
    clean_consumption,
    make_features,
    ChilledWaterPredictor
)


class ResidualEnergyTransformer(nn.Module):

    def __init__(self, config):

        super().__init__()

        d_model = config["d_model"]
        output_dim = config["output_dim"]
        self.lag0_index = config["lag0_index"]

        self.input_projection = nn.Linear(
            config["input_dim"], d_model
        )

        self.positional_encoding = nn.Parameter(
            torch.zeros(
                1, config["sequence_length"], d_model
            )
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=config["nhead"],
            dim_feedforward=config["dim_feedforward"],
            dropout=config["dropout"],
            activation="gelu",
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config["num_layers"]
        )

        self.output_layer = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(32, output_dim)
        )

        self.register_buffer("lag0_mean", torch.zeros(()))
        self.register_buffer("lag0_scale", torch.ones(()))
        self.register_buffer("target_mean", torch.zeros(output_dim))
        self.register_buffer("target_scale", torch.ones(output_dim))

    def forward(self, x):

        current = (
            x[:, -1, self.lag0_index] * self.lag0_scale
            + self.lag0_mean
        )

        baseline = (
            current.unsqueeze(1) - self.target_mean
        ) / self.target_scale

        x = self.input_projection(x)

        x = x + self.positional_encoding[:, :x.size(1), :]

        x = self.transformer_encoder(x)

        correction = self.output_layer(x[:, -1, :])

        return baseline + correction


class ChilledWaterTransformerPredictor:

    def __init__(self, models_dir=None):

        self.models_dir = (
            Path(models_dir)
            if models_dir is not None
            else Path(__file__).resolve().parent
        )

        with open(
            self.models_dir / "chilledwater_transformer_config.json",
            encoding="utf-8"
        ) as f:

            self.config = json.load(f)

        self.preprocessing = joblib.load(
            self.models_dir /
            "chilledwater_transformer_preprocessing.pkl"
        )

        self.model = ResidualEnergyTransformer(self.config)

        self.model.load_state_dict(
            torch.load(
                self.models_dir /
                "chilledwater_transformer_model.pth",
                map_location="cpu",
                weights_only=True
            )
        )

        self.model.eval()

    def prepare_input(self, history, air_temperature=None):

        df = pd.DataFrame(history).copy()

        df["timestamp"] = pd.to_datetime(
            df["timestamp"], errors="raise"
        )

        if df["timestamp"].isna().any():
            raise ValueError("Timestamps invalides.")

        if df["timestamp"].duplicated().any():
            raise ValueError("Timestamps dupliques.")

        if df["timestamp"].dt.tz is not None:
            raise ValueError(
                "Utiliser la convention temporelle du dataset."
            )

        df = df.sort_values("timestamp").tail(
            self.config["history_hours"]
        ).reset_index(drop=True)

        if len(df) != self.config["history_hours"]:
            raise ValueError(
                "198 observations horaires sont necessaires."
            )

        if not df["timestamp"].diff().dropna().eq(
            pd.Timedelta(hours=1)
        ).all():
            raise ValueError(
                "Historique horaire non continu."
            )

        df["consumption"] = pd.to_numeric(
            df["consumption"], errors="raise"
        ).astype(float)

        if (
            np.isinf(df["consumption"]).any()
            or (df["consumption"] < 0).any()
        ):
            raise ValueError("Consommation invalide.")

        if "airTemperature" not in df.columns:
            df["airTemperature"] = np.nan

        df["airTemperature"] = pd.to_numeric(
            df["airTemperature"], errors="raise"
        ).astype(float)

        if air_temperature is not None:
            df.loc[
                df.index[-1], "airTemperature"
            ] = float(air_temperature)

        if np.isinf(df["airTemperature"]).any():
            raise ValueError("Temperature invalide.")

        # Same feature engineering as the training notebook
        features = make_features(
            clean_consumption(
                df[["timestamp", "consumption", "airTemperature"]]
            )
        )

        sequence = features[
            self.config["feature_cols"]
        ].tail(
            self.config["sequence_length"]
        )

        required_columns = [
            c for c in self.config["feature_cols"]
            if c != "airTemperature"
        ]

        if not np.isfinite(
            sequence[required_columns].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Historique de consommation insuffisant."
            )

        sequence = sequence.to_numpy(dtype=np.float32)

        sequence = self.preprocessing[
            "feature_imputer"
        ].transform(sequence)

        sequence = self.preprocessing[
            "feature_scaler"
        ].transform(sequence)

        tensor = torch.tensor(
            sequence, dtype=torch.float32
        ).unsqueeze(0)

        origin = df["timestamp"].iloc[-1]

        return tensor, origin

    def predict(self, history, air_temperature=None):

        tensor, origin = self.prepare_input(
            history, air_temperature
        )

        with torch.no_grad():

            prediction = self.model(tensor).numpy()

        prediction = self.preprocessing[
            "target_scaler"
        ].inverse_transform(prediction)[0]

        if not np.isfinite(prediction).all():
            raise ValueError("Prediction invalide.")

        return {
            "building": self.config["building"],
            "energy_type": "chilledwater",
            "model": "transformer_residual",
            "origin": origin.isoformat(),
            "forecasts": [
                {
                    "horizon_hours": h,
                    "timestamp": (
                        origin + pd.Timedelta(hours=h)
                    ).isoformat(),
                    "consumption": float(prediction[i])
                }
                for i, h in enumerate(
                    self.config["forecasting_horizons"]
                )
            ]
        }


class SmartEnergyPredictor:

    def __init__(
        self,
        models_dir=None,
        model_name="transformer_residual"
    ):

        if model_name == "transformer_residual":

            self.predictor = ChilledWaterTransformerPredictor(
                models_dir
            )

        else:

            self.predictor = ChilledWaterPredictor(
                models_dir, model_name
            )

    def predict(self, history, air_temperature=None):

        return self.predictor.predict(
            history, air_temperature
        )
