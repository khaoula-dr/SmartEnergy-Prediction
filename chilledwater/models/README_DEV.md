
# SmartEnergy Prediction - Chilled Water

## Building

Moose_education_Ricardo
Category: Education - College Classroom

## Available models

- Linear Regression
- Random Forest
- XGBoost
- Residual Transformer (recommended)

## Installation

python -m pip install -r requirements.txt
python -m pip install -r requirements_transformer.txt

Use a Python version compatible with the training environment.
Check dependency compatibility on the target AWS environment.

## Python integration

import json
from predict_chilledwater_transformer import SmartEnergyPredictor

with open("transformer_example_request.json") as f:
    request = json.load(f)

predictor = SmartEnergyPredictor()

response = predictor.predict(request["history"])

print(response)

## Input

For Transformer: 198 consecutive hourly timestamps.

Each historical observation contains:
- timestamp
- consumption
- airTemperature (nullable)

Use the timestamp convention of the original dataset.

For classical models: at least 175 consecutive hourly
observations and the current outdoor temperature if available.

Missing consumption values are only forward-filled for
up to six consecutive hours. Longer incompatible gaps
cause a validation error.

## Output

Six forecasts: H+1, H+2, H+3, H+4, H+5, H+6.

Each forecast contains its horizon, timestamp and predicted
consumption in the source dataset unit.

## Security

Load only trusted model files.

## Model selection

The recommended model is Residual Transformer, selected
using the common chronological validation period.

Historical test metrics:
- MAE: 13.4240
- RMSE: 23.1311
- R2: 0.9371

Historical test data were already consulted during project
development; these results are not a new external validation.

The application can use the supplied historical data for
demonstration. Live data acquisition is not included.
