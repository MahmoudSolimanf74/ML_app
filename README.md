# Laptop Price Predictor

A scikit-learn regression model that estimates a laptop's price from its specs, served by a small FastAPI backend, with a Flutter client for manual entry and batch CSV predictions.

<p align="center">
  <img src="screenshot-01.jpg" width="220" alt="Spec form" />
  <img src="screenshot-03.jpg" width="220" alt="Predicted price" />
  <img src="screenshot-04.jpg" width="220" alt="Manual entry or CSV upload" />
</p>

## How it fits together

```
Flutter client  ──HTTP──▶  FastAPI service  ──▶  scikit-learn pipeline (pipe.pkl)
```

- `main.py` runs the API and exposes two prediction endpoints
- `model.py` loads `ML/model/pipe.pkl` and `ML/model/columns.pkl`, normalises the input, predicts, and converts the result back from log price
- `schemas.py` defines the request and response shapes with Pydantic
- `utils.py` validates the columns of an uploaded CSV
- `ML/data` holds the raw and cleaned datasets and the training notebook
- `ML/model/model.py` holds the training code for the pipeline

## The model

The pipeline (preprocessing plus regressor) is trained on `ML/data/cleaned_data.csv` and saved with joblib. Training targets the log of the price, so predictions are exponentiated before they are returned. Before inference, CPU strings are cleaned (clock speed and punctuation removed), boolean fields are converted to 1 and 0, and text fields are capitalised to match the training data.

## API

| Method | Path | Input | Output |
| :--- | :--- | :--- | :--- |
| POST | `/predict/manual` | JSON with `Company`, `TypeName`, `Ram`, `Weight`, `touch_screen`, `IPS_display`, `PPI`, `CPU`, `SSD`, `HDD`, `GPU_brand`, `OS` | `{"price": 1073}` |
| POST | `/predict/csv` | CSV upload with the same columns plus `Price_euros` | `{"prediction": [1073, 899, ...]}` |

FastAPI also serves interactive docs at `/docs`.

## Run the API

```bash
pip install -r req.txt
uvicorn main:app --reload
```

Then open `http://127.0.0.1:8000/docs` to try both endpoints.

## The Flutter client

Two ways to predict from the phone: type one laptop's specs, or upload a CSV and get predictions for every row. Screenshots are in `screenshots/`; the client source is not in this repo yet.

## Run the notebook

```bash
cd ML/data
jupyter notebook laptop-price-forcast.ipynb
```

## Cleanup on the list

- `__pycache__/` is committed; remove it and add a `.gitignore` for Python
- `model.py` exists at the root and again under `ML/model/`; keep one
- Add the Flutter client source, or link to its repo

## Contact

Mahmoud Soliman · MahmoudSolimanf74@gmail.com
