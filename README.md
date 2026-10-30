# PowerPredictor

An independent synthetic-data demonstration for reviewing electricity-consumption changes across small enterprises. It helps demonstrate how an analyst could prioritise follow-up; it does not establish financial distress, creditworthiness or business impact.

## Run locally

Use Python 3.11 or later. From this repository directory:

```sh
python -m venv .venv
# Activate .venv using your shell
python -m pip install -r requirements.txt
python generate_data.py
python train_demo.py
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

The generator creates 2,880 monthly rows for 80 fictional enterprises over 36 months, using seed 42 and a fixed reference date of 2026-10-01. Names, registration identifiers and coordinates are fictional. CSV files and model artefacts are generated locally and excluded from Git.

## Implementation

- Feature engineering: linear slope, recent consumption changes, variability and mean consumption.
- Standardised KMeans clustering (four groups) in the training script.
- Random forest demonstration trained on labels derived from the consumption-drop feature itself. This is rule imitation, not independently validated prediction. Training and dashboard features both use a 36-month window.
- Streamlit and Plotly: overview, district/sector filters, per-enterprise analysis, alerts and a rule-based advisor. The advisor is not an LLM; its current response is based on enterprise data, not natural-language question understanding.
- Empty filter combinations display a message instead of crashing. The gauge is a fixed visual mapping of the class, not a probability. Acknowledge buttons display a transient message; they do not persist a reviewed decision.

The original notebook is retained for provenance. Use the standalone scripts for reproducible local execution. Notebook saved outputs and an embedded tunnel credential were removed; no public tunnel is required. Previously exposed credentials must be revoked by their owner.

## Verification

Run `python verify_demo.py` after generating data and training. It checks row counts, finite predictions, dashboard pages, filters and empty selections through Streamlit AppTest. See `evidence/verification.json` for the actual run. Tests establish executable behaviour, not business accuracy.

## Next evaluation

Obtain permitted longitudinal data and independent outcome labels, define a temporal holdout, compare against the simple drop rule, and measure false alarms and analyst review effort. Do not report training fit as forecasting or distress accuracy.
