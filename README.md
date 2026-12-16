# ApexF1 Incident Intelligence

A Streamlit app that directly queries the OpenF1 API and applies transparent,
rule-based checks for spin-like telemetry anomalies and race-control incident reports.

## Files
- `app.py` — complete Streamlit application
- `requirements.txt` — Python dependencies

## Run locally
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a public GitHub repository.
2. Upload `app.py` and `requirements.txt` to the repository root.
3. In Streamlit Community Cloud, create an app from that repository.
4. Set the main file path to `app.py`.

No OpenF1 API key is required for historical data. Historical OpenF1 data is
available from 2023 onward. Real-time data access may require an OpenF1 plan.

## Important limitations
This first release is a rule-based research prototype, not a trained AI model.
A sudden speed loss is not proof of a spin or crash. Race-control text is retained
as a report, not treated as conclusive evidence. OpenF1 location data is approximate
and does not provide lateral track placement.
