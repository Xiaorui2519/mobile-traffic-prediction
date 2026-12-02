---
title: Mobile Traffic Forecast
sdk: docker
app_port: 7860
---

# Mobile Traffic Forecasting API

This API uses the fitted linear regression pipeline from the
[mobile traffic prediction project](https://github.com/Xiaorui2519/mobile-traffic-prediction/tree/089d98d52832035f9b00b55e5805562583b660f7)
to forecast activity for the next hour in Milan grid square 1. Predictions are
in the dataset's relative activity units.

## Run in Windows PowerShell

Open PowerShell in the `fastapi-demo` folder with Python 3.13 installed. Create the virtual environment and
install dependencies the first time you set up the demo.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Train and export the pipeline using the project's processed hourly CSV, then
start the server. Training uses the original 480 training hours and verifies
the MAE of 5.046 (rounded) on the 216 holdout hours before saving the model to
`models/traffic_model.joblib`. The server loads the saved pipeline at startup.

```powershell
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Keep the terminal open while using the API. Press Ctrl+C to stop the server.

## Run with Docker

Build the image from this folder. The build reproduces the original held-out
score and saves the trained pipeline inside the image.

```powershell
docker build -t mobile-traffic-forecast .
docker run --rm -p 127.0.0.1:8000:7860 mobile-traffic-forecast
```

Open the [local forecast page](http://127.0.0.1:8000/).

## Publish a public demo

On Render, create a Docker web service from the `render-demo` branch, set the
root directory to `serving`, and use `/health` as the health check path.
The container listens on Render's `PORT` environment variable.

Create a public [Hugging Face Docker Space](https://huggingface.co/docs/hub/spaces-sdks-docker)
and add the source files, including the processed CSV at the original path.
This README declares the Docker SDK and port 7860. The Space builds the image
and serves the forecast page, `/health`, and `/docs`. Use the HTTPS app URL
provided by the Space to share the demo.

## Try the API

Open the [forecast page](http://127.0.0.1:8000/) and click **Get forecast** with the
prefilled values, or enter your own. The page shows the prediction in relative
activity units.

To inspect raw requests and responses, open the
[interactive docs](http://127.0.0.1:8000/docs).

1. Expand `GET /health`, click **Try it out**, then **Execute**. The API returns
   HTTP 200 and `{"status":"ok"}`.
2. Expand `POST /predict`, click **Try it out**, and submit this JSON.

   ```json
   {"lag_1":80.5,"lag_2":75.2,"lag_24":90.0,"hour":9}
   ```

   The API returns HTTP 200 with a numeric `prediction` (about `75.36` for this
   input). The example forecasts 09:00–10:00 Europe/Rome time using activity from
   1, 2, and 24 hours earlier.
3. Change `hour` to `30` and submit again. The API returns HTTP 422 and identifies
   `hour` as invalid. Remove `lag_1` from the original request to see a missing-field
   error.

You can also send the request from another PowerShell terminal.

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body '{"lag_1":80.5,"lag_2":75.2,"lag_24":90.0,"hour":9}'
```

## Read the code

- `FastAPI(...)` creates the application.
- `TrafficInput` defines the required fields and their validation rules.
- `@app.get(...)` and `@app.post(...)` connect HTTP requests to Python functions.
- `data: TrafficInput` tells FastAPI to validate the JSON before calling `predict`.
- `predict` passes the validated features to the saved pipeline, which applies
  hour encoding and then runs linear regression.
- `/echo` returns the validated input so you can inspect the request format.

Uvicorn runs the server. In `main:app`, `main` refers to `main.py` and `app` is the
FastAPI object. The `--reload` flag restarts the server when source files change.

[FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/first-steps/)
