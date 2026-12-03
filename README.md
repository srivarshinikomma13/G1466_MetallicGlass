# G1466_MetallicGlass
Machine Learning Based Prediction and Recommendation of Metallic Glass-Forming Alloys

The original research implementation and its datasets, models, and reports remain in `metallic_glass_gfa/`. The repository root also contains a self-contained GlassFormAI prototype for examining one example alloy.

## GlassFormAI outcome

The app automatically runs the default analysis when opened. Enter an alloy formula and click **Train, test, and predict GFA** to refresh the results after changing the formula, properties, or models. The app checks and normalizes the alloy composition, compares selected regressors on a shared 80/20 holdout split, reports evaluation metrics, then refits the inference models on all valid rows and predicts the example alloy's available properties and GFA-related indicators (`Dmax`, `Zmax`, and `Tx - Tg`). Indicators are model estimates, not a calibrated probability or universal good/poor classification.

## Run GlassFormAI

Use Python 3.10 or newer from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app loads `data/demo_alloys.csv` automatically; it has no upload step. Its example alloy is `Ag1Al19.8Co19.8Cu4.95Zr54.45`. The bundled property values are synthetic and demonstrate the workflow only. Replace the CSV with experimental measurements before using predictions in research conclusions. See [metallic_glass_gfa/README.md](metallic_glass_gfa/README.md) for the existing research implementation's instructions.

## Run with Docker

From the repository root, build and start the GlassFormAI container:

```powershell
docker build -t glassformai .
docker run --rm --name glassformai -p 8501:8501 glassformai
```

Open `http://localhost:8501` and click **Train, test, and predict GFA** to display the outcome. Docker makes the app available on this computer; sharing it over the internet requires deploying the image to a hosting service.

## Deploy publicly on Render

The root `render.yaml` configures a free Render web service that builds this Dockerfile. Push the repository to GitHub, sign in at [Render](https://dashboard.render.com/), create a Blueprint, and select this repository and its `main` branch. Render will build and deploy the app and assign a public `onrender.com` URL. Free services can spin down while idle, so the first visit after inactivity may take about a minute. Click **Train, test, and predict GFA** after the app loads.
