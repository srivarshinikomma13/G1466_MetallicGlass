# G1466_MetallicGlass
Machine Learning Based Prediction and Recommendation of Metallic Glass-Forming Alloys

The original research implementation and its datasets, models, and reports remain in `metallic_glass_gfa/`. The repository root also contains a self-contained GlassFormAI prototype for examining one example alloy.

## GlassFormAI outcome

Enter an alloy formula and click **Train, test, and predict GFA**. The app checks and normalizes the alloy composition, compares selected regressors on a shared 80/20 holdout split, reports evaluation metrics, then refits the inference models on all valid rows and predicts the example alloy's available properties and GFA-related indicators (`Dmax`, `Zmax`, and `Tx - Tg`). Indicators are model estimates, not a calibrated probability or universal good/poor classification.

## Run GlassFormAI

Use Python 3.10 or newer from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app loads `data/demo_alloys.csv` automatically; it has no upload step. Its example alloy is `Ag1Al19.8Co19.8Cu4.95Zr54.45`. The bundled property values are synthetic and demonstrate the workflow only. Replace the CSV with experimental measurements before using predictions in research conclusions. See [metallic_glass_gfa/README.md](metallic_glass_gfa/README.md) for the existing research implementation's instructions.
