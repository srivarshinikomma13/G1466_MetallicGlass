from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


ELEMENTS = """
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La
Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po
At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg
Cn Nh Fl Mc Lv Ts Og
""".split()
ELEMENT_SET = set(ELEMENTS)
FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d+(?:\.\d*)?|\.\d+)?")
DEMO_PATH = Path(__file__).parent / "data" / "demo_alloys.csv"
MODEL_NAMES = ["Random forest", "Extra trees", "Gradient boosting", "Ridge regression"]
EXAMPLE_FORMULA = "Ag1Al19.8Co19.8Cu4.95Zr54.45"


def composition_features(formula: str) -> dict[str, float]:
    """Convert a plain elemental formula into atomic fractions."""
    compact = re.sub(r"\s+", "", str(formula))
    if not compact:
        raise ValueError("Composition is empty.")

    amounts: dict[str, float] = {}
    cursor = 0
    for match in FORMULA_TOKEN.finditer(compact):
        if match.start() != cursor:
            raise ValueError(f"Invalid composition near '{compact[cursor:]}'.")
        element, amount_text = match.groups()
        if element not in ELEMENT_SET:
            raise ValueError(f"'{element}' is not a recognized element symbol.")
        amount = float(amount_text) if amount_text else 1.0
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("Element amounts must be positive finite numbers.")
        amounts[element] = amounts.get(element, 0.0) + amount
        cursor = match.end()

    if cursor != len(compact) or not amounts:
        raise ValueError(f"Could not parse composition '{formula}'.")

    total = sum(amounts.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("The total composition amount must be finite and positive.")
    return {element: amounts.get(element, 0.0) / total for element in ELEMENTS}


def find_composition_column(data: pd.DataFrame) -> str:
    preferred = {"composition", "formula", "alloy", "alloy composition", "chemical composition"}
    for column in data.columns:
        if str(column).strip().casefold() in preferred:
            return column

    for column in data.select_dtypes(include=["object", "string"]).columns:
        values = data[column].dropna().astype(str).head(10)
        if len(values) and sum(_is_composition(value) for value in values) >= max(1, len(values) // 2):
            return column
    raise ValueError("Add a composition column named Composition, Formula, or Alloy.")


def _is_composition(value: str) -> bool:
    try:
        composition_features(value)
        return True
    except ValueError:
        return False


def _make_model(model_name: str):
    if model_name == "Random forest":
        return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
    if model_name == "Extra trees":
        return ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=1)
    if model_name == "Gradient boosting":
        return GradientBoostingRegressor(random_state=42)
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


@st.cache_data(show_spinner=False)
def train_models(
    data: pd.DataFrame, target_cols: list[str], model_names: list[str], composition_col: str
) -> tuple[dict, pd.DataFrame, dict[str, dict[str, pd.Series]]]:
    models = {}
    metric_rows = []
    importances = {}

    feature_rows = []
    feature_indices = []
    for index, formula in data[composition_col].items():
        if pd.isna(formula):
            continue
        try:
            feature_rows.append(composition_features(str(formula)))
            feature_indices.append(index)
        except ValueError:
            continue
    if not feature_rows:
        return models, pd.DataFrame(), importances

    feature_matrix = pd.DataFrame(feature_rows, index=feature_indices)
    for target in target_cols:
        values = pd.to_numeric(data[target], errors="coerce")
        target_values = values.reindex(feature_matrix.index)
        valid = target_values.notna() & np.isfinite(target_values)
        features = feature_matrix.loc[valid]
        features = features.loc[:, features.any(axis=0)]
        target_values = target_values.loc[valid].to_numpy(dtype=float)
        if len(target_values) < 5:
            continue

        x_train, x_test, y_train, y_test = train_test_split(
            features, target_values, test_size=max(1, math.ceil(len(target_values) * 0.2)), random_state=42
        )
        models[target] = {}
        importances[target] = {}
        for model_name in model_names:
            evaluation_model = _make_model(model_name)
            evaluation_model.fit(x_train, y_train)
            predictions = evaluation_model.predict(x_test)
            metric_rows.append(
                {
                    "Property": target,
                    "Model": model_name,
                    "Training rows": len(x_train),
                    "Test rows": len(x_test),
                    "MAE": mean_absolute_error(y_test, predictions),
                    "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
                    "R²": r2_score(y_test, predictions) if len(y_test) > 1 else np.nan,
                }
            )

            final_model = _make_model(model_name)
            final_model.fit(features, target_values)
            models[target][model_name] = (final_model, list(features.columns))
            if hasattr(final_model, "feature_importances_"):
                importances[target][model_name] = pd.Series(
                    final_model.feature_importances_, index=features.columns
                ).sort_values(ascending=False)
        if not importances[target]:
            del importances[target]

    return models, pd.DataFrame(metric_rows), importances


def main() -> None:
    st.set_page_config(page_title="GlassFormAI", page_icon="🧪", layout="wide")
    st.title("GlassFormAI")
    st.caption("A dataset-based baseline for alloy-property modeling.")
    st.write(
        "**Project outcome:** GlassFormAI checks an example alloy formula, compares selected "
        "models on held-out data, and estimates GFA indicators (Dmax, Zmax, and Tx − Tg when "
        "the corresponding measurements are available). It ranks compositions already in the "
        "dataset; its estimates are not a universal GFA class or experimental validation."
    )
    st.info(
        "The default analysis runs automatically. After changing the formula, properties, or "
        "models, click the button to refresh the results."
    )
    st.write(f"**Example alloy:** `{EXAMPLE_FORMULA}`")
    formula_to_examine = st.text_input(
        "Alloy formula to analyze", value=EXAMPLE_FORMULA, key="gfa_example_formula"
    )
    try:
        inspected_features = composition_features(formula_to_examine)
        example_formula_valid = True
        inspected_elements = [
            {"Element": element, "Atomic %": fraction * 100}
            for element, fraction in inspected_features.items()
            if fraction > 0
        ]
        st.success(f"Composition check passed: {len(inspected_elements)} elements, normalized to 100 atomic %.")
        with st.expander("Inspect atomic composition"):
            st.dataframe(pd.DataFrame(inspected_elements), width="stretch", hide_index=True)
    except ValueError as exc:
        example_formula_valid = False
        st.error(f"Composition check failed: {exc}")

    try:
        data = pd.read_csv(DEMO_PATH)
        composition_col = find_composition_column(data)
    except (OSError, ValueError) as exc:
        st.error(f"Dataset error: {exc}")
        st.stop()

    formula_valid = data[composition_col].notna() & data[composition_col].astype(str).map(_is_composition)
    numeric_counts = {}
    for column in data.select_dtypes(include=[np.number]).columns:
        values = pd.to_numeric(data[column], errors="coerce")
        numeric_counts[column] = int((formula_valid & values.notna() & np.isfinite(values)).sum())
    numeric_cols = [column for column, count in numeric_counts.items() if count >= 5]
    st.write(
        f"Composition checks: **{int(formula_valid.sum()):,} valid**, "
        f"**{int((~formula_valid).sum()):,} missing or invalid** out of **{len(data):,} rows**."
    )
    with st.expander("Dataset quality checks"):
        quality = pd.DataFrame(
            [
                {
                    "Property": column,
                    "Usable rows": count,
                    "Status": "Ready" if count >= 5 else "Needs at least 5 rows",
                }
                for column, count in numeric_counts.items()
            ]
        )
        if quality.empty:
            st.warning("No numeric property columns were found.")
        else:
            st.dataframe(quality, width="stretch", hide_index=True)
    if not numeric_cols:
        st.error("The dataset needs at least one property with five finite values paired with valid formulas.")
        st.stop()

    st.info("Using the bundled synthetic example dataset. Its values are not experimental measurements.")
    st.write(f"Loaded **{len(data):,} rows**. Composition column: **{composition_col}**.")
    with st.expander("Preview dataset"):
        st.dataframe(data.head(20), width="stretch")

    target_cols = st.multiselect("Properties to model", numeric_cols, default=numeric_cols)
    model_names = st.multiselect(
        "Models to train and compare", MODEL_NAMES, default=MODEL_NAMES
    )

    run_analysis = st.button(
        "🚀 Train, test, and predict GFA",
        type="primary",
        width="stretch",
        disabled=not example_formula_valid,
    )
    if run_analysis or (
        "gfa_models" not in st.session_state and target_cols and model_names
    ):
        if not target_cols:
            st.error("Choose at least one numeric property to model.")
        elif not model_names:
            st.error("Choose at least one regression model to train and test.")
        else:
            with st.spinner("Training and evaluating models..."):
                try:
                    models, metrics, importances = train_models(
                        data, target_cols, model_names, composition_col
                    )
                except (ValueError, TypeError) as exc:
                    st.error(f"Training error: {exc}")
                    st.stop()
                st.session_state["gfa_models"] = models
                st.session_state["gfa_metrics"] = metrics
                st.session_state["gfa_importances"] = importances
                st.session_state["gfa_model_names"] = model_names
                st.session_state["gfa_target_cols"] = list(target_cols)
                st.session_state["gfa_raw"] = data.copy()
                st.session_state["gfa_composition_col"] = composition_col
            st.success("Training completed.")

    if any(
        key not in st.session_state
        for key in ("gfa_models", "gfa_model_names", "gfa_target_cols")
    ):
        st.info("Enter an alloy formula, then train and test models to see its GFA estimates.")
        st.stop()

    if (
        st.session_state["gfa_target_cols"] != target_cols
        or st.session_state["gfa_model_names"] != model_names
    ):
        st.info("Your property or model selection changed. Run training again to refresh the evaluation and prediction.")
        st.stop()

    models = st.session_state["gfa_models"]
    metrics = st.session_state["gfa_metrics"]
    importances = st.session_state["gfa_importances"]
    if not models:
        st.error("No models were trained. Each selected property needs at least 5 valid finite values and formulas.")
        st.stop()
    model_for_estimates = st.selectbox(
        "Model for predictions and recommendations", model_names, key="gfa_model_for_estimates"
    )
    st.caption("Models are tested on a held-out split; the selected inference model is then refit using all valid rows.")

    st.subheader("Holdout model evaluation")
    st.caption("All selected regressors use the same random 80/20 split (seed 42) for comparison.")
    st.dataframe(metrics.sort_values(["Property", "MAE"]), width="stretch", hide_index=True)
    st.caption("MAE and RMSE use each target property's units. R² is unavailable for a one-row test split.")
    st.subheader("Dataset summary")
    st.write(f"Composition rows: **{len(data):,}**")
    st.write(f"Properties successfully modelled: **{', '.join(models)}**")

    try:
        x_example = pd.DataFrame([composition_features(formula_to_examine)])
        result = {
            target: float(model.predict(x_example[feature_cols])[0])
            for target, target_models in models.items()
            for model, feature_cols in [target_models[model_for_estimates]]
        }
        normalized_results = {
            re.sub(r"[^a-z0-9]", "", target.casefold()): (target, value)
            for target, value in result.items()
        }
        st.subheader("Example alloy prediction")
        st.caption(f"Composition: {formula_to_examine} | Model: {model_for_estimates}")
        gfa_target_names = {
            name
            for key, (name, _) in normalized_results.items()
            if key.startswith(("dmax", "zmax"))
        }
        property_results = {
            target: value for target, value in result.items() if target not in gfa_target_names
        }
        if property_results:
            metric_cols = st.columns(len(property_results))
            for index, (target, value) in enumerate(property_results.items()):
                unit = "K" if target.casefold() in {"tg", "tx", "tl"} else ""
                metric_cols[index].metric(target, f"{value:.3f}{' ' + unit if unit else ''}")
        st.dataframe(pd.DataFrame([{"Composition": formula_to_examine, **result}]), width="stretch")
        st.subheader("Glass-forming ability indicators")
        dmax_targets = [
            (name, value)
            for key, (name, value) in normalized_results.items()
            if key.startswith("dmax")
        ]
        zmax_targets = [
            (name, value)
            for key, (name, value) in normalized_results.items()
            if key.startswith("zmax")
        ]
        tg_value = next(
            (value for key, (_, value) in normalized_results.items() if key.startswith("tg")), None
        )
        tx_value = next(
            (value for key, (_, value) in normalized_results.items() if key.startswith("tx")), None
        )
        indicator_count = len(dmax_targets) + len(zmax_targets) + int(
            tg_value is not None and tx_value is not None
        )
        indicator_cols = st.columns(max(1, indicator_count))
        indicator_index = 0
        for name, value in dmax_targets + zmax_targets:
            indicator_cols[indicator_index].metric(f"Predicted {name}", f"{value:.3f}")
            indicator_index += 1
        if tg_value is not None and tx_value is not None:
            indicator_cols[indicator_index].metric("Estimated ΔTx (Tx − Tg)", f"{tx_value - tg_value:.3f} K")
            indicator_index += 1
        if indicator_index == 0:
            st.warning("No GFA-related targets were trained. Include Dmax, Zmax, Tg, and Tx measurements in the example dataset to estimate these indicators.")
        st.caption(
            "Indicators are model estimates from the bundled dataset, not a calibrated GFA probability or a universal good/poor classification."
        )
    except (ValueError, KeyError) as exc:
        st.error(f"Could not predict this composition: {exc}")

    tab1, tab2 = st.tabs(["Explainability", "Alloy recommendations"])

    with tab1:
        st.subheader("Feature-importance explanation")
        if not importances:
            st.info("Feature importance is available for tree-based models, not the selected model.")
        else:
            explain_models = [name for name in model_names if any(name in values for values in importances.values())]
            explain_model = st.selectbox("Choose model to explain", explain_models, key="importance_model")
            explain_targets = [target for target, values in importances.items() if explain_model in values]
            target = st.selectbox("Choose property to explain", explain_targets, key="importance_target")
            top = importances[target][explain_model].head(15).sort_values()
            st.bar_chart(top)
            st.caption("Importance reflects how a fitted tree used each input; it does not establish physical causation.")

    with tab2:
        st.subheader("Dataset-based alloy recommendations")
        st.write("Ranks compositions already present in the loaded dataset; it does not discover or validate new alloys.")
        available = list(models)
        rank_target = st.selectbox("Rank alloys by predicted property", available, key="recommend_target")
        direction = st.radio("Preferred direction", ["Higher value", "Lower value"], horizontal=True)
        if st.button("Generate ranked recommendations"):
            original = st.session_state["gfa_raw"]
            composition_col = st.session_state["gfa_composition_col"]
            valid_comps = []
            for composition in original[composition_col].dropna().astype(str).unique():
                if _is_composition(composition):
                    valid_comps.append(composition)
            if not valid_comps:
                st.warning("No valid compositions were found in the dataset.")
            else:
                model, feature_cols = models[rank_target][model_for_estimates]
                candidate_features = pd.DataFrame([composition_features(value) for value in valid_comps])
                scores = model.predict(candidate_features[feature_cols])
                result_col = f"Predicted {rank_target}"
                recommendations = pd.DataFrame({"Composition": valid_comps, result_col: scores})
                recommendations = recommendations.sort_values(
                    result_col, ascending=(direction == "Lower value")
                )
                st.dataframe(recommendations.head(20), width="stretch", hide_index=True)
                st.download_button(
                    "Download recommendations CSV",
                    data=recommendations.to_csv(index=False).encode("utf-8"),
                    file_name="glassformai_recommendations.csv",
                    mime="text/csv",
                )

    st.divider()
    st.caption("GlassFormAI prototype | Validate model performance with independent experimental data before research use.")


if __name__ == "__main__":
    main()