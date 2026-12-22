"""Streamlit app for the Huntington disease stage ANN demonstration."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Huntington Disease stage predictor",
    page_icon="🧬",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
REQUIRED_ARTIFACTS = [
    "ann_model.joblib",
    "preprocessor.joblib",
    "label_encoder.joblib",
    "metadata.json",
]


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "ann_model.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
    with open(MODELS_DIR / "metadata.json", "r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    return model, preprocessor, label_encoder, metadata


st.title("Huntington Disease stage prediction system")
st.caption("Feed-forward artificial neural network (scikit-learn MLP)")
st.warning(
    "Educational demonstration only. This model is not a medical diagnosis "
    "or a substitute for advice from a qualified clinician."
)

missing_artifacts = [
    name for name in REQUIRED_ARTIFACTS if not (MODELS_DIR / name).is_file()
]
if missing_artifacts:
    st.info("Train the ANN once to create the model files.")
    st.code("py -3.10 train_ann.py", language="powershell")
    st.caption("Missing model files: " + ", ".join(missing_artifacts))
    st.stop()

try:
    model, preprocessor, label_encoder, metadata = load_artifacts()
except Exception as exc:
    st.error("Could not load the trained ANN artifacts.")
    st.exception(exc)
    st.stop()

st.sidebar.header("Model information")
st.sidebar.metric("Test accuracy", f"{metadata['test_accuracy']:.1%}")
st.sidebar.write(f"**Classes:** {', '.join(metadata['classes'])}")
st.sidebar.write(f"**Training rows:** {metadata['training_rows']:,}")

st.subheader("Enter patient clinical and genetic features")
with st.form("patient_features"):
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=45)
        sex = st.selectbox("Sex", ["Male", "Female"])
        family_history = st.selectbox("Family history", ["Yes", "No"])
        cag_repeat = st.number_input(
            "HTT CAG repeat length", min_value=10, max_value=120, value=42
        )
        motor_symptoms = st.selectbox(
            "Motor symptoms", ["Mild", "Moderate", "Severe"]
        )
        cognitive_decline = st.selectbox(
            "Cognitive decline", ["Mild", "Moderate", "Severe"]
        )

    with col2:
        chorea_score = st.number_input(
            "Chorea score", min_value=0.0, max_value=20.0, value=5.0, step=0.1
        )
        brain_vol_loss = st.number_input(
            "Brain volume loss", min_value=0.0, max_value=20.0, value=4.0, step=0.1
        )
        functional_capacity = st.number_input(
            "Functional capacity", min_value=0, max_value=100, value=60
        )
        gene_mutation = st.selectbox(
            "Gene mutation type",
            ["Deletion", "Insertion", "Duplication", "Point Mutation"],
        )
        htt_expr = st.number_input(
            "HTT gene expression level",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.01,
        )
        protein_agg = st.number_input(
            "Protein aggregation level",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.01,
        )

    with col3:
        gene_factor = st.selectbox(
            "Gene/factor", ["HTT", "MSH3", "MLH1", "FAN1", "Other"]
        )
        chrom_loc = st.text_input("Chromosome location", value="4p16.3")
        gene_function = st.text_input(
            "Function", value="CAG Trinucleotide Repeat Expansion"
        )
        effect = st.text_input("Effect", value="Neurodegeneration")
        category = st.selectbox(
            "Category",
            ["Primary Cause", "Trans-acting Modifier", "Cis-acting Modifier"],
        )

    submitted = st.form_submit_button("Predict disease stage", type="primary")

if submitted:
    input_values = {
        "Age": age,
        "Sex": sex,
        "Family_History": family_history,
        "HTT_CAG_Repeat_Length": cag_repeat,
        "Motor_Symptoms": motor_symptoms,
        "Cognitive_Decline": cognitive_decline,
        "Chorea_Score": chorea_score,
        "Brain_Volume_Loss": brain_vol_loss,
        "Functional_Capacity": functional_capacity,
        "Gene_Mutation_Type": gene_mutation,
        "HTT_Gene_Expression_Level": htt_expr,
        "Protein_Aggregation_Level": protein_agg,
        "Gene/Factor": gene_factor,
        "Chromosome_Location": chrom_loc,
        "Function": gene_function,
        "Effect": effect,
        "Category": category,
    }
    input_df = pd.DataFrame([input_values], columns=metadata["feature_columns"])

    try:
        transformed = preprocessor.transform(input_df)
        probabilities = model.predict_proba(transformed)[0]
    except Exception as exc:
        st.error("The ANN could not process these feature values.")
        st.exception(exc)
        st.stop()

    predicted_index = int(probabilities.argmax())
    predicted_stage = label_encoder.inverse_transform([predicted_index])[0]
    st.success(f"Predicted stage: **{predicted_stage}**")
    st.metric("Prediction confidence", f"{probabilities[predicted_index]:.2%}")

    probability_frame = pd.DataFrame(
        {
            "Stage": label_encoder.classes_,
            "Probability (%)": (probabilities * 100).round(2),
        }
    )
    st.bar_chart(
        probability_frame.set_index("Stage"),
        alt="ANN probability for each Huntington disease stage",
    )
