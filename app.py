import sklearn.compose._column_transformer
if not hasattr(sklearn.compose._column_transformer, "_RemainderColsList"):

  class _RemainderColsList(list):
    pass

  sklearn.compose._column_transformer._RemainderColsList = _RemainderColsList
    
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(
    page_title="Multimodal Clinical Triage System",
    page_icon="🏥",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    prep = joblib.load("preprocessor.joblib")
    model = joblib.load("lgbm_model.joblib")
    return prep, model


try:
    preprocessor, model = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    st.error(
        f"Error loading model artifacts: {e}. Please ensure"
        " 'preprocessor.joblib' and 'lgbm_model.joblib' are in your repository"
        " root."
    )

st.title("🏥 Multimodal Healthcare Diagnostics & Triage System")
st.markdown(
    "Real-time Emergency Department Acuity Risk Classification & Explainable"
    " Decision Support"
)
st.divider()

if artifacts_loaded:
    st.sidebar.header("📋 Patient Clinical Metrics")

    age = st.sidebar.number_input("Age", min_value=0, max_value=110, value=45)
    sbp = st.sidebar.number_input(
        "Systolic BP (mmHg)", min_value=50, max_value=250, value=120
    )
    dbp = st.sidebar.number_input(
        "Diastolic BP (mmHg)", min_value=30, max_value=150, value=80
    )
    hr = st.sidebar.number_input(
        "Heart Rate (bpm)", min_value=30, max_value=220, value=75
    )
    rr = st.sidebar.number_input(
        "Respiratory Rate (breaths/min)", min_value=4, max_value=60, value=16
    )
    temp = st.sidebar.number_input(
        "Temperature (°C)", min_value=30.0, max_value=43.0, value=37.0
    )
    spo2 = st.sidebar.number_input(
        "SpO2 Oxygen Saturation (%)", min_value=50, max_value=100, value=98
    )
    gcs = st.sidebar.slider(
        "Glasgow Coma Scale (GCS)", min_value=3, max_value=15, value=15
    )
    pain = st.sidebar.slider("Pain Score", min_value=0, max_value=10, value=2)
    news2 = st.sidebar.number_input(
        "NEWS2 Score", min_value=0, max_value=20, value=1
    )
    comorbidities = st.sidebar.number_input(
        "Comorbidities Count", min_value=0, max_value=10, value=1
    )

    sex = st.sidebar.selectbox("Sex", ["Female", "Male"])
    arrival_mode = st.sidebar.selectbox(
        "Arrival Mode", ["Walk-in", "Ambulance", "Other"]
    )
    mental_status = st.sidebar.selectbox(
        "Mental Status", ["Alert", "Verbal", "Pain", "Unresponsive"]
    )

    st.subheader("📝 Unstructured Nurse Note / Chief Complaint")
    complaint_text = st.text_area(
        "Enter chief complaint narrative:",
        value=(
            "Patient complains of mild persistent headache and fatigue for 2"
            " days. Vitals stable, no respiratory distress."
        ),
        height=100,
    )

    if st.button("Run Triage Risk Assessment", type="primary"):
        # calculate clinical engineered features
        calc_shock_index = hr / (sbp + 1e-5)
        calc_pulse_pressure = sbp - dbp
        calc_spo2_rr_ratio = spo2 / (rr + 1e-5)
        is_news2_critical = 1 if news2 >= 5 else 0
        complaint_word_count = len(complaint_text.split())

        input_dict = {
            "arrival_hour": 12,
            "age": age,
            "num_prior_ed_visits_12m": 0,
            "num_prior_admissions_12m": 0,
            "num_active_medications": 2,
            "num_comorbidities": comorbidities,
            "systolic_bp": sbp,
            "diastolic_bp": dbp,
            "pulse_pressure": calc_pulse_pressure,
            "heart_rate": hr,
            "respiratory_rate": rr,
            "temperature_c": temp,
            "spo2": spo2,
            "gcs_total": gcs,
            "pain_score": pain,
            "weight_kg": 70.0,
            "height_cm": 170.0,
            "bmi": 24.2,
            "shock_index": calc_shock_index,
            "news2_score": news2,
            "ed_los_hours": 2.0,
            "calc_shock_index": calc_shock_index,
            "calc_pulse_pressure": calc_pulse_pressure,
            "calc_spo2_rr_ratio": calc_spo2_rr_ratio,
            "is_news2_critical": is_news2_critical,
            "complaint_word_count": complaint_word_count,
            "arrival_mode": arrival_mode,
            "arrival_day": "Monday",
            "shift": "Day",
            "age_group": "Adult",
            "sex": sex,
            "language": "English",
            "insurance_type": "Private",
            "transport_origin": "Home",
            "pain_location": "Head",
            "mental_status_triage": mental_status,
            "disposition": "Discharged",
            "chief_complaint_raw": complaint_text,
        }

        input_df = pd.DataFrame([input_dict])
        input_trans = preprocessor.transform(input_df)

        probs = model.predict_proba(input_trans)[0]
        p_level1, p_level2 = probs[0], probs[1]

        # custom safety override logic
        if p_level1 >= 0.20:
            predicted_tier = 1
        elif (p_level1 + p_level2) >= 0.35:
            predicted_tier = 2
        else:
            predicted_tier = model.classes_[np.argmax(probs)]

        st.divider()
        st.subheader("📊 Triage Risk Assessment Result")
        col1, col2 = st.columns([1, 2])

        with col1:
            if predicted_tier in [1, 2]:
                st.error(
                    f"⚠️ **ACUITY LEVEL {predicted_tier}: HIGH RISK /"
                    " CRITICAL**"
                )
            elif predicted_tier == 3:
                st.warning(
                    f"🟡 **ACUITY LEVEL {predicted_tier}: MODERATE RISK**"
                )
            else:
                st.success(
                    f"🟢 **ACUITY LEVEL {predicted_tier}: LOW RISK /"
                    " NON-URGENT**"
                )

            st.metric(
                label="Critical Level 1 Probability",
                value=f"{p_level1 * 100:.1f}%",
            )
            st.metric(
                label="High Risk Level 2 Probability",
                value=f"{p_level2 * 100:.1f}%",
            )

        with col2:
            st.write("### Predicted Class Probabilities")
            prob_df = pd.DataFrame({
                "Acuity Level": [f"Level {c}" for c in model.classes_],
                "Probability (%)": probs * 100,
            })
            st.bar_chart(prob_df.set_index("Acuity Level"))

        # shap explainability
        st.divider()
        st.subheader("🔍 Local Explainability (SHAP Feature Contributions)")
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(input_trans)

        num_names = preprocessor.transformers_[0][2]
        cat_encoder = preprocessor.named_transformers_["cat"].named_steps[
            "onehot"
        ]
        cat_names = cat_encoder.get_feature_names_out(
            preprocessor.transformers_[1][2]
        ).tolist()
        tfidf_vectorizer = preprocessor.named_transformers_["text"]
        text_names = [
            f"tfidf_{w}" for w in tfidf_vectorizer.get_feature_names_out()
        ]

        all_feature_names = list(num_names) + cat_names + text_names
        pred_idx = list(model.classes_).index(predicted_tier)

        if isinstance(shap_vals, list):
            p_shap = np.array(shap_vals[pred_idx][0]).flatten()
        elif shap_vals.ndim == 3:
            p_shap = np.array(shap_vals[0, :, pred_idx]).flatten()
        else:
            p_shap = np.array(shap_vals[0]).flatten()

        dense_input = (
            input_trans.toarray()
            if hasattr(input_trans, "toarray")
            else np.asarray(input_trans)
        )

        contrib_df = pd.DataFrame({
            "Feature": all_feature_names,
            "Feature Value": np.round(dense_input[0], 3),
            "SHAP Impact": np.round(p_shap, 4),
        })
        contrib_df["Abs_Impact"] = contrib_df["SHAP Impact"].abs()
        top_drivers = contrib_df.sort_values(
            by="Abs_Impact", ascending=False
        ).drop(columns=["Abs_Impact"])

        st.write("Top 10 Feature Drivers Influencing This Assessment:")
        st.dataframe(top_drivers.head(10), use_container_width=True)
