import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Hospital Readmission Risk Stratification",
    page_icon="🏥",
    layout="wide",
)

# Portable paths (always finds files in the same folder as app.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "readmission_model.joblib")
DB_PATH = os.path.join(BASE_DIR, "hospital_ehr.db")

FEATURE_COLS = [
    "race", "gender", "age_midpoint",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "time_in_hospital", "medical_specialty",
    "num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses",
    "number_outpatient", "number_emergency", "number_inpatient", "total_prior_visits",
    "primary_diagnosis", "max_glu_serum", "A1Cresult",
    "insulin", "change", "diabetesMed", "active_diabetes_meds", "med_dosage_changes",
]

NUM_COLS = [
    "age_midpoint", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_diagnoses", "number_outpatient", "number_emergency",
    "number_inpatient", "total_prior_visits", "active_diabetes_meds", "med_dosage_changes",
]

ID_STR_COLS = [
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
]

CAT_COLS = [c for c in FEATURE_COLS if c not in NUM_COLS]

DISCHARGE_LABELS = {
    "1": "Discharged to Home",
    "6": "Home with Home Health Service",
    "3": "Transferred to Skilled Nursing Facility",
    "22": "Transferred to Rehab Facility",
    "2": "Transferred to Short-Term Hospital",
}

ADMISSION_LABELS = {
    "1": "Emergency",
    "2": "Urgent",
    "3": "Elective (Planned)",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def assign_risk_tier(prob: float):
    if prob < 0.08:
        return (
            "Low Risk",
            "Standard discharge summary & routine 30-day clinic visit.",
            "green",
        )
    elif prob < 0.18:
        return (
            "Medium Risk",
            "Schedule 7-day nurse telehealth check-in & medication reconciliation.",
            "orange",
        )
    else:
        return (
            "High Risk",
            "Review discharge readiness; trigger intensive transition-of-care plan, 48-hr physician call & home health visit.",
            "red",
        )


def score_dataframe(model, df_features: pd.DataFrame) -> np.ndarray:
    data = df_features[FEATURE_COLS].copy()
    for col in NUM_COLS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in ID_STR_COLS:
        data[col] = data[col].astype(str)
    for col in CAT_COLS:
        if col not in ID_STR_COLS:
            # Keeps null handling compatible across pandas 2.x/3.x and scikit-learn
            data[col] = data[col].astype(object).where(pd.notna(data[col]), np.nan)
    return model.predict_proba(data)[:, 1]


@st.cache_data
def load_and_score_patients(_model, db_path: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        df_patients = pd.read_sql("SELECT * FROM patients ORDER BY patient_id", conn)

    if df_patients.empty:
        return df_patients

    df_patients["patient_id"] = df_patients["patient_id"].astype(int)
    probs = score_dataframe(_model, df_patients)
    df_patients["Risk_Prob"] = probs
    df_patients["Risk_Tier"] = [assign_risk_tier(p)[0] for p in probs]
    df_patients["Clinical_Action"] = [assign_risk_tier(p)[1] for p in probs]
    return df_patients


def render_risk_card(prob: float):
    tier, action, color = assign_risk_tier(prob)
    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Predicted 30-Day Readmission Risk", f"{prob:.2%}")
        st.progress(min(max(float(prob) / 0.50, 0.0), 1.0))
    with col2:
        if color == "green":
            st.success(f"**Risk Tier: {tier}**\n\n**Recommended Action:** {action}")
        elif color == "orange":
            st.warning(f"**Risk Tier: {tier}**\n\n**Recommended Action:** {action}")
        else:
            st.error(f"**Risk Tier: {tier}**\n\n**Recommended Action:** {action}")


# --- App Header ---
st.title("🏥 Healthcare Readmission Risk Stratification")
st.caption("Group 11 • Clinical Decision-Support Prototype (Gradient Boosting • UCI 130-US Hospitals Dataset)")

missing_files = [
    name for name, path in [
        ("readmission_model.joblib", MODEL_PATH),
        ("hospital_ehr.db", DB_PATH),
    ]
    if not os.path.exists(path)
]

if missing_files:
    st.error(
        f"Missing required file(s) in `{BASE_DIR}`: {', '.join(missing_files)}. "
        "Make sure they are in the same folder as `app.py`."
    )
    st.stop()

model = load_model()
all_patients = load_and_score_patients(model, DB_PATH)

tab1, tab2, tab3 = st.tabs([
    "🔍 Hospital EHR Lookup",
    "📋 Discharge Priority Queue",
    "📝 Manual Patient Assessment",
])

# ==========================================================
# TAB 1: HOSPITAL DATABASE LOOKUP
# ==========================================================
with tab1:
    st.subheader("Query Patient Record from Hospital Database")

    if all_patients.empty:
        st.warning("No patient records found inside `hospital_ehr.db`.")
    else:
        # Show quick demo IDs automatically for easy live presentation
        sample_hints = []
        for tier_label in ["Low Risk", "Medium Risk", "High Risk"]:
            tier_subset = all_patients[all_patients["Risk_Tier"] == tier_label]
            if not tier_subset.empty:
                sample_id = int(tier_subset.iloc[0]["patient_id"])
                sample_hints.append(f"**{tier_label}:** `{sample_id}`")
        if sample_hints:
            st.caption("Quick Demo IDs — " + "  |  ".join(sample_hints))

        patient_ids = all_patients["patient_id"].tolist()
        selected_id = st.selectbox("Select or Type Patient ID", patient_ids)

        record = all_patients[all_patients["patient_id"] == selected_id].iloc[0]
        render_risk_card(float(record["Risk_Prob"]))

        st.markdown("#### Patient Clinical Snapshot")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Age (Midpoint)", f"{int(record['age_midpoint'])} yrs")
        c2.metric("Length of Stay", f"{int(record['time_in_hospital'])} days")
        c3.metric("Prior Inpatient Visits", int(record["number_inpatient"]))
        c4.metric("Total Medications", int(record["num_medications"]))

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Primary Diagnosis", str(record["primary_diagnosis"]))
        c6.metric("HbA1c Result", str(record["A1Cresult"]))
        c7.metric("Insulin", str(record["insulin"]))
        c8.metric("Discharge Code", str(record["discharge_disposition_id"]))

        with st.expander("View Full 24-Feature EHR Record"):
            st.dataframe(
                all_patients[all_patients["patient_id"] == selected_id][["patient_id"] + FEATURE_COLS],
                hide_index=True,
            )

# ==========================================================
# TAB 2: DISCHARGE PRIORITY QUEUE
# ==========================================================
with tab2:
    st.subheader("Daily Hospital Discharge Triage Queue")
    st.write("Ranks outgoing patients by readmission probability so care coordinators prioritize high-risk follow-ups first.")

    if all_patients.empty:
        st.warning("No patient records found inside `hospital_ehr.db`.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("High Risk Patients", int((all_patients["Risk_Tier"] == "High Risk").sum()))
        m2.metric("Medium Risk Patients", int((all_patients["Risk_Tier"] == "Medium Risk").sum()))
        m3.metric("Low Risk Patients", int((all_patients["Risk_Tier"] == "Low Risk").sum()))

        tier_filter = st.multiselect(
            "Filter by Risk Tier",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk", "Medium Risk", "Low Risk"],
        )

        filtered = all_patients[all_patients["Risk_Tier"].isin(tier_filter)].sort_values(
            by="Risk_Prob", ascending=False
        )

        if filtered.empty:
            st.info("Select at least one risk tier above to view patients.")
        else:
            display_df = filtered[[
                "patient_id", "Risk_Tier", "Risk_Prob", "age_midpoint",
                "primary_diagnosis", "number_inpatient", "time_in_hospital",
                "num_medications", "Clinical_Action",
            ]].copy()
            display_df["Risk_Prob"] = (display_df["Risk_Prob"] * 100).round(2)

            st.dataframe(
                display_df,
                hide_index=True,
                column_config={
                    "patient_id": st.column_config.NumberColumn("Patient ID", format="%d"),
                    "Risk_Tier": "Risk Tier",
                    "Risk_Prob": st.column_config.NumberColumn("Risk (%)", format="%.2f%%"),
                    "age_midpoint": "Age",
                    "primary_diagnosis": "Diagnosis",
                    "number_inpatient": "Prior Inpatient",
                    "time_in_hospital": "Stay (Days)",
                    "num_medications": "Meds",
                    "Clinical_Action": "Recommended Action",
                },
            )

# ==========================================================
# TAB 3: MANUAL PATIENT ASSESSMENT
# ==========================================================
with tab3:
    st.subheader("Assess a New / Unseen Patient Manually")

    with st.form("manual_patient_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age_midpoint = st.slider("Patient Age", 15, 95, 65, step=10)
            gender = st.selectbox("Gender", ["Female", "Male"])
            race = st.selectbox("Race", ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"])
            primary_diagnosis = st.selectbox(
                "Primary Diagnosis",
                [
                    "Circulatory", "Respiratory", "Diabetes", "Digestive",
                    "Injury", "Musculoskeletal", "Genitourinary", "Neoplasms", "Other",
                ],
            )
            admission_type = st.selectbox(
                "Admission Type",
                list(ADMISSION_LABELS.keys()),
                format_func=lambda k: f"{k} — {ADMISSION_LABELS[k]}",
            )

        with col2:
            time_in_hospital = st.slider("Length of Stay (Days)", 1, 14, 4)
            number_inpatient = st.slider("Prior Inpatient Admissions (Past Year)", 0, 10, 0)
            number_emergency = st.slider("Prior ER Visits (Past Year)", 0, 10, 0)
            number_outpatient = st.slider("Prior Outpatient Visits (Past Year)", 0, 10, 0)
            discharge_disp = st.selectbox(
                "Discharge Disposition",
                list(DISCHARGE_LABELS.keys()),
                format_func=lambda k: f"{k} — {DISCHARGE_LABELS[k]}",
            )

        with col3:
            num_medications = st.slider("Number of Medications", 1, 40, 12)
            number_diagnoses = st.slider("Number of Diagnoses", 1, 16, 6)
            num_lab_procedures = st.slider("Lab Procedures Performed", 1, 100, 40)
            a1c_result = st.selectbox("HbA1c Lab Result", ["Not_Tested", "Norm", ">7", ">8"])
            insulin = st.selectbox("Insulin Regimen", ["No", "Steady", "Up", "Down"])

        submitted = st.form_submit_button("Calculate Readmission Risk", type="primary")

    if submitted:
        med_changed = "Ch" if insulin in ["Up", "Down"] else "No"
        new_patient = pd.DataFrame([{
            "race": race,
            "gender": gender,
            "age_midpoint": age_midpoint,
            "admission_type_id": str(admission_type),
            "discharge_disposition_id": str(discharge_disp),
            "admission_source_id": "7",
            "time_in_hospital": time_in_hospital,
            "medical_specialty": "InternalMedicine",
            "num_lab_procedures": num_lab_procedures,
            "num_procedures": 1,
            "num_medications": num_medications,
            "number_diagnoses": number_diagnoses,
            "number_outpatient": number_outpatient,
            "number_emergency": number_emergency,
            "number_inpatient": number_inpatient,
            "total_prior_visits": number_outpatient + number_emergency + number_inpatient,
            "primary_diagnosis": primary_diagnosis,
            "max_glu_serum": "Not_Tested",
            "A1Cresult": a1c_result,
            "insulin": insulin,
            "change": med_changed,
            "diabetesMed": "Yes" if insulin != "No" else "No",
            "active_diabetes_meds": 1 if insulin != "No" else 0,
            "med_dosage_changes": 1 if insulin in ["Up", "Down"] else 0,
        }])

        prob = float(score_dataframe(model, new_patient)[0])
        render_risk_card(prob)
