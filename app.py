"""City General Hospital — Diabetes 30-Day Readmission Risk Assessment.

Educational demo built on a supervised-learning project (UCI Diabetes
130-US hospitals dataset). Not a clinical decision tool.
"""

import random
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Readmission Risk Assessment",
    page_icon="🏥",
    layout="wide",
)

# ----------------------------------------------------------------- reference data

DIAG_GROUPS = [
    "Unknown", "Diabetes", "Circulatory", "Respiratory", "Digestive",
    "Genitourinary", "Injury", "Musculoskeletal", "Neoplasms", "Infectious",
    "Mental", "Skin", "Congenital", "Other",
]
DRUG_LEVELS = ["No", "Steady", "Up", "Down"]
DRUGS = [
    "insulin", "metformin", "glimepiride", "glipizide", "glyburide",
    "pioglitazone", "rosiglitazone", "repaglinide", "nateglinide", "acarbose",
]
ADMISSION_TYPE = {
    1: "Emergency", 2: "Urgent", 3: "Elective", 4: "Newborn",
    5: "Not available", 6: "NULL", 7: "Trauma center", 8: "Not mapped",
}
ADMISSION_SOURCE = {
    1: "Physician referral", 2: "Clinic referral", 3: "HMO referral",
    4: "Transfer from hospital", 7: "Emergency room", 8: "Court/law enforcement",
    9: "Not available", 17: "NULL", 20: "Not mapped",
    25: "Transfer from outpatient surgery",
}
SPECIALTIES = [
    "Unknown", "InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice",
    "Cardiology", "Surgery-General", "Orthopedics", "Nephrology",
    "Psychiatry", "Pulmonology", "Hospitalist",
]

BASE_RATE = 0.112          # share of encounters readmitted within 30 days
ACTION_THRESHOLD = 0.15    # F1-optimal follow-up threshold from model evaluation

RECOMMENDATIONS = {
    "High": [
        "Schedule a post-discharge follow-up appointment within 7 days",
        "Complete medication reconciliation with a clinical pharmacist",
        "Refer for diabetes self-management education",
        "Consider transitional care management (TCM) enrollment",
    ],
    "Moderate": [
        "Schedule a post-discharge follow-up appointment within 14 days",
        "Review medication adherence and simplify the regimen where possible",
        "Confirm a follow-up plan is communicated to the patient's primary care team",
    ],
    "Lower": [
        "Follow the standard discharge protocol",
        "Provide routine discharge education and appointment reminder",
    ],
}

# ----------------------------------------------------------------- page styling

st.markdown(
    """
   
<style>
      .app-header {background: linear-gradient(90deg, #0b3d63 0%, #1769aa 100%);
                   color: #fff; padding: 1rem 1.4rem; border-radius: 10px; margin-bottom: 0.4rem;}
      .app-header h1 {color: #fff; font-size: 1.5rem; margin: 0;}
      .app-header .subtitle {color: #cfe1f1; font-size: 0.95rem;}
      .patient-banner {background: #f2f7fb; border-left: 5px solid #1769aa;
                       padding: 0.7rem 1rem; border-radius: 6px; margin: 0.6rem 0 1rem;}
      .patient-banner b {color: #0b3d63;}
      .meter {background: #e4ecf3; border-radius: 8px; height: 24px; overflow: hidden;}
      .meter-fill {height: 100%; border-radius: 8px;}
      .tile-row {display: flex; gap: 12px; margin: 1rem 0; flex-wrap: wrap;}
      .stat-tile {flex: 1; min-width: 150px; border: 1px solid #d5e0ea; border-radius: 8px;
                  padding: 0.7rem; text-align: center; background: #fff;}
      .stat-tile .label {font-size: 0.78rem; color: #5a6b7b;
                         text-transform: uppercase; letter-spacing: 0.03em;}
      .stat-tile .value {font-size: 1.5rem; font-weight: 700; color: #0b3d63; margin-top: 0.2rem;}
      .risk-card {border: 1px solid #d5e0ea; border-radius: 10px; padding: 1.1rem 1.3rem;
                  background: #fff; margin-bottom: 1rem;}
      .risk-card h3 {margin-top: 0; color: #0b3d63;}
      .footer-note {color: #7a8a99; font-size: 0.8rem;}

      /* Readability improvements only */
      .app-header h1 {font-size: 1.8rem;}
      .app-header .subtitle {font-size: 1rem;}
      .patient-banner {font-size: 1rem;}
      .stat-tile .label {font-size: 0.9rem;}
      .stat-tile .value {font-size: 1.7rem;}
      .risk-card h3 {font-size: 1.4rem;}
      .footer-note {font-size: 0.9rem;}

      .stApp {
          font-size: 16px;
      }

      .stMarkdown p,
      .stMarkdown li {
          font-size: 16px;
          line-height: 1.5;
      }

      [data-testid="stSidebar"] label {
          font-size: 15px !important;
      }

      [data-testid="stSidebar"] input,
      [data-testid="stSidebar"] [data-baseweb="select"] {
          font-size: 15px !important;
      }

      button[data-baseweb="tab"] {
          font-size: 15px !important;
      }

      [data-testid="stDataFrame"] {
          font-size: 14px;
      }
</style>

    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------- model loading


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "model.pkl")


@st.cache_resource
def top_model_factors(_model, k=12):
    """Global feature importances of the fitted Gradient Boosting model."""
    prep = _model.named_steps["prep"]
    names = [n.replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out()]
    importances = _model.named_steps["model"].feature_importances_
    ranked = sorted(zip(names, importances), key=lambda t: t[1], reverse=True)
    return ranked[:k]


model_error = None
try:
    model = load_model()
except FileNotFoundError:
    model_error = "Model file 'model.pkl' was not found in the app folder. Redeploy the app with the model file included."
except Exception as exc:  # noqa: BLE001 - surface any unpickling failure to the user
    model_error = f"The trained model could not be loaded: {exc}"

st.markdown(
    """
    <div class="app-header">
      <h1>🏥 City General Hospital</h1>
      <span class="subtitle">Diabetes 30-Day Readmission Risk Assessment · Clinical Decision Support (DEMO)</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if model_error:
    st.error(f"⚠️ {model_error}")
    with st.expander("Technical error details"):
        st.code(str(model_error))
    st.stop()

if "records" not in st.session_state:
    st.session_state.records = []

# ----------------------------------------------------------------- intake form

with st.sidebar:
    st.markdown("## 🧾 Patient Intake")
    st.caption("Complete the intake form, then click Assess readmission risk.")

    with st.form("intake_form"):
        st.markdown("#### Demographics")
        name = st.text_input("Patient name", "Jane Doe")
        age = st.slider("Age", 5, 95, 65, 10, help="Midpoint of the patient's age band")
        sex = st.selectbox("Sex", ["Female", "Male"])
        race = st.selectbox("Race", ["Caucasian", "AfricanAmerican", "Hispanic", "Other", "Asian", "Unknown"])

        st.markdown("#### Admission")
        admission_type_id = st.selectbox(
            "Admission type", list(ADMISSION_TYPE),
            format_func=lambda v: f"{v} · {ADMISSION_TYPE[v]}",
        )
        admission_source_id = st.selectbox(
            "Admission source", list(ADMISSION_SOURCE),
            format_func=lambda v: f"{v} · {ADMISSION_SOURCE[v]}",
        )
        payer_code = st.selectbox("Payer code", ["MC", "MD", "HM", "SP", "CM", "BC", "Unknown"])
        medical_specialty = st.selectbox("Admitting specialty", SPECIALTIES)
        time_in_hospital = st.slider("Days in hospital", 1, 14, 4)

        st.markdown("#### Encounter history")
        number_outpatient = st.slider("Outpatient visits (prior year)", 0, 20, 0)
        number_emergency = st.slider("Emergency visits (prior year)", 0, 20, 0)
        number_inpatient = st.slider("Inpatient visits (prior year)", 0, 10, 0)
        diag_1_group = st.selectbox("Primary diagnosis", DIAG_GROUPS, index=DIAG_GROUPS.index("Circulatory"))
        diag_2_group = st.selectbox("Secondary diagnosis", DIAG_GROUPS, index=DIAG_GROUPS.index("Diabetes"))
        diag_3_group = st.selectbox("Additional diagnosis", DIAG_GROUPS, index=DIAG_GROUPS.index("Unknown"))

        st.markdown("#### Utilization & labs")
        num_lab_procedures = st.slider("Lab procedures", 1, 132, 43)
        num_procedures = st.slider("Other procedures", 0, 6, 1)
        num_medications = st.slider("Distinct medications", 1, 60, 16)
        number_diagnoses = st.slider("Diagnoses on record", 1, 16, 8)
        max_glu_serum = st.selectbox("Glucose serum result", ["None", "Norm", ">200", ">300"])
        a1c_result = st.selectbox("A1C result", ["None", "Norm", ">7", ">8"])

        st.markdown("#### Medication profile")
        change = st.selectbox("Medication change this visit", ["No", "Ch"])
        diabetes_med = st.selectbox("On diabetes medication", ["Yes", "No"])
        drug_levels = {}
        for drug in DRUGS:
            drug_levels[drug] = st.selectbox(
                drug.replace("_", " ").title(), DRUG_LEVELS,
                index=1 if drug == "insulin" else 0, key=f"drug_{drug}",
            )

        assess = st.form_submit_button("🔬 Assess readmission risk", use_container_width=True, type="primary")


# ----------------------------------------------------------------- assessment

def risk_band(prob):
    if prob >= ACTION_THRESHOLD:
        return "High"
    if prob >= BASE_RATE:
        return "Moderate"
    return "Lower"


BAND_COLOR = {"High": "#c62828", "Moderate": "#f9a825", "Lower": "#2e7d32"}


def describe_feature(fname, row):
    """Map a (possibly one-hot) model input to the patient's actual value."""
    for col in row.columns:
        if fname == col:
            return col.replace("_", " ").title(), str(row[col].iloc[0])
        if fname.startswith(col + "_"):
            category = fname[len(col) + 1:]
            if str(row[col].iloc[0]) == category:
                return col.replace("_", " ").title(), f"= {category}"
    return None


if assess:
    try:
        patient = pd.DataFrame([{
            "age_num": age,
            "time_in_hospital": time_in_hospital,
            "num_lab_procedures": num_lab_procedures,
            "num_procedures": num_procedures,
            "num_medications": num_medications,
            "number_diagnoses": number_diagnoses,
            "number_outpatient": number_outpatient,
            "number_emergency": number_emergency,
            "number_inpatient": number_inpatient,
            "service_utilization": number_outpatient + number_emergency + number_inpatient,
            "race": race,
            "gender": sex,
            "admission_type_id": admission_type_id,
            "admission_source_id": admission_source_id,
            "payer_code": payer_code,
            "medical_specialty": medical_specialty,
            "diag_1_group": diag_1_group,
            "diag_2_group": diag_2_group,
            "diag_3_group": diag_3_group,
            "max_glu_serum": max_glu_serum,
            "A1Cresult": a1c_result,
            "change": change,
            "diabetesMed": diabetes_med,
            **{drug: drug_levels[drug] for drug in DRUGS},
        }])
        prob = float(model.predict_proba(patient)[0, 1])
    except Exception as exc:  # noqa: BLE001 - keep the UI usable on any failure
        st.error("⚠️ The assessment could not be completed. Please check the intake values and try again.")
        with st.expander("Technical error details"):
            st.exception(exc)
        prob = None

    if prob is not None:
        band = risk_band(prob)
        mrn = f"MRN-{random.randint(100000, 999999)}"
        assessed_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        st.session_state.latest = {
            "name": name.strip() or "Unnamed patient",
            "mrn": mrn,
            "assessed_at": assessed_at,
            "age": age, "sex": sex, "race": race,
            "prob": prob, "band": band, "patient_row": patient,
        }
        st.session_state.records.insert(0, {
            "Assessed": assessed_at,
            "MRN": mrn,
            "Patient": name.strip() or "Unnamed patient",
            "Age": age,
            "Prior inpatient visits": number_inpatient,
            "Prior ED visits": number_emergency,
            "Medications": num_medications,
            "Risk (%)": round(prob * 100, 1),
            "Band": band,
        })

# ----------------------------------------------------------------- main area

tab_assess, tab_records, tab_model = st.tabs(
    ["🩺 Risk Assessment", "📋 Session Records", "ℹ️ Model Information"]
)

with tab_assess:
    latest = st.session_state.get("latest")

    if latest is None:
        st.info(
            "No assessment yet. Complete the intake form in the left panel and click "
            "**Assess readmission risk**."
        )
    else:
        prob = latest["prob"]
        band = latest["band"]
        color = BAND_COLOR[band]

        st.markdown(
            f"""
            <div class="patient-banner">
              <b>{latest['name']}</b> · {latest['mrn']} · Assessed {latest['assessed_at']}<br/>
              {latest['age']} y · {latest['sex']} · {latest['race']}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="risk-card">
              <h3>30-Day Readmission Risk</h3>
              <div class="meter"><div class="meter-fill" style="width:{min(prob, 1.0) * 100:.0f}%;background:{color};"></div></div>
              <div class="tile-row">
                <div class="stat-tile"><div class="label">Predicted risk</div>
                    <div class="value" style="color:{color}">{prob * 100:.1f}%</div></div>
                <div class="stat-tile"><div class="label">Risk band</div>
                    <div class="value" style="color:{color}">{band}</div></div>
                <div class="stat-tile"><div class="label">Population base rate</div>
                    <div class="value">{BASE_RATE * 100:.1f}%</div></div>
                <div class="stat-tile"><div class="label">Follow-up threshold</div>
                    <div class="value">{ACTION_THRESHOLD * 100:.0f}%</div></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if band == "High":
            st.error(
                f"**High risk** — risk of {prob * 100:.1f}% is above the {ACTION_THRESHOLD * 100:.0f}% "
                "follow-up threshold. This patient would be flagged for a post-discharge intervention."
            )
        elif band == "Moderate":
            st.warning(
                f"**Moderate risk** — above the population base rate of {BASE_RATE * 100:.1f}% "
                "but below the follow-up threshold."
            )
        else:
            st.success(f"**Lower risk** — below the population base rate of {BASE_RATE * 100:.1f}%.")

        st.markdown("#### Suggested care plan (demo)")
        for item in RECOMMENDATIONS[band]:
            st.markdown(f"- {item}")

        st.markdown("#### Key model inputs for this patient")
        try:
            factor_rows = []
            for fname, imp in top_model_factors(model):
                matched = describe_feature(fname, latest["patient_row"])
                if matched:
                    factor_rows.append({
                        "Model input": matched[0],
                        "Importance": f"{imp:.3f}",
                        "Patient value": matched[1],
                    })
            if factor_rows:
                st.dataframe(pd.DataFrame(factor_rows[:8]), use_container_width=True, hide_index=True)
            else:
                st.caption("No feature annotations available for this patient.")
        except Exception as exc:  # noqa: BLE001 - explanation is optional
            st.caption(f"Model input explanation unavailable ({exc}).")

        st.caption(
            "⚠️ Educational demo of a supervised-learning project. The model uses only "
            "administrative encounter data and is not suitable for real clinical decisions."
        )

with tab_records:
    records = st.session_state.get("records", [])
    if not records:
        st.info("No assessments recorded in this session yet. Assessed patients appear here automatically.")
    else:
        st.markdown(f"#### Session log · {len(records)} assessment{'s' if len(records) != 1 else ''}")
        try:
            records_df = pd.DataFrame(records)
            st.dataframe(records_df, use_container_width=True, hide_index=True)
            col_a, col_b = st.columns(2)
            try:
                csv = records_df.to_csv(index=False).encode("utf-8")
                col_a.download_button(
                    "⬇️ Download session log (CSV)", csv,
                    file_name="readmission_assessments.csv", mime="text/csv",
                    use_container_width=True,
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not prepare the CSV export: {exc}")
            if col_b.button("🗑 Clear session records", use_container_width=True):
                st.session_state.records = []
                st.session_state.pop("latest", None)
                st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"The session log could not be displayed: {exc}")

with tab_model:
    st.markdown("#### About the model")
    st.markdown(
        """
        - **Training data:** 101,766 inpatient encounters of diabetic patients
          (UCI Diabetes 130-US hospitals dataset, 1999–2008), 50 raw attributes
          engineered down to 33 model inputs.
        - **Prediction target:** readmission within 30 days of discharge
          (11.2% of encounters — a class-imbalanced problem).
        - **Model:** Gradient Boosting (100 trees, depth 3, learning rate 0.05),
          selected over Logistic Regression, Random Forest, and Decision Tree
          via 3-fold cross-validation (mean ROC-AUC 0.641).
        - **Validation:** patient-level 80/20 split (81,477 train / 20,289 test)
          so no patient appears in both sets. Held-out test performance:
          ROC-AUC 0.649, PR-AUC 0.199.
        - **Operating threshold:** 0.15, chosen to balance precision (~0.21)
          and recall (~0.30) on the held-out test set.
        """
    )
    st.warning(
        "Limitations: the model uses administrative encounter data only "
        "(no lab values, vitals, or timestamps), its discriminative power is "
        "moderate, and it has not been calibrated for clinical use. This app is "
        "an educational demonstration of a supervised-learning project."
    )
