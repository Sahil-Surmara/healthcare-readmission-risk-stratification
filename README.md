# Healthcare Readmission Risk Stratification (Group 11)

An end-to-end Machine Learning pipeline and local Streamlit decision-support web app that predicts 30-day hospital readmission risk and stratifies outgoing patients into **Low**, **Medium**, and **High Risk** clinical tiers.

## Team Members (Group 11)
| Name | Roll Number |
| :--- | :--- |
| Sahil Surmara | 25BTCSEAI0119 |
| Sakshi Uniyal | 25BTCSEAI0309 |
| Vanshika Panwar | 25BTCSEAI0267 |
| Koushiki Kumari | 25BTCSEAI0293 |
| Harshita Rai | 25BTCSEAI0297 |
| Rishikesh Kumar | 25BTCSEAI0253 |


## Dataset & Key Results
- **Dataset:** UCI Diabetes 130-US Hospitals (1999–2008) — 99,340 cleaned inpatient encounters across 69,987 unique patients (zero patient overlap via `StratifiedGroupKFold`).
- **Best Model:** Regularized `HistGradientBoostingClassifier` (**Test ROC-AUC: `0.6629`**, **Generalization Gap: `0.0286`**, **PR-AUC: `0.2243`** vs. `0.1139` baseline).
- **Risk Stratification Validation:**
  - **Low Risk (`<8%`):** `6.10%` actual readmission (`1.00×`)
  - **Medium Risk (`8%–18%`):** `11.79%` actual readmission (`1.93×`)
  - **High Risk (`≥18%`):** `24.21%` actual readmission (**`3.97×` lift**)

## Repository Structure
- `project.ipynb` — Full EDA, clinical cleaning, feature engineering, model comparison, and stratification analysis.
- `app.py` — Streamlit clinical decision-support prototype (EHR lookup, discharge priority queue, manual assessment).
- `run.py` — One-command launcher for the local web app.
- `readmission_model.joblib` — Pre-trained preprocessing + Gradient Boosting pipeline.
- `hospital_ehr.db` — Simulated SQLite hospital database (unseen test patients).
- `requirements.txt` — Python dependencies.

## Quick Start (Run Locally)
```bash
pip install -r requirements.txt
python3 run.py


```
*(On Windows, run `python run.py`.)*
