# 🏥 Diabetes 30-Day Hospital Readmission Prediction

A Machine Learning-based hospital dashboard that estimates the risk of a diabetic patient being readmitted within 30 days after discharge.

The project uses a **Gradient Boosting Classifier** trained on the UCI Diabetes 130-US Hospitals dataset and provides an interactive interface built with Streamlit.

> **Disclaimer:** This project is developed for educational and portfolio purposes only. It is not clinically validated and must not be used to make real-world medical decisions.

---

## 📌 Project Overview

Hospital readmissions are an important healthcare quality indicator. This project explores how supervised machine learning can help estimate the likelihood of a diabetic patient's readmission within 30 days.

The application allows users to enter patient and hospitalization information and view a predicted readmission risk.

## ✨ Key Features

- Interactive patient intake form.
- Machine learning-based readmission risk prediction.
- Risk assessment dashboard.
- Risk probability and risk-band presentation.
- Session records.
- Model information section.
- Streamlit-based web interface.

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Model | Gradient Boosting Classifier |
| Data Processing | Pandas, NumPy |
| Model Serialization | Joblib |
| Web Application | Streamlit |

## 📊 Dataset

**Dataset:** Diabetes 130-US Hospitals for Years 1999–2008

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

- Number of inpatient encounters: 101,766
- Domain: Healthcare
- Task: Supervised Binary Classification
- Target: 30-day hospital readmission

The dataset contains hospital encounter information and patient-related administrative attributes.

## 🤖 Model Performance

The project uses a Gradient Boosting model.

| Metric | Result |
|---|---:|
| Test ROC-AUC | 0.649 |
| Test PR-AUC | 0.199 |
| Cross-validation ROC-AUC | 0.641 |
| Operating Threshold | 0.15 |

The target dataset is imbalanced, with approximately 11.2% positive cases.

The operating threshold is set to 0.15. These metrics describe the model's evaluation results and do not establish clinical usefulness.

## 🏛️ System Architecture


```mermaid
flowchart TD
    A["Patient Input<br/>Streamlit Form"] --> B["app.py<br/>Input Processing"]
    B --> C["model.pkl<br/>Gradient Boosting Model"]
    C --> D["predict_proba()<br/>Risk Probability"]
    D --> E["Risk Assessment"]
    D --> F["Session Records"]
    D --> G["Model Information"]
```


## 🏗️ Project Structure

```text
readmission-predictor/
│
├── app.py
├── app.yaml
├── model.pkl
├── requirements.txt
├── README.md
├── .gitignore
│
└── notebooks/
    └── Supervised ML Project — Final.ipynb
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/eknath2003/diabetes-readmission-prediction.git
cd diabetes-readmission-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```powershell
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

### Risk Assessment
![Risk Assessment](screenshots/risk_page_1.png)

### Session Records
![Session Records](screenshots/seeion_page_1.png)

### Model Information
![Model Information](screenshots/modelinfo_page_1.png)


```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

## 📸 Application Screenshots

Screenshots of the application will be added here.

## 🧠 Machine Learning Workflow

1. Dataset exploration and understanding.
2. Data preprocessing.
3. Feature preparation.
4. Model training and evaluation.
5. Model serialization.
6. Streamlit application integration.
7. Patient input and risk prediction.

## ⚠️ Limitations

- This is an educational machine learning project.
- The model is trained on historical administrative hospital data.
- Model performance is limited and requires further evaluation.
- The model has not been clinically validated.
- Predictions should not be interpreted as medical advice.

## 👨‍💻 Author

**Eknath Dhage**

B.Tech – Information Technology

GitHub: [eknath2003](https://github.com/eknath2003)

---

⭐ If you find this project interesting, feel free to explore the repository.