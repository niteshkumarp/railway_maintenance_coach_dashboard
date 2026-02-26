# Railway Maintenance Coach Profile Dashboard (Streamlit + ML)

This project predicts a railway coach **Condition Score (0–100)** using **Linear Regression** and profiles coaches into **3 maintenance categories** using **KMeans clustering**.

## Folder Contents
- `app.py` : Streamlit dashboard
- `model_training.py` : trains models and saves `.pkl`
- `coach_data.csv` : sample dataset
- `requirements.txt` : Python dependencies

## How to Run (Windows / Mac / Linux)

### 1) Create & activate a virtual environment (recommended)
**Windows (PowerShell)**
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Mac/Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Train the models (creates .pkl files)
```bash
python model_training.py
```

You should see:
`Models trained and saved: reg_model.pkl, kmeans_model.pkl, scaler.pkl`

### 4) Run the dashboard
```bash
streamlit run app.py
```

Streamlit will open in your browser (or give you a local URL).

## Using Your Own Data
Replace `coach_data.csv` with your real dataset, keeping these column names:

- `Coach_ID`
- `Distance_Travelled`
- `Coach_Age`
- `Maintenance_Count`
- `Average_Speed`
- `Load_Capacity`
- `Condition_Score`

Then re-run:
```bash
python model_training.py
streamlit run app.py
```
