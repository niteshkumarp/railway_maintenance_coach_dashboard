import streamlit as st
import pandas as pd
import pickle
import numpy as np

st.set_page_config(page_title="Railway Coach Dashboard", layout="wide")

@st.cache_resource
def load_models():
    reg_model = pickle.load(open("reg_model.pkl", "rb"))
    kmeans = pickle.load(open("kmeans_model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    return reg_model, kmeans, scaler

def cluster_label(cluster_id: int) -> str:
    # Basic mapping (you can rename after checking cluster centers)
    mapping = {
        0: "🟢 Good",
        1: "🟡 Moderate",
        2: "🔴 Critical"
    }
    return mapping.get(cluster_id, f"Cluster {cluster_id}")

def main():
    st.title("🚆 Railway Maintenance Coach Profile Dashboard")

    st.sidebar.header("Enter Coach Details")
    distance = st.sidebar.number_input("Distance Travelled (km)", min_value=0, value=120000, step=1000)
    age = st.sidebar.number_input("Coach Age (years)", min_value=0, value=8, step=1)
    maintenance = st.sidebar.number_input("Maintenance Count", min_value=0, value=5, step=1)
    speed = st.sidebar.number_input("Average Speed (km/h)", min_value=0, value=75, step=1)
    load = st.sidebar.number_input("Load Capacity (tons)", min_value=0, value=60, step=1)

    reg_model, kmeans, scaler = load_models()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📌 Prediction (Single Coach)")
        if st.sidebar.button("Predict"):
            input_data = np.array([[distance, age, maintenance, speed, load]], dtype=float)

            condition_score = float(reg_model.predict(input_data)[0])
            condition_score = max(0.0, min(100.0, condition_score))

            scaled = scaler.transform(input_data)
            cluster = int(kmeans.predict(scaled)[0])

            st.metric("Condition Score (0–100)", f"{condition_score:.2f}")
            st.write("Coach Category:", f"**{cluster_label(cluster)}**")

            if condition_score >= 75:
                st.success("Recommendation: Regular monitoring (low priority maintenance).")
            elif condition_score >= 50:
                st.warning("Recommendation: Schedule maintenance soon (medium priority).")
            else:
                st.error("Recommendation: Immediate maintenance required (high priority).")

    with col2:
        st.subheader("📊 Dataset Preview & Bulk Profiling")
        try:
            df = pd.read_csv("coach_data.csv")
            st.dataframe(df.head(20), use_container_width=True)
        except Exception as e:
            st.info("Upload or keep coach_data.csv in the same folder.")
            st.caption(str(e))

        st.markdown("**Bulk Profiling:** classify all coaches from the CSV into clusters.")
        if st.button("Run Bulk Profiling"):
            df = pd.read_csv("coach_data.csv")
            X = df[['Distance_Travelled', 'Coach_Age', 'Maintenance_Count',
                    'Average_Speed', 'Load_Capacity']]
            scaled = scaler.transform(X)
            df["Cluster"] = kmeans.predict(scaled)
            df["Coach_Category"] = df["Cluster"].apply(cluster_label)
            st.dataframe(df[["Coach_ID","Condition_Score","Coach_Category"]].head(30), use_container_width=True)

            csv_out = df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Profiled CSV", data=csv_out, file_name="coach_profiled.csv", mime="text/csv")

if __name__ == "__main__":
    main()
