import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pickle

def main():
    df = pd.read_csv("coach_data.csv")

    X = df[['Distance_Travelled', 'Coach_Age', 'Maintenance_Count',
            'Average_Speed', 'Load_Capacity']]
    y = df['Condition_Score']

    # Linear Regression (Condition Score Prediction)
    reg_model = LinearRegression()
    reg_model.fit(X, y)

    # KMeans (Coach Profiling)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(X_scaled)

    # Save models
    pickle.dump(reg_model, open("reg_model.pkl", "wb"))
    pickle.dump(kmeans, open("kmeans_model.pkl", "wb"))
    pickle.dump(scaler, open("scaler.pkl", "wb"))

    print("✅ Models trained and saved: reg_model.pkl, kmeans_model.pkl, scaler.pkl")

if __name__ == "__main__":
    main()
