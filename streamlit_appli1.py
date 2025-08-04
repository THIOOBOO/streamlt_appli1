import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from ydata_profiling import ProfileReport
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import streamlit as st

import streamlit as st
import pandas as pd
import joblib

# Importation des données 
df = pd.read_csv("Expresso_churn_dataset.csv") 
# Information generrales du dataset
basic_info = {
    "shape": df.shape,
    "columns": df.dtypes.to_dict(),
    "missing_values": df.isnull().sum(),
    "duplicated_rows": df.duplicated().sum(),
    "descriptive_stats": df.describe()
}
# Affichage
basic_info

# Rapport de profilage 
profile = ProfileReport(df, title="Profiling Report")
profile.to_file("rapport.html")

# Traitement des données 
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# Encodage des variables catégorielles
categorical_cols = df.select_dtypes(include='object').columns
encoders = {}
for col in df.select_dtypes(include='object'):
    df[col] = df[col].fillna('Inconnu')  # ⚠️ Choisis une valeur parlante
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
    
# Séparation des données 
# Séparation features / target
X = df.drop(columns=["CHURN", "user_id","REGION"])
y = df["CHURN"].astype(int)  
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ENtrainement de mon modele
# Modélisation
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Sauvegarde du modèle et des encodeurs
joblib.dump(model, "modele.pkl")
joblib.dump(encoders, "encoders.pkl")

# Evaluation rapide
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

st.title("Prédiction du désabonnement Clients")

# Interface utilisateur
data = {}

# Champs numériques
numerics = [
    "MONTANT", "FREQUENCE_RECH", "« REVENU »", "ARPU_SEGMENT", "FRÉQUENCE",
    "DATA_VOLUME", "ON_NET", "ORANGE", "TIGO", "ZONE1", "ZONE2", "RÉGULARITÉ", "FREQ_TOP_PACK"
]

for col in numerics:
    val = st.number_input(col, value=0.0)
    data[col] = val
    
# Champs catégoriques (encodés comme lors de l'entraînement)
categoricals = [ "TENURE", "MRG", "TOP_PACK"]

for col in categoricals:
    options = list(encoders[col].classes_)
    val = st.selectbox(f"{col}", options)
    encoded_val = encoders[col].transform([val])[0]
    data[col] = encoded_val

# Création du DataFrame d’entrée
input_df = pd.DataFrame([data])

# Prédiction
if st.button("Prédire"):
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]
    st.success(f"Classe : {'Désabonnement' if pred == 1 else 'Actif'}")
    st.info(f"Probabilité de désabonnement : {proba:.2%}")
    
