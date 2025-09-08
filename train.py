import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load dataset (tab separated)
df = pd.read_csv("data/Churn_Modelling.csv", sep="\t")
print("Columns in dataset:", df.columns.tolist())

# 2. Drop unnecessary columns
columns_to_drop = ['RowNumber', 'CustomerId', 'Surname']
df = df.drop(columns_to_drop, axis=1)

# 3. Features & Target
X = df.drop('Exited', axis=1)
y = df['Exited']

# 4. Preprocessing
categorical_features = ['Geography', 'Gender']
numerical_features = [col for col in X.columns if col not in categorical_features]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features)
    ]
)

# 5. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Model
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")

pipeline = Pipeline(steps=[("preprocessor", preprocessor),
                           ("classifier", model)])

# 7. Train
pipeline.fit(X_train, y_train)

# 8. Save model
joblib.dump(pipeline, "churn_model.pkl")

print("✅ Model trained and saved as churn_model.pkl")
