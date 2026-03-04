import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

# 1. Load the Excel File from the 'data' folder
# '..' goes up from scripts/ to the root, then into data/
file_path = os.path.join('..', 'data', 'labelled sentences(1).xlsx')
df = pd.read_excel(file_path)

# 2. Cleaning & Preparation
df.columns = [col.strip() for col in df.columns]
df = df.dropna(subset=['Sentences', 'Label'])
X = df['Sentences']
y = df['Label']

# 3. Split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train = vectorizer.fit_transform(X_train_raw)
X_test = vectorizer.transform(X_test_raw)

# 5. Define Models (Tuned to reduce False Positives)
models = {
    "Logistic Regression": LogisticRegression(class_weight='balanced'), 
    "Decision Tree": DecisionTreeClassifier(max_depth=5),
    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5)
}

# 6. Training & Comparison
results = {}
print("--- Model Performance ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    score = f1_score(y_test, predictions)
    results[name] = score
    print(f"{name} | F1-Score: {score:.4f}")

# 7. Save to the 'models' folder
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

# Ensure the models directory exists just in case
os.makedirs(os.path.join('..', 'models'), exist_ok=True)

joblib.dump(best_model, os.path.join('..', 'models', 'best_model.pkl'))
joblib.dump(vectorizer, os.path.join('..', 'models', 'vectorizer.pkl'))

print(f"\n WINNER: {best_model_name}")
print("Files saved in the /models/ folder.")