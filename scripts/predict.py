import joblib
import os

# 1. Load from the 'models' folder
# '..' goes up from scripts/ to the root, then into models/
model_path = os.path.join('..', 'models', 'best_model.pkl')
vec_path = os.path.join('..', 'models', 'vectorizer.pkl')

model = joblib.load(model_path)
vectorizer = joblib.load(vec_path)

def predict_sentence(text):
    text_vectorized = vectorizer.transform([text])
    prediction = model.predict(text_vectorized)[0]
    label_map = {0: "General Announcement", 1: "Action/Relief Effort"}
    return label_map[prediction]

# --- Test it out! ---
test_sentences = [
    "The government has allocated 20 million dollars for emergency aid.",
    "The weather today is expected to be sunny with a chance of clouds.",
    "The WHO released a new statement regarding global health guidelines."
]

print("--- Real-time Inference ---")
for s in test_sentences:
    print(f"Sentence: {s}\nPrediction: {predict_sentence(s)}\n")