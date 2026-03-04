# NLP Sentence Classifier

##  Overview
This project classifies sentences into **Action/Relief Efforts** or **General Announcements** using a 600-row COVID-19 news dataset.

##  The Pipeline
1. **Preprocessing**: Used `TfidfVectorizer` to convert text to numerical features.
2. **Model Selection**: Compared Logistic Regression, Decision Tree, and Random Forest.
3. **Winner**: Logistic Regression achieved an **F1-Score of 0.86**.

## 🛠 Skills Used
- Python (Pandas, Scikit-learn)
- Text Vectorization (TF-IDF)
- Model Persistence (Joblib)