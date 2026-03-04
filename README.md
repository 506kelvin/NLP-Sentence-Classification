COVID-19 News Classifier (NLP) 

Overview:

This project is a Natural Language Processing (NLP) pipeline designed to classify text data related to COVID-19. The goal is to distinguish between Action/Relief Efforts (Label 1) and General Announcements/Status Updates (Label 0).By automating this classification, we can quickly filter actionable information (like funding and resource allocation) from general situational reports.

The Machine Learning Pipeline:

The project follows a standard professional ML lifecycle:
Data Engineering: Loaded and cleaned a custom dataset of ~600 labeled sentences using Pandas.
Text Vectorization: Converted raw English text into numerical features using TF-IDF (Term Frequency-Inverse Document Frequency), filtering out English stop words to focus on high-impact keywords.
Model Comparison: Implemented a "Championship" system to compare three distinct algorithms:
  Logistic Regression: Used as a linear baseline.
  Decision Tree: Used to capture non-linear logic (regularized with max_depth to prevent overfitting).
  Random Forest: An ensemble method used to improve generalization.
Tuning: Adjusted hyperparameters (like min_samples_leaf and class_weight) to balance Bias vs. Variance and reduce False Positives.

 ResultsThe models were evaluated using the F1-Score to ensure a balance between Precision and Recall.
 ModelF1-Score Logistic Regression 0.8611 (Winner)
 
 Tech StackLanguage:
   PythonLibraries: Scikit-learn, Pandas, NumPy, Joblib, 
   OpenpyxlTools: Git, GitHub 
   Project StructurePlaintext
NLP-Sentence-Classification/
├── data/           # Raw Excel dataset
├── models/         # Serialized (.pkl) model and vectorizer
├── scripts/        # Training and Inference Python scripts
└── README.md

 How to Use
 Clone the repo.
 Install dependencies: pip install pandas scikit-learn joblib openpyxl.
 Navigate to scripts: cd scripts.
 Run training: python train.py.
 Test new sentences: python predict.py.