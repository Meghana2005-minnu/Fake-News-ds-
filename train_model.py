import pandas as pd
import numpy as np
import re
import nltk
import joblib

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# Download stopwords
nltk.download('stopwords')

# ---------------------------------------
# STEP 1: DATA COLLECTION
# ---------------------------------------

print("Loading datasets...")

fake_df = pd.read_csv("dataset/Fake.csv")
true_df = pd.read_csv("dataset/True.csv")

# Add labels
fake_df["label"] = 0
true_df["label"] = 1

# Combine datasets
df = pd.concat([fake_df, true_df], axis=0)

# Shuffle dataset
df = df.sample(frac=1).reset_index(drop=True)

# Take only 3,000 rows for faster training
df = df.sample(3000)

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# ---------------------------------------
# STEP 2: DATA PREPROCESSING
# ---------------------------------------

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Fill missing values
df = df.fillna('')

# Remove duplicates
df = df.drop_duplicates()

print("\nDataset Shape After Removing Duplicates:")
print(df.shape)

# Combine title and text
df['content'] = df['title'] + " " + df['text']

# ---------------------------------------
# STEP 3: TEXT CLEANING (NLP)
# ---------------------------------------

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def stemming(content):

    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)

    stemmed_content = stemmed_content.lower()

    words = stemmed_content.split()

    words = [
        ps.stem(word)
        for word in words
        if word not in stop_words
    ]

    return ' '.join(words)

print("\nCleaning text data...")

df['content'] = df['content'].apply(stemming)

print("\nText Cleaning Completed!")

# ---------------------------------------
# STEP 4: FEATURE EXTRACTION
# ---------------------------------------

X = df['content']
Y = df['label']

print("\nApplying TF-IDF Vectorization...")

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(X)

print("Feature Extraction Completed!")

# ---------------------------------------
# STEP 5: TRAIN TEST SPLIT
# ---------------------------------------

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=2
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ---------------------------------------
# STEP 6: MODEL SELECTION
# ---------------------------------------

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": LinearSVC(),
    
}

accuracies = {}

# ---------------------------------------
# STEP 7: MODEL TRAINING & EVALUATION
# ---------------------------------------

for name, model in models.items():

    print(f"\n==============================")
    print(f"Training Model: {name}")
    print(f"==============================")

    # Train model
    model.fit(X_train, Y_train)

    # Prediction
    predictions = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(Y_test, predictions)

    accuracies[name] = accuracy

    print(f"\nAccuracy: {accuracy:.4f}")

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(Y_test, predictions))

    # Confusion Matrix
    cm = confusion_matrix(Y_test, predictions)

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d')

    plt.title(f'Confusion Matrix - {name}')
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.show()

# ---------------------------------------
# STEP 8: BEST MODEL SELECTION
# ---------------------------------------

best_model_name = max(accuracies, key=accuracies.get)

best_model = models[best_model_name]

print("\n================================")
print("Best Model:", best_model_name)
print("Best Accuracy:", accuracies[best_model_name])
print("================================")

# ---------------------------------------
# STEP 9: SAVE MODEL
# ---------------------------------------

joblib.dump(best_model, "models/fake_news_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\nModel Saved Successfully!")

# ---------------------------------------
# STEP 10: VISUALIZATION
# ---------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(accuracies.keys(), accuracies.values())

plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")

plt.show()