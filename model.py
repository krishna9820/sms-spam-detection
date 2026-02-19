import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Dataset load karein
data = pd.read_csv('spam.csv', encoding='latin-1')

# Clean data
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Label encode
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Split data
X = data['message']
y = data['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model train karein
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Accuracy check
accuracy = model.score(X_test_vec, y_test)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Model save karein
with open('spam_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("✅ Model trained and saved!")