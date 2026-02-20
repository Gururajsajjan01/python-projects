import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# Sample data
data = {
    "message": [
        "Win money now",
        "Hello friend",
        "Claim your prize",
        "How are you",
        "Free gift waiting",
        "Let's meet tomorrow"
    ],
    "label": [1, 0, 1, 0, 1, 0]  # 1 = Spam, 0 = Not Spam
}

df = pd.DataFrame(data)

# Convert text into numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["message"])
y = df["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# Test
msg = ["How are you"]
msg_vector = vectorizer.transform(msg)
prediction = model.predict(msg_vector)

if prediction[0] == 1:
    print("Spam")
else:
    print("Not Spam")