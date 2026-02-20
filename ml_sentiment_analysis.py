import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


data = {
    "message": [
        "this is good moive",
        "I do not like you",
        "i went to hug you",
        "today i can't meet you",
        "i give you gift",
        "i will meet after tody"
    ],
    "label": [1, 0, 1, 0, 1, 0]  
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
msg = ["i went to hug you"]
msg_vector = vectorizer.transform(msg)
prediction = model.predict(msg_vector)


if prediction[0] == 1:
    print("Positive 😊")
else:
    print("Negative 😞")