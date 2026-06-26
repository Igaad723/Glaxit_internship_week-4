import pandas as pd
from textblob import TextBlob

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("data/clean_posts.csv")


def detect_sentiment(text):
    score = TextBlob(str(text)).sentiment.polarity

    if score > 0:
        return "Positive"
    elif score < 0:
        return "Negative"
    return "Neutral"


df["sentiment"] = df["Text"].apply(detect_sentiment)

posts = df["Text"]
labels = df["sentiment"]

vectorizer = TfidfVectorizer(stop_words="english")
features = vectorizer.fit_transform(posts)

x_train, x_test, y_train, y_test = train_test_split(
    features,
    labels,
    test_size=0.2,
    random_state=42
)

classifier = MultinomialNB()
classifier.fit(x_train, y_train)

predictions = classifier.predict(x_test)

print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")
print()
print(classification_report(y_test, predictions))

all_posts = vectorizer.transform(df["Text"])

predicted_sentiments = classifier.predict(all_posts)
confidence_scores = classifier.predict_proba(all_posts).max(axis=1)

results = pd.DataFrame({
    "post": df["Text"],
    "sentiment": predicted_sentiments,
    "confidence": confidence_scores.round(2)
})

results.to_csv("data/sentiment_output.csv", index=False)

print("Sentiment analysis completed successfully.")
print("Results saved to data/sentiment_output.csv")