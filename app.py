import re
import nltk
import joblib

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download stopwords
nltk.download('stopwords')

# Load model and vectorizer
model = joblib.load("models/fake_news_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

ps = PorterStemmer()

# ---------------------------------------
# TEXT CLEANING FUNCTION
# ---------------------------------------

def stemming(content):

    # Remove special characters
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)

    # Lowercase
    stemmed_content = stemmed_content.lower()

    # Tokenization
    stemmed_content = stemmed_content.split()

    # Stopword removal + stemming
    stemmed_content = [
        ps.stem(word)
        for word in stemmed_content
        if not word in stopwords.words('english')
    ]

    # Join text
    stemmed_content = ' '.join(stemmed_content)

    return stemmed_content

# ---------------------------------------
# PREDICTION SYSTEM
# ---------------------------------------

print("\n======================================")
print("     FAKE NEWS DETECTION SYSTEM")
print("======================================")

while True:

    news = input("\nEnter News Article:\n\n")

    # Clean text
    cleaned_news = stemming(news)

    # Vectorize
    vector_input = vectorizer.transform([cleaned_news])

    # Prediction
    prediction = model.predict(vector_input)

    print("\n================================")

    if prediction[0] == 0:
        print("Prediction: FAKE NEWS")
    else:
        print("Prediction: REAL NEWS")

    print("================================")

    choice = input("\nCheck another news article? (y/n): ")

    if choice.lower() != 'y':
        print("\nThank You!")
        break