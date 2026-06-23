import string
from nltk.stem import PorterStemmer

with open("data/stopwords.txt", "r") as f:
    keywords = f.read().splitlines()

def tokenize(text):
    stemmer = PorterStemmer()
    tokens = text.lower().split()
    tokens = [token.strip(string.punctuation) for token in tokens]
    tokens = [token for token in tokens if token]
    tokens = [token for token in tokens if token not in keywords]
    tokens = [stemmer.stem(token) for token in tokens if token]
    return tokens