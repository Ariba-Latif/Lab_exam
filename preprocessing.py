import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize

def ensure_nltk_resources():
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("chunkers/maxent_ne_chunker_tab", "maxent_ne_chunker_tab"),
        ("corpora/words", "words"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)

def clean_text(text):
    """Lowercase, remove URLs/punctuation/numbers, tokenize, remove stopwords,
    and lemmatize. Returns a clean space-separated string."""
    ensure_nltk_resources()
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # regular expressions
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = wordpunct_tokenize(text)
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token.isalpha() and token not in stop_words
    ]
    return " ".join(tokens)

if __name__ == "__main__":
    sample = "I am REALLY excited about this wonderful opportunity!!! Visit https://example.com"
    print("Original:", sample)
    print("Processed:", clean_text(sample))
