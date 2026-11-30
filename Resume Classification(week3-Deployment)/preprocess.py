import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

def _ensure_nltk_data():
    """Download required NLTK corpora automatically if missing (needed for cloud hosting)."""
    for resource, path in [
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)

_ensure_nltk_data()

STOP_WORDS = set(stopwords.words("english")).union({
    "resume", "page", "summary", "curriculum", "vitae", "experience"
})
LEMMATIZER = WordNetLemmatizer()

def clean_text(text):
    """Clean and lemmatize raw resume text to match Week 1 & Week 2 training format."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "", text)
    text = re.sub(r"\+?\d[\d -]{8,12}\d", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = text.split()
    cleaned = [LEMMATIZER.lemmatize(w) for w in tokens if w not in STOP_WORDS]
    return " ".join(cleaned)