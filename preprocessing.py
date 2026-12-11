# Shared text cleaning used by the notebook AND by app.py,
# so training and deployment always process text the same way.
import re
import emoji
import contractions
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for _pkg in ["stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab"]:
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:
        pass

NEGATIONS = {"not", "no", "nor", "never"}
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS
LEMMATIZER = WordNetLemmatizer()

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<.*?>")
MENTION_RE = re.compile(r"@\w+")


def fix_encoding(text):
    # Repair text that was UTF-8 but got read as ISO-8859-1 (garbled apostrophes/emojis).
    # Normal text either round-trips unchanged or fails and is returned as-is.
    try:
        return text.encode("ISO-8859-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def clean_text(text):
    # Full cleaning for the RNN / LSTM models
    text = fix_encoding(str(text))
    text = text.lower()                                     # 1. lowercase
    text = URL_RE.sub(" ", text)                            # 2. URLs
    text = HTML_RE.sub(" ", text)                           # 3. HTML tags
    text = MENTION_RE.sub(" ", text)                        # 4. @mentions
    text = emoji.demojize(text, delimiters=(" ", " "))      # 5. emojis -> words
    text = text.replace("_", " ")
    text = text.replace("\u2019", "'")                      #    curly apostrophe -> straight
    text = contractions.fix(text)                           # 6. don't -> do not
    text = text.replace("#", " ")                           # 7. keep the hashtag word
    text = re.sub(r"[^a-z\s]", " ", text)                   # 8. numbers + punctuation
    text = re.sub(r"\s+", " ", text).strip()                # 9. extra spaces
    tokens = word_tokenize(text)                            # 10. tokenize
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]   # 11-12. stopwords, keep negations
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]      # 13. lemmatize
    return " ".join(tokens)


def light_clean(text):
    # Light cleaning for BERT/DistilBERT: keep the natural sentence
    text = fix_encoding(str(text))
    text = URL_RE.sub("http", text)
    text = MENTION_RE.sub("@user", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
