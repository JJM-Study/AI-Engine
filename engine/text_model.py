"""Load a local TF-IDF and KNN pair produced by the offline training process."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils.validation import check_is_fitted


@dataclass(frozen=True)
class TextModel:
    vectorizer: TfidfVectorizer
    classifier: KNeighborsClassifier
    version: str

    @classmethod
    def load(cls, path: Path) -> "TextModel":
        data = path.read_bytes()
        # The path is deployment configuration. Only load trusted local artifacts.
        vectorizer, classifier = pickle.loads(data)
        if not isinstance(vectorizer, TfidfVectorizer) or not isinstance(classifier, KNeighborsClassifier):
            raise ValueError("Expected a TF-IDF vectorizer and a KNN classifier")
        check_is_fitted(vectorizer)
        check_is_fitted(classifier)
        return cls(vectorizer, classifier, sha256(data).hexdigest())

    def predict(self, text: str) -> str:
        features = self.vectorizer.transform([text])
        return str(self.classifier.predict(features)[0])
