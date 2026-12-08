import json, re
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
    ENGLISH_STOP_WORDS
)
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD

CUSTOM_STOP_WORDS = sorted(
    ENGLISH_STOP_WORDS.union({
        "game", "games", "like", "just",
        "really", "think", "time", "way",
        "thing", "things", "bit", "ve",
        "didn", "doesn", "don", "isn",
        "wasn", "couldn", "wouldn",
        "got", "getting", "lot", "good", "make", "did", "quite", "felt",
"kind", "say", "especially", "new", "work"
    })
)

ROOT = Path(__file__).parent
MODEL = ROOT/'models.joblib'
LABELS = ROOT/'topic_labels.json'

def clean(text):
    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+', ' ', text)

    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # Remove known unwanted phrases
    text = re.sub(r'\brelated reviews\b', ' ', text)
    text = re.sub(
        r'longueuil[\s,]+qu[ée]bec[\s,]+canada',
        ' ',
        text
    )

    # Remove numbers and special characters
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

def train():
    rows = json.loads((ROOT/'data/reviews.json').read_text(encoding='utf-8'))
    docs = [clean(r['review']) for r in rows]
    if len(docs)<20: raise ValueError('Collect at least 20 reviews before training; 500–1000 recommended.')
    result = {}
    labels = {}
    for name, vectorizer in [
        ('LDA', CountVectorizer(
            stop_words=CUSTOM_STOP_WORDS,
            min_df=2,
            max_df=0.65,
            max_features=5000,
            ngram_range=(1, 2)
        )),
        ('LSA', TfidfVectorizer(
            stop_words=CUSTOM_STOP_WORDS,
            min_df=2,
            max_df=0.65,
            max_features=5000,
            ngram_range=(1, 2)
        ))
    ]:
        matrix = vectorizer.fit_transform(docs)
        n = min(12, matrix.shape[0]-1,matrix.shape[1]-1)
        if n<2: raise ValueError('Not enough vocabulary')
        model = LatentDirichletAllocation(n_components=n,random_state=42,max_iter=20) if name=='LDA' else TruncatedSVD(n_components=n,random_state=42)
        model.fit(matrix)
        words = vectorizer.get_feature_names_out()
        keywords = [words[np.argsort(c)[-8:][::-1]].tolist() for c in model.components_]
        result[name] = {'vectorizer':vectorizer,'model':model,'keywords':keywords}
        labels[name] = {str(i): ' / '.join(kw[:3]) for i,kw in enumerate(keywords)}
        print('\n'+name)
        for i,kw in enumerate(keywords): print(i,', '.join(kw))
    joblib.dump(result,MODEL)
    LABELS.write_text(json.dumps(labels,indent=2),encoding='utf-8')
    print('Saved models and topic_labels.json; edit labels after inspecting keywords.')

def predict(review, bundle, name):
    cleaned_review = clean(review)

    vectorizer = bundle['vectorizer']

    # Identify recognizable individual words
    words = set(cleaned_review.split())

    matched_words = words.intersection(
        vectorizer.vocabulary_
    )

    # Reject reviews with insufficient information
    if len(matched_words) < 3:
        return None

    x = vectorizer.transform([cleaned_review])

    if x.nnz == 0:
        return None

    scores = bundle['model'].transform(x)[0]

    idx = int(np.argmax(scores))

    if name == 'LSA' and scores[idx] <= 0:
        return None

    return (
        idx,
        float(scores[idx]),
        bundle['keywords'][idx]
    )

if __name__=='__main__': train()
