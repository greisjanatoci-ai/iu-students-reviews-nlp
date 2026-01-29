import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# NLTK SETUP
# =========================
nltk.download('punkt')
nltk.download('stopwords')

# =========================
# LOAD DATA
# =========================
df = pd.read_excel("iu_trustpilot_reviews (1).xlsx", engine="openpyxl")

# Rename column if necessary
df = df.rename(columns={"review_text": "text"})

# Drop empty reviews
df = df.dropna(subset=["text"])
print("Initial shape:", df.shape)

# =========================
# TEXT PREPROCESSING
# =========================
stop_words = set(stopwords.words("german"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = nltk.word_tokenize(text, language="german")
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

df["clean_text"] = df["text"].apply(clean_text)

# Remove very short texts
df = df[df["clean_text"].str.len() > 5]

# Remove duplicates
df = df.drop_duplicates(subset=["clean_text"])

print("After cleaning:", df.shape)

# =========================
# TF-IDF VECTORIZATION
# =========================
tfidf = TfidfVectorizer(
    max_df=0.9,
    min_df=5,
    max_features=5000,
    ngram_range=(1, 2)
)

X_tfidf = tfidf.fit_transform(df["clean_text"])

# =========================
# TOPIC MODELING (LDA)
# =========================
N_TOPICS = 5

lda = LatentDirichletAllocation(
    n_components=N_TOPICS,
    max_iter=15,
    learning_method="batch",
    random_state=42
)

topic_matrix = lda.fit_transform(X_tfidf)
df["topic"] = topic_matrix.argmax(axis=1)

# =========================
# TOPIC LABELS (EDITED AS REQUESTED)
# =========================
topic_labels = {
    0: "Exams and Grading",
    1: "Flexibility and Scheduling",
    2: "Study Materials and Content",
    3: "Student Support and Communication",
    4: "Costs and Fees"
}

df["topic_label"] = df["topic"].map(topic_labels)

# =========================
# VISUALIZATION
# =========================
plt.figure(figsize=(8, 5))
sns.countplot(
    x="topic_label",
    data=df,
    order=df["topic_label"].value_counts().index
)
plt.xticks(rotation=30)
plt.title("Distribution of Extracted Topics")
plt.tight_layout()
# =========================
# SAVE RESULTS (FORCED)
# =========================
import os

output_path = r"C:\Users\Irina\Desktop\iu-students-reviews-nlp\complaints_with_topics.csv"
df.to_csv(output_path, index=False)

print("CSV saved to:", output_path)

plt.show()
