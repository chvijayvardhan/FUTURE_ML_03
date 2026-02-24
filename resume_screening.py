import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('stopwords')

# -----------------------
# Load Resume Dataset
# -----------------------
df = pd.read_csv("Resume.csv")
print("Dataset Shape:", df.shape)

# -----------------------
# Define Job Description
# -----------------------
job_description = """
We are looking for a Data Scientist with experience in Python, Machine Learning,
SQL, data analysis, statistics, deep learning, and problem solving skills.
"""

# -----------------------
# Text Cleaning
# -----------------------
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df['cleaned_resume'] = df['Resume_str'].apply(clean_text)
cleaned_job = clean_text(job_description)

# -----------------------
# TF-IDF Vectorization
# -----------------------
vectorizer = TfidfVectorizer()

resume_vectors = vectorizer.fit_transform(df['cleaned_resume'])
job_vector = vectorizer.transform([cleaned_job])

# -----------------------
# Similarity Scoring
# -----------------------
similarity_scores = cosine_similarity(job_vector, resume_vectors)

df['Similarity Score'] = similarity_scores.flatten()

# -----------------------
# Rank Candidates
# -----------------------
ranked_candidates = df.sort_values(by='Similarity Score', ascending=False)

print("\nTop 5 Candidates:\n")
print(ranked_candidates[['Category', 'Similarity Score']].head())