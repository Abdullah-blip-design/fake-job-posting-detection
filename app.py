import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.title("Fake Job Posting Detection")
st.write("Enter a job description to check whether it is Real or Fake.")

df = pd.read_csv("fake_job_postings.csv")
df = df.fillna("")

df["text"] = (
    df["title"] + " " +
    df["company_profile"] + " " +
    df["description"] + " " +
    df["requirements"] + " " +
    df["benefits"]
)

X = df["text"]
y = df["fraudulent"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

job_text = st.text_area("Enter Job Description")

if st.button("Predict"):
    if job_text.strip() == "":
        st.warning("Please enter job description.")
    else:
        job_tfidf = tfidf.transform([job_text])
        prediction = model.predict(job_tfidf)[0]

        if prediction == 1:
            st.error("Fake Job Posting")
        else:
            st.success("Real Job Posting")