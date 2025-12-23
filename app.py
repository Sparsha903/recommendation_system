import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page config
st.set_page_config(
    page_title="Recommendation System",
    page_icon="🤖",
    layout="wide"
)

# ---------- Load Data ----------
@st.cache_data
def load_data():
    products = pd.read_csv("data/product_descriptions.csv")
    ratings = pd.read_csv("data/ratings_Beauty.csv")
    return products, ratings

products_df, ratings_df = load_data()

# ---------- Popularity Model ----------
def popularity_model(n=5):
    popular = ratings_df.groupby("product_id").agg(
        rating_count=("rating", "count"),
        avg_rating=("rating", "mean")
    ).reset_index()

    popular = popular.merge(products_df, on="product_id")
    popular = popular.sort_values(
        ["rating_count", "avg_rating"],
        ascending=False
    )
    return popular.head(n)

# ---------- Content-Based Model ----------
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(products_df["product_description"])
similarity = cosine_similarity(tfidf_matrix)

def content_based(product_id, n=5):
    idx = products_df[products_df["product_id"] == product_id].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:n+1]
    recs = products_df.iloc[[i[0] for i in scores]]
    return recs

# ---------- UI ----------
st.title("🤖 AI Recommendation System")

tab1, tab2 = st.tabs(["🔥 Popularity Based", "🔍 Content Based"])

with tab1:
    st.subheader("Top Trending Products")
    result = popularity_model()
    st.dataframe(result[["product_name", "rating_count", "avg_rating"]])

with tab2:
    st.subheader("Find Similar Products")
    product = st.selectbox(
        "Select a product",
        products_df["product_name"]
    )

    if st.button("Recommend"):
        pid = products_df[products_df["product_name"] == product]["product_id"].values[0]
        recs = content_based(pid)
        st.write("### Recommended Products")
        for name in recs["product_name"]:
            st.write("👉", name)

if __name__ == "__main__":
    pass
