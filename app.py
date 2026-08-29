import streamlit as st
import pickle
import re
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

@st.cache_resource
def load_model():
    model = pickle.load(open('model.pkl', 'rb'))
    tfidf  = pickle.load(open('tfidf.pkl', 'rb'))
    return model, tfidf

model, tfidf = load_model()

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return ' '.join(words)

st.set_page_config(page_title="Amazon Sentiment Analyzer", page_icon="🛒", layout="wide")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "🔍 Single Review", "📂 Bulk Analysis", "📊 EDA Graphs"])

if page == "🏠 Home":
    st.title("🛒 Amazon Review Sentiment Analyzer")
    st.markdown("### NLP-based Sentiment Classification System")
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model Used", "Logistic Regression")
    col2.metric("Vectorizer", "TF-IDF (15k features)")
    col3.metric("Training Data", "50,000 reviews")
    col4.metric("Accuracy", "85.29%")
    st.markdown("---")
    st.markdown("""
    ### How it works?
    1. **Text Cleaning** — HTML tags, punctuation and stopwords removed
    2. **Lemmatization** — Words converted to root form
    3. **TF-IDF Vectorization** — Text converted to numerical vectors
    4. **Logistic Regression** — Predicts the sentiment of the review
    """)
    st.info("👈 Please select a section from the left sidebar!")

elif page == "🔍 Single Review":
    st.title("🔍 Single Review Analysis")
    st.markdown("Paste any Amazon review here:")
    user_input = st.text_area("Review Text:", height=180,
                            
        placeholder="e.g. This coffee is absolutely amazing! Best I have ever tasted.")
    if st.button("Analyze Now ▶", type="primary"):
        if not user_input.strip():
            st.warning("Please enter some text first!")
        else:
            cleaned = clean_text(user_input)
            vec     = tfidf.transform([cleaned])
            result  = model.predict(vec)[0]
            proba   = model.predict_proba(vec)[0]
            classes = model.classes_
            st.markdown("---")
            col1, col2 = st.columns([1, 2])
            with col1:
                if result == 'Positive':
                    st.success(f"## 😊 {result}")
                elif result == 'Negative':
                    st.error(f"## 😞 {result}")
                else:
                    st.warning(f"## 😐 {result}")
                best_prob = max(proba) * 100
                st.metric("Confidence", f"{best_prob:.1f}%")
            with col2:
                prob_df = pd.DataFrame({
                    'Sentiment': classes,
                    'Probability': [round(p * 100, 2) for p in proba]
                })
                fig = px.bar(prob_df, x='Sentiment', y='Probability',
                             color='Sentiment',
                             color_discrete_map={
                                 'Positive': '#4CAF50',
                                 'Neutral':  '#FF9800',
                                 'Negative': '#F44336'
                             },
                             title="Confidence Scores (%)")
                st.plotly_chart(fig, use_container_width=True)
            if cleaned:
                st.markdown("#### Key Words in Your Review:")
                wc = WordCloud(width=700, height=250,
                               background_color='white').generate(cleaned)
                fig2, ax = plt.subplots(figsize=(8, 3))
                ax.imshow(wc, interpolation='bilinear')
                ax.axis('off')
                st.pyplot(fig2)

elif page == "📂 Bulk Analysis":
    st.title("📂 Bulk Review Analysis")
    st.markdown("Upload a CSV file to analyze thousands of reviews at once!")
    uploaded = st.file_uploader("Upload CSV file (must have a column named: Text)", type=['csv'])
    if uploaded:
        df = pd.read_csv(uploaded)
        if 'Text' not in df.columns:
            st.error("CSV mein 'Text' naam ka column hona chahiye!")
        else:
            with st.spinner("Analyzing reviews..."):
                df['Clean'] = df['Text'].apply(clean_text)
                vec_bulk = tfidf.transform(df['Clean'])
                df['Sentiment'] = model.predict(vec_bulk)
            st.success(f"✅ {len(df)} reviews analyzed successfully!")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Results Preview")
                st.dataframe(df[['Text', 'Sentiment']].head(20), use_container_width=True)
            with col2:
                st.markdown("#### Sentiment Distribution")
                counts = df['Sentiment'].value_counts().reset_index()
                counts.columns = ['Sentiment', 'Count']
                fig = px.pie(counts, names='Sentiment', values='Count',
                             color='Sentiment',
                             color_discrete_map={
                                 'Positive': '#4CAF50',
                                 'Neutral':  '#FF9800',
                                 'Negative': '#F44336'
                             })
                st.plotly_chart(fig, use_container_width=True)
            csv_out = df[['Text', 'Sentiment']].to_csv(index=False)
            st.download_button("⬇️ Download Results (CSV)", csv_out, "results.csv", "text/csv")

elif page == "📊 EDA Graphs":
    st.title("📊 Exploratory Data Analysis")
    tab1, tab2, tab3 = st.tabs(["Sentiment Distribution", "Word Cloud — Positive", "Word Cloud — Negative"])
    with tab1:
        try:
            st.image('sentiment_dist.png', use_column_width=True)
        except:
            st.info("train_model.py pehle run karo!")
    with tab2:
        try:
            st.image('wordcloud_pos.png', use_column_width=True)
        except:
            st.info("train_model.py pehle run karo!")
    with tab3:
        try:
            st.image('wordcloud_neg.png', use_column_width=True)
        except:
            st.info("train_model.py pehle run karo!")
    try:
        st.markdown("#### Confusion Matrix")
        st.image('confusion_matrix.png', width=500)
    except:
        pass