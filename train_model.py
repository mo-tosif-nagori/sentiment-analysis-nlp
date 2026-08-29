import pandas as pd
import numpy as np
import re
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

nltk.download('stopwords')
nltk.download('wordnet')

print("=" * 50)
print("STEP 1: Data Load ho raha hai...")
print("=" * 50)

df = pd.read_csv('Reviews.csv')
df = df[['Score', 'Text']].dropna()
df = df.sample(50000, random_state=42)
print(f"Total rows: {len(df)}")

def get_label(score):
    if score <= 2:   return 'Negative'
    elif score == 3: return 'Neutral'
    else:            return 'Positive'

df['Sentiment'] = df['Score'].apply(get_label)
print("\nSentiment Distribution:")
print(df['Sentiment'].value_counts())

print("\nSTEP 2: Text cleaning ho raha hai...")
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return ' '.join(words)

df['Clean_Text'] = df['Text'].apply(clean_text)
print("Cleaning complete!")

print("\nSTEP 3: Graphs bana raha hai...")

plt.figure(figsize=(7, 4))
colors = ['#4CAF50', '#FF9800', '#F44336']
df['Sentiment'].value_counts().plot(kind='bar', color=colors, edgecolor='white')
plt.title('Sentiment Distribution in Amazon Reviews', fontsize=14)
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('sentiment_dist.png', dpi=150)
plt.close()

pos_text = ' '.join(df[df['Sentiment'] == 'Positive']['Clean_Text'].head(5000))
wc = WordCloud(width=800, height=400, background_color='white',
               colormap='Greens').generate(pos_text)
plt.figure(figsize=(10, 5))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')
plt.title('Most Common Words — Positive Reviews', fontsize=14)
plt.tight_layout()
plt.savefig('wordcloud_pos.png', dpi=150)
plt.close()

neg_text = ' '.join(df[df['Sentiment'] == 'Negative']['Clean_Text'].head(5000))
wc2 = WordCloud(width=800, height=400, background_color='white',
                colormap='Reds').generate(neg_text)
plt.figure(figsize=(10, 5))
plt.imshow(wc2, interpolation='bilinear')
plt.axis('off')
plt.title('Most Common Words — Negative Reviews', fontsize=14)
plt.tight_layout()
plt.savefig('wordcloud_neg.png', dpi=150)
plt.close()

print("Graphs saved!")

print("\nSTEP 4: Model train ho raha hai...")

X = df['Clean_Text']
y = df['Sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2))
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec  = tfidf.transform(X_test)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {acc:.4f} ({acc*100:.2f}%)")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=['Positive', 'Neutral', 'Negative'])
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=['Positive', 'Neutral', 'Negative'],
            yticklabels=['Positive', 'Neutral', 'Negative'],
            cmap='Blues')
plt.title(f'Confusion Matrix (Accuracy: {acc*100:.1f}%)', fontsize=13)
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()

print("\nSTEP 5: Model save ho raha hai...")
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(tfidf,  open('tfidf.pkl', 'wb'))
print("model.pkl aur tfidf.pkl saved!")

print("\n" + "=" * 50)
print("TRAINING COMPLETE! Ab app.py run karo.")
print("=" * 50)