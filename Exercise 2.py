import pandas as pd
import re
# NLTK tools
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
# TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer

# Read the csv files
train_df = pd.read_csv("fake_news_train.csv", encoding='utf-8')
test_df = pd.read_csv("fake_news_test.csv", encoding='utf-8')

###Cleaning Data
def clean_text_simple(text):
    t = str(text).lower()
    # Remove URLs
    t = re.sub(r"http\S+|www\S+", " ", t)
    # Remove ONLY .com, .net domain endings
    t = re.sub(r"\b\S+\.(com|net)\b", " ", t)
    # Keep only letters + spaces
    t = re.sub(r"[^a-z\s]", " ", t)
    # Remove extra spaces
    t = re.sub(r"\s+", " ", t).strip()
    return t

# apply cleaning to train and test dataframes
train_df["clean_text"] = train_df["title_text"].apply(clean_text_simple)
test_df["clean_text"]  = test_df["title_text"].apply(clean_text_simple)

# Viewing full dataset because I'm curious
pd.set_option('display.max_colwidth', None)
train_df[["clean_text"]]

# VECTORIZE EACH ARTICLE USING TF-IDF 
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(stop_words="english")

X_train = vectorizer.fit_transform(train_df["clean_text"])
X_test = vectorizer.transform(test_df["clean_text"])

vocab_size = len(vectorizer.vocabulary_)
print("Vocabulary size:", vocab_size)

### LOG REGRESSION
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression 
# y for train and test
Y_train = train_df["fake_news"]
Y_test = test_df["fake_news"]

logit = LogisticRegression(max_iter=2000, solver='liblinear')
logit.fit(X_train, Y_train)

proba_lr = logit.predict_proba(X_test)[:, 1]

# predict class labels
pred_lr = (proba_lr >= 0.5).astype(int)

# compute metrics
print(
    "Acc:", round(accuracy_score(Y_test, pred_lr), 3),
    "| AUC:", round(roc_auc_score(Y_test, proba_lr), 3),   
    "| PR-AUC:", round(average_precision_score(Y_test, proba_lr), 3)
)

# Confusion Matrix
import seaborn as sns
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

cm = confusion_matrix(Y_test, pred_lr)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Logistic Regression Confusion Matrix')
plt.show()

### NEURAL NETWORK
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score

# --- MLP Neural Network ---
mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    alpha=1e-3,
    learning_rate_init=1e-3,
    max_iter=600,
    random_state=42
)

# Train on TF-IDF vectors + labels
mlp.fit(X_train, Y_train)

# Predict probabilities (for AUC and PR-AUC)
proba_mlp = mlp.predict_proba(X_test)[:, 1]

# Predict class labels (0/1) using threshold 0.5
pred_mlp = (proba_mlp >= 0.5).astype(int)

# Metrics
print(
    "Acc:", round(accuracy_score(Y_test, pred_mlp), 3),
    "| AUC:", round(roc_auc_score(Y_test, proba_mlp), 3),
    "| PR-AUC:", round(average_precision_score(Y_test, proba_mlp), 3)
)

cm = confusion_matrix(Y_test, pred_mlp)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('MLP Confusion Matrix')
plt.show()

### RANDOM FOREST
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


# Random Forest with GridSearchCV
rf = RandomForestClassifier(random_state=42, n_jobs=-1)

# parameters to explore
param_grid_rf = {
    'n_estimators': [200, 400],
    'max_depth': [None, 8, 12],
    'max_features': ['sqrt', 0.5],
    'min_samples_leaf': [1, 3]
}

# grid search
gcv_rf = GridSearchCV(rf, param_grid_rf, scoring='roc_auc', cv=3, n_jobs=-1)
gcv_rf.fit(X_train, Y_train)

# save best model
rf_best = gcv_rf.best_estimator_

# predict on test set
proba_rf = rf_best.predict_proba(X_test)[:, 1]
pred_rf  = (proba_rf >= 0.5).astype(int)

# accuracy + other metrics
print("Best params:", gcv_rf.best_params_, "| CV AUC:", round(gcv_rf.best_score_, 3))
print("Acc:", round(accuracy_score(Y_test, pred_rf), 3),
      "| AUC:", round(roc_auc_score(Y_test, proba_rf), 3),
      "| PR-AUC:", round(average_precision_score(Y_test, proba_rf), 3))

# confusion matrix heatmap
cm = confusion_matrix(Y_test, pred_rf, normalize=None)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.ylabel('True')
plt.xlabel('Predicted')
plt.title('Random Forest')
plt.show()

### COMPARISON TABLE
rows = [
    (
        "Logistic Regression",
        accuracy_score(Y_test, pred_lr),
        roc_auc_score(Y_test, proba_lr),
        average_precision_score(Y_test, proba_lr),
    ),
    (
        "Neural Network (MLP)",
        accuracy_score(Y_test, pred_mlp),
        roc_auc_score(Y_test, proba_mlp),
        average_precision_score(Y_test, proba_mlp),
    ),
    (
        "Random Forest (tuned)",
        accuracy_score(Y_test, pred_rf),
        roc_auc_score(Y_test, proba_rf),
        average_precision_score(Y_test, proba_rf),
    ),
]
results = pd.DataFrame(rows, columns=["Model", "Accuracy", "ROC_AUC", "PR_AUC"]).round(3)
print(results)          # or display(results) in a notebook

# Visualize model comparison
fig, ax = plt.subplots(figsize=(10, 6))
x = range(len(results))
width = 0.25

ax.bar([i - width for i in x], results['Accuracy'], width, label='Accuracy', alpha=0.8)
ax.bar([i for i in x], results['ROC_AUC'], width, label='ROC-AUC', alpha=0.8)
ax.bar([i + width for i in x], results['PR_AUC'], width, label='PR-AUC', alpha=0.8)

ax.set_xlabel('Model')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison')
ax.set_xticks(x)
ax.set_xticklabels(results['Model'], rotation=15, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

### PART B FEATURE IMPORTANCE

# Convert feature importances to a pandas Series
rf_importance = pd.Series(
    rf_best.feature_importances_,
    index=vectorizer.get_feature_names_out()
).sort_values(ascending=False)

# Select top-20
k = 20
imp_rf_top = rf_importance.head(k).sort_values(ascending=True)

# Plot
plt.figure(figsize=(8, 8))
plt.barh(imp_rf_top.index, imp_rf_top.values, alpha=0.5)
plt.grid(alpha=0.5)

plt.xlabel("Feature Importance")
plt.title("Random Forest: Top 20 Feature Importances")
plt.tight_layout()
plt.show()

from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Word cloud from top 20 RF terms
def show_rf_wordcloud(importance_series, title):
    freqs = importance_series.to_dict()   # term → importance
    wc = WordCloud(
        width=900,
        height=400,
        background_color="white"
    ).generate_from_frequencies(freqs)

    plt.figure(figsize=(12,5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title)
    plt.show()

show_rf_wordcloud(imp_rf_top, "Random Forest — Top 20 Most Important Terms")
