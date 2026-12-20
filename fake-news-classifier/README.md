# Fake News Classifier

Classifies news articles as real or fake using text features and three machine learning models, then compares how well each one performs.

## What it does

1. **Cleans the text:** lowercases, removes URLs and .com/.net domain endings, keeps only letters, and removes extra spaces.
2. **Vectorizes** each article with TF-IDF (English stop words removed).
3. **Trains and compares three models:**
   - Logistic Regression
   - Neural Network (MLP with two hidden layers, 64 and 32 units)
   - Random Forest, tuned with grid search (3-fold cross-validation)
4. **Evaluates** each model on a held-out test set with accuracy, ROC-AUC and PR-AUC, and plots a confusion matrix for each.
5. **Interprets** the best Random Forest by plotting its top 20 most important words, as a bar chart and a word cloud.

## Results

| Model | Accuracy | ROC-AUC | PR-AUC |
|---|---|---|---|
| Logistic Regression | _add_ | _add_ | _add_ |
| Neural Network (MLP) | _add_ | _add_ | _add_ |
| Random Forest (tuned) | _add_ | _add_ | _add_ |

_Add a sentence on which model performed best and what the most important words suggest._

## Tools

Python, pandas, scikit-learn, seaborn, matplotlib, wordcloud

## How to run

```
pip install pandas scikit-learn seaborn matplotlib wordcloud
python fake_news_classifier.py
```

Place `fake_news_train.csv` and `fake_news_test.csv` in the same folder as the script.
