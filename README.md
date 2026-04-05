# NLP-Sentiment-Analysis-on-Amazon-Echo-Reviews
This project performs sentiment analysis on real Amazon Echo customer reviews using Natural Language Processing (NLP) and Machine Learning techniques. The goal is to classify customer feedback as positive or negative and understand how raw text data is transformed into structured inputs for AI models.

## Goal
Build, train, test and deploy an AI model to predict sentiment from real Amazon Echo customer reviews.

## Real World Application
AI/ML based sentiment analysis is crucial for companies to automatically predict whether their customers are happy or not. the process could be done automatically without having humans manually review thousands of customer reviews.

## Data
Inputs: Amazon reviews
Outputs: Sentiment (0 or 1)

## Objectives
- Perform exploratory data analysis (EDA)
- Clean and preprocess textual data
- Convert text into numerical features
- Train and evaluate machine learning models
- Understand the impact of labeled data on AI performance

## Dataset
Amazon product reviews dataset (~3,150 records)
Key columns:
- rating
- verified_reviews
- feedback (1 = positive, 0 = negative)

## Exploratory Data Analysis (EDA)
```
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
reviews_df = pd.read_csv('amazon_reviews.csv')

# View structure of dataset
reviews_df.info()

# Statistical summary
reviews_df.describe()

# Plot distribution of ratings
sns.countplot(x=reviews_df['rating'])
```

