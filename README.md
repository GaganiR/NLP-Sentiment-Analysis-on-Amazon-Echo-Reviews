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
- Pandas loads and inspects the dataset
- .info() → shows column types and missing values
- .describe() → gives summary stats (mean, min, max)
- countplot → visualizes how ratings are distributed

This helps understand:
- Data quality
- Class imbalance (more positive reviews than negative)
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
<img width="778" height="534" alt="image" src="https://github.com/user-attachments/assets/a5aec93f-254d-4e27-a10f-283144e19c7f" />

<img width="476" height="336" alt="image" src="https://github.com/user-attachments/assets/a3f379fc-c504-41b0-bb67-493958afcce7" />

<img width="406" height="374" alt="image" src="https://github.com/user-attachments/assets/64f8fcbf-e764-4019-91e9-d55128d182e1" />

<img width="592" height="604" alt="image" src="https://github.com/user-attachments/assets/2631ba8f-8806-4033-bd56-d75d397335de" />

## Get the length of the verified_reviews column
- .apply(len) → counts number of characters in each review
- Creates a new feature: review length
- Histogram shows how review sizes vary

Useful for:
- Detecting short vs long reviews
- Understanding data patterns

```
reviews_df['length'] = reviews_df['verified_reviews'].apply(len)
reviews_df
```
<img width="590" height="468" alt="image" src="https://github.com/user-attachments/assets/c00b447f-c032-4164-8574-8b4dcda4eccb" />

Plot the histogram for the length
```
reviews_df['length'].plot(bins=100, kind='hist')
```
<img width="389" height="325" alt="image" src="https://github.com/user-attachments/assets/3ed705dc-16a9-4a7e-9be4-bcec66807cd9" />

Plot the countplot for feedback
Positive ~2800

Negative ~250
```
sns.countplot(x = reviews_df['feedback'])
```
<img width="614" height="529" alt="image" src="https://github.com/user-attachments/assets/2523317b-d23b-4cb6-b5cb-c9c0766e8b88" />
