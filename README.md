# 🎬 IMDb Sentiment Analyzer using NLP & Machine Learning

## 📌 Project Overview

The IMDb Sentiment Analyzer is a Natural Language Processing (NLP) and Machine Learning project that analyzes movie reviews and predicts whether their sentiment is **Positive** or **Negative**.

The application accepts a text review, processes the input, converts text into numerical features, and uses a trained machine learning model to generate a sentiment prediction.

The project also provides an interactive web interface where users can enter reviews and view the prediction results along with confidence scores.

## 🎯 Project Objectives

- Understand the fundamentals of Natural Language Processing.
- Perform text preprocessing and feature extraction.
- Convert textual data into numerical representations.
- Train a machine learning model for sentiment classification.
- Deploy the trained model through an interactive web application.

## ✨ Features

- Enter movie reviews for sentiment analysis.
- Predict positive and negative sentiments.
- Text vectorization using Bag of Words.
- Machine Learning-based classification.
- Display prediction confidence scores.
- Interactive user interface.
- Supports analysis of different movie reviews.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning and text vectorization |
| CountVectorizer | Bag of Words feature extraction |
| Random Forest | Classification model |
| LabelEncoder | Label encoding |
| Streamlit | Interactive web application |

## ⚙️ Project Workflow

The project follows these major steps:

1. **Data Preparation:** Prepare movie review text and sentiment labels.
2. **Text Preprocessing:** Clean and prepare textual data for model training.
3. **Feature Extraction:** Apply CountVectorizer to convert text into numerical features using the Bag of Words approach.
4. **Model Training:** Train a machine learning classification model using the extracted features.
5. **Model Prediction:** Process user-provided reviews and predict their sentiment.
6. **Application Development:** Integrate the trained model into a Streamlit application.

## 🧠 Machine Learning Concepts

### 1. Natural Language Processing (NLP)
NLP enables computers to process and understand human language.

### 2. Bag of Words (BoW)
CountVectorizer converts text into numerical feature vectors based on the frequency of words.

### 3. Random Forest Classifier
A supervised machine learning algorithm that combines multiple decision trees to make classification predictions.

### 4. Label Encoding
Converts categorical sentiment labels into numerical representations.

## 🖥️ Application Demo

The application allows users to:

- Select a review category or input option.
- Enter a movie review.
- Click the Analyze Sentiment button.
- View the predicted sentiment.
- Examine positive and negative confidence scores.

## 🚀 Installation and Setup

### Prerequisites

- Python 3.9 or above
- pip package manager

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/imdb-sentiment-analyzer.git
```

### Step 2: Navigate to the project directory

```bash
cd imdb-sentiment-analyzer
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 📊 Example Predictions

**Positive Review:**

> An absolute masterpiece. The acting was superb, the story gripped me from the first minute, and the soundtrack was beautiful.

Expected classification: Positive

**Negative Review:**

> What a waste of two hours. The plot made no sense, the dialogue was painfully bad, and the acting was wooden.

Expected classification: Negative

## 📁 Project Structure

```text
imdb-sentiment-analyzer/
│
├── app.py
├── model/
│   └── trained_model.pkl
│
├── notebooks/
│   └── model_training.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: Adjust this structure to match the actual files in your repository.*

## 🔮 Future Improvements

- Experiment with TF-IDF feature extraction.
- Compare multiple classification algorithms.
- Improve text preprocessing.
- Explore advanced NLP techniques.
- Evaluate the model using accuracy, precision, recall, and F1-score.

## 👨‍💻 Author

**Eswar Sai**

Aspiring AI/ML Engineer | Python | Machine Learning | NLP | Data Science

[LinkedIn](https://www.linkedin.com/in/eswarsai-ootla/)

---

⭐ If you find this project useful, consider giving the repository a star!

