# Explainable Medical Misinformation Detection and Analysis Dashboard

## Project Overview

This project aims to develop an NLP-based system for detecting and analyzing medical misinformation.

The system classifies medical claims into four categories:

- **False:** The claim is false.
- **Mixture:** The claim contains both true and false information.
- **True:** The claim is supported as true.
- **Unproven:** The claim has not been sufficiently established.

The project combines Natural Language Processing (NLP), Machine Learning, Deep Learning, and Explainable AI techniques to study medical claims and provide interpretable model predictions.

**Important:** The system is an academic research prototype. Its predictions are not medical advice or a substitute for professional fact-checking.

## Project Objectives

- Explore and preprocess medical claim data.
- Compare different text representation techniques.
- Experiment with Machine Learning and Deep Learning models.
- Evaluate model performance using appropriate classification metrics.
- Provide an interactive dashboard for claim classification.
- Present feature-based explanations of model predictions.

## Dataset

The project uses a medical fact-checking dataset containing labeled health-related claims.

The dataset is divided into three subsets:

| Dataset | Number of samples |
|---|---:|
| Training | 9,804 |
| Validation | 1,214 |
| Testing | 1,233 |
| **Total** | **12,251** |

The target labels are:

| Label | Class |
|---:|---|
| 0 | False |
| 1 | Mixture |
| 2 | True |
| 3 | Unproven |

Dataset files are organized under `data/`. The raw dataset is not necessarily included in this repository; users must obtain it from its original source and follow its access and usage conditions.

## Methodology

### 1. Data Preprocessing

The preprocessing stage includes:
- Text cleaning and normalization.
- Tokenization.
- Removing unnecessary tokens.
- Preparing the text for feature extraction.

### 2. Feature Representation

Four text representation techniques were explored:

| Technique | Description |
|---|---|
| Bag of Words (BoW) | Represents text using word frequencies. |
| TF-IDF | Represents words according to their importance across documents. |
| Word2Vec | Learns dense word embeddings from surrounding contexts. |
| BERT | Extracts contextual text embeddings using a pretrained Transformer model. |

### 3. Model Experimentation

The following classification approaches were evaluated:

- Logistic Regression
- Balanced Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine (SVM)
- Multi-Layer Perceptron (MLP) using BERT embeddings

### 4. Model Selection

Balanced Logistic Regression with TF-IDF was selected based on its Macro F1-score on the validation set.

The selected model uses:
- `class_weight="balanced"`
- `C=1.0`
- `max_iter=1000`

### 5. Final Evaluation

The selected model was evaluated on the independent test set.

| Metric | Result |
|---|---:|
| Accuracy | 57.91% |
| Macro F1-score | 46.23% |

The model performed best on the True class, while Mixture and Unproven remained challenging classes.

These results represent the current experimental baseline and indicate opportunities for further improvement.

## Explainability

The dashboard provides:
- Predicted class.
- Class probability scores.
- Important words contributing to the Logistic Regression prediction.

Word contributions are calculated using TF-IDF feature values and model coefficients. They explain aspects of the model's decision, not the medical validity of a claim.

## Project Structure

```text
project-nlp-Explainable-Medical-Misinformation-Detection-and-Analysis-Dashboard/
│
├── api/
│   └── main.py
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   ├── features/
│   └── embeddings/
│
├── models/
│   ├── best_logistic_regression.pkl
│   ├── tfidf_vectorizer.pkl
│   └── label_mapping.json
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_Feature_Representation.ipynb
│   └── 04_NLP Modeling_Evaluation.ipynb
│
├── reports/
│
├── src/
│   ├── dashboard/
│   │   └── streamlit_app.py
│   ├── features/
│   ├── models/
│   │   └── predictor.py
│   └── preprocessing/
│       └── text_cleaning.py
│
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/SALMABOUCHANE/project-nlp-Explainable-Medical-Misinformation-Detection-and-Analysis-Dashboard.git

cd project-nlp-Explainable-Medical-Misinformation-Detection-and-Analysis-Dashboard
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit dashboard

From the project root directory:

```bash
streamlit run src/dashboard/streamlit_app.py
```

The dashboard will be available at:

```text
http://localhost:8501
```

## Current Limitations and Future Work

The current model has limitations, particularly in distinguishing Mixture and Unproven claims.

Future improvements may include:

- Improving preprocessing and feature representation.
- Investigating class imbalance and classification errors.
- Exploring alternative classification models.
- Fine-tuning Transformer-based models.
- Improving explainability and evaluation.
- Evaluating the system on additional medical claims.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- NLTK
- Streamlit
- NLP and Machine Learning

## Author

**Salma Bouchane**

Master's Student – Intelligent Processing Systems (Artificial Intelligence)

Medical Misinformation Detection and Analysis – NLP Project
