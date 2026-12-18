# Explainable Medical Misinformation Detection and Analysis Dashboard

## Project Overview

This project aims to develop an NLP-based system for detecting and analyzing medical misinformation.

The system classifies medical claims into four categories:

- **False:** The claim is false.
- **Mixture:** The claim contains both true and false information.
- **True:** The claim is supported as true.
- **Unproven:** The claim has not been sufficiently established.

The project combines Natural Language Processing (NLP), Machine Learning, Deep Learning, and Explainable AI techniques to study medical claims and provide interpretable model predictions.

**Important:** This system is an academic research prototype. Its predictions are not medical advice or a substitute for professional fact-checking.

## Project Objectives

- Explore and preprocess medical claim data.
- Compare different text representation techniques.
- Experiment with Machine Learning and Deep Learning models.
- Evaluate model performance using appropriate classification metrics.
- Provide an interactive dashboard for claim classification.
- Present feature-based explanations of model predictions.

## Dataset

The project uses a medical fact-checking dataset containing labeled health-related claims.

| Dataset | Number of samples |
|---|---:|
| Training | 9,804 |
| Validation | 1,214 |
| Testing | 1,233 |
| **Total** | **12,251** |

Target labels:

| Label | Class |
|---:|---|
| 0 | False |
| 1 | Mixture |
| 2 | True |
| 3 | Unproven |

The raw dataset is not necessarily included in this repository. Users must obtain it from its original source and follow its access and usage conditions.

## Methodology

### 1. Data Preprocessing

- Text cleaning and normalization.
- Tokenization.
- Removing unnecessary tokens.
- Preparing text for feature extraction.

### 2. Feature Representation

| Technique | Description |
|---|---|
| Bag of Words (BoW) | Represents text using word frequencies. |
| TF-IDF | Represents words according to their importance across documents. |
| Word2Vec | Learns dense word embeddings from surrounding contexts. |
| BERT | Extracts contextual text embeddings using a pretrained Transformer model. |

### 3. Model Experimentation

- Logistic Regression
- Balanced Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine (SVM)
- Multi-Layer Perceptron (MLP) using BERT embeddings

### 4. Model Selection

Balanced Logistic Regression with TF-IDF was selected based on its Macro F1-score on the validation set.

Parameters:
- `class_weight="balanced"`
- `C=1.0`
- `max_iter=1000`

### 5. Final Evaluation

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

## Backend API – FastAPI

The project uses FastAPI to expose the trained NLP prediction pipeline through a REST API.

The API provides the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks whether the API is running. |
| POST | `/predict` | Receives a medical claim and returns prediction results. |

### Prediction Request

The `/predict` endpoint accepts a JSON request:

```json
{
    "claim": "Smoking increases the risk of lung cancer."
}
```

### Prediction Response

The API returns:

- Predicted class.
- Probability scores for all four classes.
- Positive word contributions.
- A disclaimer about automated predictions.

### Running the API

From the project root directory:

```bash
uvicorn api.main:app --reload --port 8000
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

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

## Installation and Execution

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

### 4. Run the Application

The application requires two services running simultaneously.

**Terminal 1 – FastAPI backend:**

```bash
uvicorn api.main:app --reload --port 8000
```

**Terminal 2 – Streamlit dashboard:**

```bash
streamlit run src/dashboard/streamlit_app.py
```

The dashboard will be available at:

`http://localhost:8501`

The FastAPI backend will be available at:

`http://127.0.0.1:8000`

To explore and test the API endpoints, visit:

`http://127.0.0.1:8000/docs`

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
- FastAPI
- Uvicorn
- Streamlit
- NLP and Machine Learning

## Author

**Salma Bouchane**

Master's Student – Intelligent Processing Systems (Artificial Intelligence)

Medical Misinformation Detection and Analysis – NLP Project