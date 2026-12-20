# Explainable Medical Misinformation Detection and Analysis Dashboard

## Project Overview

The project combines Natural Language Processing (NLP),
Machine Learning, and Deep Learning for medical claim
classification, with Explainable AI as an additional
development objective.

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

The project uses the Health Fact (PUBHEALTH) dataset,
available on Hugging Face, containing labeled claims
related to health, medicine, and other topics.

Dataset source:
https://huggingface.co/datasets/ImperialCollegeLondon/health_fact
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

Several machine learning and Transformer-based models
were evaluated during the project.

Balanced Logistic Regression with TF-IDF was initially
selected as the baseline model.

Additional experiments were conducted using:

- T5-small fine-tuning
- BERT fine-tuning
- BERT fine-tuning with class weights

The final deployed model is BERT with class weights
because it achieved the highest Macro F1-score among
the evaluated models.

Class weighting was used to reduce the impact of class
imbalance during training.

### 5. Model Evaluation

| Model | Accuracy | Macro F1-score |
|---|---:|---:|
| Balanced Logistic Regression + TF-IDF | 57.91% | 46.23% |
| T5-small | 65.13% | 45.09% |
| BERT Fine-tuning | 64.88% | 47.44% |
| BERT + Class Weights | 61.64% | 52.54% |

T5-small achieved the highest accuracy, while BERT with
class weights achieved the highest Macro F1-score.

The weighted BERT model improved performance on
minority classes, particularly Mixture and Unproven.

These results evaluate the classification models on
the test set, not the complete application pipeline.
The test set was also used for experimental model
comparison, which limits its independence.


## Explainability

The initial Logistic Regression model provided
feature-based explanations using TF-IDF values
and model coefficients.

The current fine-tuned BERT model provides:

- Predicted class.
- Probabilities of all four classes.
- Highest predicted class probability.
- General model interpretation.
- A disclaimer about automated predictions.

Claim-specific and token-level explanations are
not currently implemented in the BERT model.

Future improvements will investigate explainability
techniques such as SHAP, LIME, and Integrated Gradients.

Model probabilities should not be interpreted as
verified medical facts.


## Medical Relevance Detection

Before classification, the system checks whether
the submitted claim is related to health or medicine.

The current implementation uses:

- Medical and health-related keywords.
- Text normalization.
- Regular expressions (Regex).
- Whole-word keyword matching.

The relevance detection component is implemented in:

- `src/data_understanding/medical_relevance.py`
- `src/models/medical_relevance.py`

If a claim is identified as non-medical, it is rejected
before BERT inference.

This component helps restrict the application to its
intended medical and health domain.

However, keyword-based detection may reject relevant
claims without explicit medical keywords or accept
irrelevant claims containing medical terminology.

Future work will investigate semantic medical
relevance classification.



## Backend API – FastAPI

The application uses FastAPI to expose the trained
BERT classification pipeline through a REST API.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks whether the API is running |
| POST | `/predict` | Validates and classifies a medical claim |

### Prediction Request

The `/predict` endpoint accepts a JSON request:

```json
{
  "claim": "Vaccines help protect people from infectious diseases."
}
```

### Prediction Response

The API returns:

- `label`: Predicted classification.
- `probabilities`: Probabilities of all four classes.
- `top_words`: Empty list in the current BERT implementation.
- `disclaimer`: Warning about automated predictions.

### Input Validation

The API returns HTTP 400 when the submitted claim:

- Is empty or contains only whitespace.
- Exceeds 5000 characters.
- Is identified as outside the medical domain.

Invalid request structures are handled separately
by FastAPI request validation.

### Running the API

From the project root directory:

```bash
python -m uvicorn api.main:app --reload --port 8000
```

API URL: http://127.0.0.1:8000

Interactive API documentation:
http://127.0.0.1:8000/docs



## Project Structure

```text
project-nlp/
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
│   ├── label_mapping.json
│   └── bert_weighted_model/  # Required locally
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_Feature_Representation.ipynb
│   ├── 04_NLP Modeling_Evaluation.ipynb
│   └── test.ipynb
│
├── reports/
│
├── src/
│   ├── data_understanding/
│   │   ├── download_data.py
│   │   └── medical_relevance.py
│   ├── preprocessing/
│   ├── features/
│   ├── models/
│   │   ├── medical_relevance.py
│   │   └── predictor.py
│   └── dashboard/
│       └── streamlit_app.py
│
├── health_relevance_review.csv
├── medical_claim_classification_flow.png
├── test_bert.py
├── test_prediction.py
├── requirements.txt
├── .gitignore
└── README.md
```

The `bert_weighted_model` directory contains the
trained BERT model, tokenizer and configuration files.

The large model weights are managed using Git LFS
(Git Large File Storage).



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

Activate the virtual environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```


### 4. Download the trained BERT model

The trained BERT model weights are stored in the
GitHub repository using Git Large File Storage (Git LFS).

Make sure Git LFS is installed on your system.

From the project root directory, run:

```bash
git lfs install
git lfs pull
```

The trained model and tokenizer files are located in:

```text
models/bert_weighted_model/
├── config.json
├── model.safetensors
├── tokenizer.json
└── tokenizer_config.json
```

The model weights require approximately 418 MiB
of storage.

No additional model training is required to run
the application.


### 5. Start the FastAPI backend

Open the first terminal:

```bash
python -m uvicorn api.main:app --reload --port 8000
```

Backend URL:
http://127.0.0.1:8000

### 6. Start the Streamlit dashboard

Open a second terminal and activate the same virtual
environment.

```bash
python -m streamlit run src/dashboard/streamlit_app.py
```

Dashboard URL:
http://localhost:8501

Both services must be running simultaneously.


## Current Limitations and Future Work

### Current Limitations

- The dataset contains imbalanced classes.
- Classification performance remains limited for
  Mixture and Unproven claims.
- Medical relevance detection relies on keywords
  rather than semantic understanding.
- Token-level explanations are not yet implemented
  for the final BERT model.
- Softmax probabilities are not calibrated.
- The system does not verify claims against external
  medical evidence.
- The test set was used for experimental model
  comparison, limiting its independence.

### Future Work

- Improve dataset quality and medical relevance.
- Evaluate medical relevance detection using a larger
  manually annotated dataset.
- Investigate additional class imbalance strategies.
- Perform detailed classification error analysis.
- Integrate explainability techniques such as SHAP,
  LIME or Integrated Gradients.
- Explore Information Retrieval and Retrieval-Augmented
  Generation (RAG) for evidence-based verification.
- Evaluate the complete application pipeline on an
  independent test set.
- Improve deployment and model reproducibility.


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
- Git and GitHub
- Git Large File Storage (Git LFS)

## Author

**Salma Bouchane**

Master's Student – Intelligent Processing Systems (Artificial Intelligence)

Medical Misinformation Detection and Analysis – NLP Project