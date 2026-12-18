# Intelligent Explainable Ensemble Machine Learning Framework for Multi-Class Thyroid Disease Prediction

1. Project Overview

Thyroid disorders are among the common endocrine conditions that can affect an individual's metabolism, growth, and overall health. Early identification and accurate classification of thyroid-related conditions are important for supporting timely medical assessment.

This project proposes an Intelligent Explainable Ensemble Machine Learning Framework for Multi-Class Thyroid Disease Prediction that integrates data preprocessing, class balancing, multiple machine learning algorithms, ensemble learning, and Explainable Artificial Intelligence (XAI).

The framework classifies thyroid conditions into four categories: Normal, Hypothyroidism, Hyperthyroidism, and Other Thyroid Conditions. It combines XGBoost, CatBoost, and LightGBM through a Soft Voting Ensemble to generate predictions. Additionally, SHAP (SHapley Additive exPlanations) is incorporated to interpret model behaviour and understand the contribution of individual features to predictions.

The primary objective is to develop a reliable, interpretable, and data-driven framework for multi-class thyroid disease classification.

 2. Problem Statement

Traditional thyroid disease assessment involves interpreting multiple clinical parameters, which can make the identification and classification of different thyroid conditions challenging. Machine learning models can assist in analysing these parameters; however, class imbalance, missing values, differences in model performance, and limited interpretability can affect their effectiveness.

This project addresses these challenges by developing an ensemble-based machine learning framework that incorporates systematic preprocessing, SMOTENC-based class balancing, model optimization, and explainable AI techniques for multi-class thyroid disease prediction.

3. Project Objectives

- Develop a machine learning framework for multi-class thyroid disease classification.
- Perform data preprocessing and handle missing clinical values.
- Address class imbalance using SMOTENC.
- Implement and evaluate multiple machine learning algorithms.
- Develop a Soft Voting Ensemble using XGBoost, CatBoost, and LightGBM.
- Apply hyperparameter tuning to improve model performance.
- Integrate SHAP-based explainability to interpret model predictions.
- Evaluate the framework using standard classification metrics.

4. Classification Categories

The proposed framework identifies four thyroid-related categories:

1. Normal: Represents the normal thyroid category in the dataset.
2. Hypothyroidism: Represents the hypothyroidism category.
3. Hyperthyroidism: Represents the hyperthyroidism category.
4. Other Thyroid Conditions: Represents other thyroid-related conditions included in the target mapping.

5. Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Ensemble Models | XGBoost, CatBoost, LightGBM |
| Class Balancing | SMOTENC, Imbalanced-learn |
| Explainable AI | SHAP |
| Visualization | Matplotlib |
| Development Environment | VS Code, Jupyter Notebook |

6. Dataset Description

The project uses a structured thyroid disease dataset containing clinical and demographic attributes.

Original dataset information:
- Total records: 9,172
- Original features: 31 columns
- Preprocessed records: 9,150
- Preprocessed features: 28 input features after excluding the target variable.

The preprocessing process includes:
- Removal of the patient identifier.
- Removal of the TBG feature.
- Handling missing values in relevant clinical attributes.
- Transformation of target labels into four classification categories.

The dataset is used for academic and research purposes.

7. Proposed Methodology

The framework follows a systematic machine learning pipeline.

7.1 Data Preprocessing

The original dataset undergoes preprocessing to improve data quality and consistency.

Operations include:
- Removing irrelevant patient identification information.
- Handling missing values.
- Removing the TBG feature.
- Mapping the original target labels into four categories.
- Preparing the feature matrix and target variable.

7.2 Class Balancing Using SMOTENC

The Synthetic Minority Over-sampling Technique for Nominal and Continuous features (SMOTENC) is employed to address class imbalance.

It generates synthetic samples for minority classes while considering both categorical and numerical features.

The balancing procedure is applied to the training data to reduce class imbalance during model development.

7.3 Machine Learning Models

Five individual machine learning algorithms are implemented and evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost
4. CatBoost
5. LightGBM

7.4 Hyperparameter Optimization

RandomizedSearchCV is used to explore hyperparameter combinations for selected gradient-boosting algorithms, including XGBoost, CatBoost, and LightGBM.

The objective is to identify suitable model configurations and improve predictive performance.

7.5 Soft Voting Ensemble

The proposed ensemble combines three gradient-boosting algorithms:

- XGBoost
- CatBoost
- LightGBM

Soft Voting combines the predicted class probabilities from the individual models to determine the final predicted class.

This approach integrates the predictive outputs of multiple learners into a unified classification framework.

7.6 Explainable Artificial Intelligence Using SHAP

SHAP is integrated to improve the interpretability of the ensemble model.

It helps to:
- Identify influential input features.
- Understand feature contributions to predictions.
- Analyse individual prediction explanations.
- Interpret overall model behaviour.

A permutation-based SHAP explainer is used for the ensemble prediction function.

8. System Architecture

The overall workflow consists of the following stages:

1. Thyroid dataset acquisition.
2. Data preprocessing and missing-value handling.
3. Multi-class target transformation.
4. Training and testing data preparation.
5. SMOTENC-based class balancing.
6. Individual machine learning model training.
7. Hyperparameter optimization.
8. Soft Voting Ensemble construction.
9. Model evaluation.
10. SHAP-based explainability.
11. Thyroid disease prediction.

9. Model Evaluation

The proposed framework is evaluated using the following performance metrics:

- Accuracy
- Weighted Precision
- Weighted Recall
- Weighted F1-score
- Macro F1-score

Previously Reported Ensemble Results

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 93.55% |
| Weighted Precision | 94.15% |
| Weighted Recall | 93.55% |
| Weighted F1-score | 93.75% |
| Macro F1-score | 86.84% |

These are the previously reported results from the project's ensemble evaluation. They should be verified against the final published code and evaluation outputs before being treated as independently reproducible results.

10. Project Structure

The repository contains Python implementation files for preprocessing, model training, ensemble learning, prediction, evaluation, explainability, and visualization.

Key implementation files include:

- `app.py` – Application entry point.
- `check_dataset.py` – Dataset validation.
- `preprocess_data.py` – Data preprocessing.
- `prepare_training_data.py` – Training data preparation.
- `balance_training_data.py` – Class balancing.
- `train_balanced_models.py` – Training machine learning models.
- `ensemble_models.py` – Ensemble model implementation.
- `final_ensemble.py` – Final ensemble evaluation.
- `tune_models.py` – Hyperparameter optimization.
- `predict.py` – Prediction functionality.
- `shap_analysis.py` – SHAP-based explainability.
- `feature_importance.py` – Feature importance analysis.
- `individual_model_evaluation.py` – Individual model evaluation.
- `visualize_results.py` – Result visualization.

Additional testing, validation, and supporting scripts are also included in the repository.

11. Installation and Execution

Prerequisites

- Python 3.10 or later.
- Git.
- pip package manager.

Step 1: Clone the repository

```bash
git clone https://github.com/MOUNIKA2464/An-Intelligent-Explainable-Ensemble-Machine-Learning-Framework-for-Multi-Class-Thyroid-Disease.
```

Step 2: Navigate to the project directory

```bash
cd An-Intelligent-Explainable-Ensemble-Machine-Learning-Framework-for-Multi-Class-Thyroid-Disease
```

Step 3: Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Step 4: Install dependencies

After creating and verifying the project's `requirements.txt` file, execute:

```bash
pip install -r requirements.txt
```

Step 5: Run the application

```bash
streamlit run app.py
```

For individual scripts, follow their respective data and model prerequisites before execution.

12. Applications

- Academic research in thyroid disease classification.
- Machine learning-based clinical data analysis.
- Explainable AI research.
- Comparative evaluation of ensemble learning algorithms.
- Development of research prototypes for healthcare decision-support applications.

13. Future Enhancements

- Evaluate the framework using additional independently sourced thyroid datasets.
- Explore advanced ensemble optimization techniques.
- Improve model generalization through external validation.
- Investigate additional explainability methods.
- Develop a more comprehensive prediction interface.
- Evaluate performance across different patient populations.

14. Limitations

- Model performance depends on the quality and representativeness of the training dataset.
- Synthetic oversampling does not replace the need for independent validation.
- Model predictions may not generalize to all clinical populations.
- Further external validation is necessary before considering clinical applications.

15. Disclaimer

This project is developed for academic and research purposes only. It is not a clinically validated diagnostic system and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

A license can be added after confirming the ownership and redistribution rights for the source code and included resources. Dataset licensing remains subject to its original terms.
