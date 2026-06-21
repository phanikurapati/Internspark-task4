# Model Fairness, Bias and Explainability Analysis

## Project Overview

This project analyzes the fairness, bias, and explainability of a machine learning classification model using a Random Forest Classifier. The Breast Cancer dataset from Scikit-learn is used to train and evaluate the model.

## Objectives

* Train and evaluate a classification model.
* Identify important features influencing predictions.
* Explain model behavior using SHAP.
* Assess fairness across sensitive groups.
* Recommend strategies to reduce bias.

## Technologies Used

* Python
* Scikit-learn
* SHAP
* Fairlearn
* Pandas
* NumPy
* Matplotlib

## Methodology

### 1. Data Preparation

* Loaded the Breast Cancer dataset from Scikit-learn.
* Created a synthetic sensitive attribute for fairness analysis.
* Split the dataset into training and testing sets.

### 2. Model Training

* Trained a Random Forest Classifier.
* Generated predictions on the test dataset.

### 3. Model Evaluation

The following metrics were calculated:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score

### 4. Explainability Analysis

* Computed feature importance scores from the Random Forest model.
* Generated SHAP summary plots to understand global feature impact.
* Identified the most influential features affecting predictions.

### 5. Fairness Analysis

The model was evaluated across sensitive groups using:

* Accuracy by group
* Demographic Parity Difference
* Equalized Odds Difference

### 6. Bias Mitigation Recommendations

* Balance data across groups.
* Remove proxy variables related to sensitive attributes.
* Apply fairness-aware machine learning techniques.
* Continuously monitor fairness metrics after deployment.
* Conduct periodic bias audits.

## Results

The model achieved strong predictive performance while providing interpretable explanations through SHAP. Fairness metrics were used to identify potential disparities between groups and guide mitigation strategies.

## Conclusion

This project demonstrates how machine learning models can be evaluated not only for predictive performance but also for transparency and fairness. Explainability tools and fairness metrics help build more trustworthy and responsible AI systems.
