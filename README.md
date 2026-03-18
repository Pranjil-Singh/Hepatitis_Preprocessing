# Hepatitis Dataset Preprocessing Pipeline

## Overview
This repository contains a complete data cleaning and preprocessing pipeline for the [UCI Machine Learning Hepatitis dataset](https://archive.ics.uci.edu/dataset/46/hepatitis). The goal of this project is to prepare the raw, incomplete medical data for downstream machine learning models by handling heavy missingness and extreme outliers.

## Pipeline Steps
The Jupyter Notebook (`.ipynb`) executes the following sequential steps:
1. **Outlier Mitigation:** Capped numerical features using the Interquartile Range (IQR) method to prevent extreme values from skewing the data.
2. **Standard Imputation:** Used `SimpleImputer` (Mean) for features with low missingness and (Most Frequent) for categorical features.
3. **Feature Scaling:** Applied `StandardScaler` to normalize the numerical data ($Mean = 0, Variance = 1$).
4. **Advanced Imputation:** Deployed a `KNNImputer` ($k=5$) on the scaled data to predict missing values for `Protime`, `Alk Phosphate`, and `Albumin` based on overall patient similarity, branching the output into new, non-destructive columns.
5. **Encoding:** Mapped categorical variables into binary machine-readable formats.

## Files in this Repository
* `hepatitis.data`: The original raw dataset.
* `preprocessing_pipeline.ipynb`: The Jupyter Notebook containing the commented code.
* `hepatitis_preprocessed.csv`: The final, clean dataset ready for model training.

## Libraries Used
* `pandas`
* `numpy`
* `scikit-learn`