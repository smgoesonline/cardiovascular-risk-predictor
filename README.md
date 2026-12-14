# Cardiovascular Risk Predictor

A Streamlit app that estimates heart disease risk from routine clinical vitals,
using a tuned Gradient Boosting pipeline.

## Dataset
UCI Heart Disease dataset (918 rows, 11 clinical features).

## Model
Gradient Boosting classifier, trained in `Cardiovascular_Risk_Protection_System.ipynb`.
Exports a scikit-learn pipeline via joblib.

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Notes
Prediction threshold set at 35% probability for risk screening.
