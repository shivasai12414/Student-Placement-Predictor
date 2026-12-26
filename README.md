# Student Placement Predictor

## Project Overview
A machine learning web app that estimates student placement outcomes.

## Technologies
- Python
- Pandas
- Scikit-learn
- Streamlit

## Model
Decision Tree Classifier

## Dataset
Campus Recruitment dataset with 215 records.

Source: https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement

## Results
- Test accuracy: 79.07%
- Baseline accuracy: 69.77%
- 5-fold cross-validation accuracy: 79.07%

## Run the App
Install dependencies:
pip install pandas scikit-learn streamlit

Start the app:
python -m streamlit run app.py

## Limitations
This is a learning project. The small dataset limits reliability.
Predictions should not be used for real placement decisions.## Dataset Setup

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement).

Place `Placement_Data_Full_Class.csv` in the project folder.

Run `python clean_data.py` before starting the app.
