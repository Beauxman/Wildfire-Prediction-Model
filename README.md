Anticipating Nature’s Wrath
California Wildfire Prediction Model

Author: Andrew Bowman

Course: CPSC 483 - Machine Learning

Explanation:
This project investigates the predictability of wildfire sizes in California using key predictors.

/Wildfire_Prediction_Project_Code
│
├── data/                       # Empty folder to contain the dataset used
├── src/
│   └── wildfire_analysis.py    # Main analysis script (outputs: figures, numerical analysis results, model dumps for prediction tool)
│   └── wildfire_tool.py        # Wildfire prediction tool using user-inputted information and Random Forest outputs to make wildfire size prediction
│   └── rf_regressor.pkl        # Prediction tool input for Random Forest regressor problem
│   └── rf_classifier.pkl       # Prediction tool input for Random Forest classifier problem
│   └── model_columns.pkl       # Prediction tool input containing column data
│   └── mae_value.pkl           # Prediction tool input containing mean absolute error data
├── figures/                    # Resulting visualization images
├── requirements.txt            # Dependency list
└── README.md                   # Readme File


Reiteration of Dependecies:
# Data Manipulation
pandas
numpy

# Machine Learning
scikit-learn
joblib

# Visualization
matplotlib
seaborn

Dataset Source:
“California Fire Petermeters All”, https://data.ca.gov/dataset/california-fire-perimeters-all/resource/e75bca7d-6320-4bac-8ef8-e9d551d76be4

Associated Report:
"Anticipating Nature’s Wrath: Predicting Wildfire Containment Difficulty", https://docs.google.com/document/d/1DcJ_7yw9uHARtktcsNfMOQqYZIMcohiC7GqJpelJo7Y/edit?usp=sharing


