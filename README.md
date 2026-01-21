AI_Capstone_2
This folder contains a full, portfolio-ready data science project used for Telco Churn Analysis and Prediction 
Contents
Option 1)Capstone2_SM_1112026.ipynb – Main Jupyter notebook:
Option 2) Streamlit Frontend

CRISP-DM structure
Step 1: Raw data collection, Loading, Exploratoruy Data Analysis
Step 2: Pre Visualization Analysis
Step 3: Data Split into Training & Test Set and Predictive modeling (Logistic Regression,Random Forest, Historgram Gradient Boosting)
Step 4: Model Evaluation via metrics and best model selection
Step 5: Conduct Prediction
Finally have complete insights via Both Options

requirements.txt – Suggested Python dependencies.

How to Run

Option 1:) Via Jupyter Notebook
Download the Telco Churn Analysis dataset from IBM: https://www.ibm.com/docs/en/cognos-analytics/12.0.x?topic=samples-telco-customer-churn&utm_source=chatgpt.com

Place Telco-Customer-Churn.csv in this project folder.

Create and activate a virtual environment (optional but recommended).

Install dependencies:

pip install -r requirements.txt
Launch Jupyter Notebook:

jupyter notebook Capstone2_SM_1112026.ipynb

Option 2) Via Steamlit
In order to use the Streamlit Front End

Run the following from the bash prompt path where the following 2 files are stored.
Step 1: Save on PC in the path requirements.txt and app_fixed.py
Step 2:pip install -r requirements.txt 
Step 3:streamlit run app_fixed.py
Step 4: Front End Opens, browse the Telco-Customer-Churn.csv from the Project folder and carry out Steps 1 through 10 in succession via the front end

Refer to PPT in Data Folder- Capstone_2_Telco_Churn_Prediction_Analysis_SM.pptx for important Data Insights, analysis and Predictions