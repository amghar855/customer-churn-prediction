# Customer Churn Prediction

## Overview
This project addresses the critical business challenge of **Customer Churn** using Artificial Intelligence. By analyzing customer behavior and demographics, the system predicts the likelihood of a customer leaving the bank. The core solution is a **Random Forest Classifier** integrated into a user-friendly Flask web application, allowing businesses to identify at-risk customers and take proactive retention measures.

## Objectives
*   **Predict Churn**: Leverage historical data to forecast future customer behavior.
*   **Data-Driven Decisions**: Replace intuition with statistical probability for retention strategies.
*   **End-to-End Pipeline**: Demonstrate a complete workflow from raw data preprocessing to a deployed ML application.

## Dataset
*   **Source**: `Churn_Modelling.csv`
*   **Target Variable**: `Exited` (0 = Retained, 1 = Churned)
*   **Key Features**:
    *   **Demographics**: Geography, Gender, Age.
    *   **Financials**: Credit Score, Balance, Estimated Salary.
    *   **Engagement**: Tenure, Number of Products, Has Credit Card, Is Active Member.
*   **Preprocessing**:
    *   Removal of irrelevant identifiers (RowNumber, CustomerId, Surname).
    *   Categorical Encoding (One-Hot for Geography, Label Encoding for Gender).
    *   Feature Scaling and handling of class imbalance.

## Machine Learning Pipeline
1.  **Exploratory Data Analysis (EDA)**: Understanding distributions and correlations.
2.  **Preprocessing**: Cleaning data and transforming categorical variables to numeric formats required by the model.
3.  **Model Training**: Application of the **Random Forest** algorithm, chosen for its robustness and accuracy.
4.  **Evaluation**: The model achieves an accuracy of approximately **91%**, validated on a test set.

## Web Application
A **Flask** web application serves the model to end-users:
*   **Prediction Interface**: A form to input customer details and receive an instant Churn/Retention prediction with probability.
*   **Dashboard**: An interactive analytics suite using Plotly to visualize key metrics like Churn Rate, Model Accuracy, and Feature Importance.

## Project Structure
```
project/
├── app.py                   # Main Flask application entry point
├── random_forest_model.pkl   # Trained Machine Learning Model
├── feature_order.pkl         # Artifact ensuring correct feature input order
├── requirements.txt          # Python dependencies
├── Churn_Modelling.csv       # Dataset used for dashboard analytics
├── utils/
│   ├── analytics.py          # Logic for dashboard KPIs and charts
│   └── preprocess.py         # Data transformation pipeline for inference
├── templates/
│   ├── base.html             # Master layout template
│   ├── index.html            # Landing page
│   ├── predict.html          # Prediction input form
│   └── dashboard.html        # Analytics dashboard
├── static/                   # Static assets (CSS/JS)
└── README.md                 # Project documentation
```

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository_url>
    cd <project_directory>
    ```

2.  **Set up the environment**:
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## How to Run
1.  **Start the flask server**:
    ```bash
    python app.py
    ```

2.  **Access the application**:
    Open your web browser and navigate to: `http://127.0.0.1:5000`

## Technologies Used
*   **Language**: Python 3.x
*   **Data Processing**: Pandas, NumPy
*   **Machine Learning**: Scikit-learn (Random Forest)
*   **Web Framework**: Flask
*   **Visualization**: Plotly, Matplotlib
*   **Frontend**: HTML, Tailwind CSS (via CDN)

## Notes
*    This project uses a pre-trained model serialized in `.pkl` format.
*    Retraining logic is preserved in the original Jupyter Notebook (`Projet Final.ipynb`) but is not required to run the web application.
*    This application is designed for educational and portfolio demonstration purposes.
