# ❤️ Heart Disease Presence Prediction Using Machine Learning

> **An End-to-End Machine Learning Classification Project developed using Python, Scikit-learn, Flask, HTML, CSS, and Bootstrap.**

---

# 📌 Project Overview

Heart disease is one of the leading causes of death worldwide. Early prediction of heart disease can help healthcare professionals make timely medical decisions and improve patient outcomes.

This project predicts the **Presence** or **Absence** of Heart Disease using Machine Learning based on a patient's medical information.

The application follows a complete Machine Learning pipeline—from data preprocessing and model training to web application deployment using Flask and Render.

---

# 🎯 Problem Statement

Develop a Machine Learning model that predicts whether a patient has:

* ✅ Presence of Heart Disease
* ❌ Absence of Heart Disease

using clinical and medical features.

---

# 📊 Dataset Information

The dataset contains **14 columns**.

## Input Features (Independent Variables)

| No | Feature                            |
| -- | ---------------------------------- |
| 1  | Age                                |
| 2  | Sex                                |
| 3  | Chest Pain Type                    |
| 4  | Blood Pressure (BP)                |
| 5  | Cholesterol                        |
| 6  | Fasting Blood Sugar (FBS) Over 120 |
| 7  | Resting ECG Results                |
| 8  | Maximum Heart Rate                 |
| 9  | Exercise-Induced Angina            |
| 10 | ST Depression                      |
| 11 | Slope of ST Segment                |
| 12 | Number of Major Vessels            |
| 13 | Thallium Test                      |

## Target Variable

**Heart Disease**

* **1 → Presence of Heart Disease**
* **0 → Absence of Heart Disease**

---

# 🚀 Project Features

* End-to-End Machine Learning Pipeline
* Object-Oriented Programming (OOP)
* Function-Based Implementation
* Data Preprocessing
* Missing Value Handling
* Feature Selection
* Train-Test Split
* Multiple Classification Algorithms
* Model Performance Comparison
* Classification Report
* Confusion Matrix
* ROC Curve
* AUC Score Analysis
* Accuracy Comparison Graph
* Best Model Selection
* Pickle Model Serialization
* Sample Prediction
* Flask Web Application
* Responsive HTML User Interface
* GitHub Version Control
* Render Cloud Deployment

---

# 🛠️ Technologies Used

## Programming Language

* Python

## Machine Learning Libraries

* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* OpenPyXL
* Pickle

## Web Technologies

* Flask
* HTML5
* CSS3
* Bootstrap

## Development Tools

* PyCharm
* Git
* GitHub
* Render

---

# 📂 Project Structure

```text
Heart_Disease_Prediction/
│
├── Dataset/
│   └── heart_disease.xlsx
│
├── models/
│   └── heart_model.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   └── images/
│
├── app.py
├── main.py
├── requirements.txt
├── Procfile
├── runtime.txt
├── README.md
├── .gitignore
└── heart.log
```

---

# 🔄 Machine Learning Workflow

### Step 1

Import all required libraries.

### Step 2

Load the Excel dataset.

### Step 3

Explore the dataset.

### Step 4

Perform data preprocessing.

### Step 5

Handle missing values (if any).

### Step 6

Separate independent and dependent variables.

### Step 7

Split the dataset into training and testing sets.

### Step 8

Train multiple classification algorithms.

### Step 9

Evaluate each model.

### Step 10

Generate:

* Accuracy Score
* Precision
* Recall
* F1 Score
* Classification Report
* Confusion Matrix

### Step 11

Plot ROC Curve for every model.

### Step 12

Compare AUC Scores.

### Step 13

Select the best-performing model based on evaluation metrics.

### Step 14

Save the trained model as:

```text
heart_model.pkl
```

### Step 15

Load the saved model using Pickle.

### Step 16

Predict Heart Disease using new patient data.

### Step 17

Build a Flask web application.

### Step 18

Deploy the application on Render.

---

# 🤖 Machine Learning Models Used

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier
* K-Nearest Neighbors (KNN)
* Support Vector Machine (SVM)
* Gaussian Naive Bayes
* AdaBoost Classifier
* Gradient Boosting Classifier
* Extra Trees Classifier

---

# 📈 Model Evaluation Metrics

Each model is evaluated using:

* Accuracy Score
* Precision
* Recall
* F1 Score
* Classification Report
* Confusion Matrix
* ROC Curve
* AUC Score

---

# 📊 Visualizations

The project includes the following visualizations:

* Accuracy Comparison Chart
* ROC Curve
* AUC Score Comparison
* Confusion Matrix
* Feature Importance (where applicable)

---

# 🏆 Final Model

The final deployed model is selected after comparing the performance of all classification algorithms using the evaluation metrics above.

The trained model is saved as:

```text
models/heart_model.pkl
```

---

# 🌐 Web Application

The Flask application allows users to:

* Enter patient medical information
* Click the **Predict** button
* Receive an instant prediction indicating the **Presence** or **Absence** of Heart Disease

---

# 🖥️ Application Screenshots

Add screenshots after completing the project.

## 🏠 Home Page

<img src="images/home_page.png" width="800">

---

## 📝 Prediction Form

<img src="images/prediction_form.png" width="800">

---

## ❤️ Prediction Result

<img src="images/prediction_result.png" width="800">

---

## 📈 ROC Curve

<img src="images/roc_curve.png" width="800">

---

## 📊 Accuracy Comparison

<img src="images/accuracy_graph.png" width="800">

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/Heart_Disease_Prediction.git
```

Move into the project directory:

```bash
cd Heart_Disease_Prediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment (Windows):

```bash
venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the Machine Learning script:

```bash
python main.py
```

Start the Flask application:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

# ☁️ Deployment

This project can be deployed on **Render**.

Deployment steps:

* Push the project to GitHub.
* Create a new Web Service in Render.
* Connect your GitHub repository.
* Deploy the application.
* Share the generated public URL.

---

# 📌 Future Enhancements

* Hyperparameter Tuning using GridSearchCV
* Cross Validation
* Explainable AI (SHAP/LIME)
* REST API
* Docker Support
* CI/CD Pipeline
* Cloud Deployment (AWS/Azure/GCP)
* User Authentication
* Database Integration

---

# 🎓 Learning Outcomes

This project demonstrates practical knowledge of:

* Machine Learning Classification
* Data Preprocessing
* Feature Engineering
* Model Evaluation
* ROC & AUC Analysis
* Object-Oriented Programming (OOP)
* Python Programming
* Flask Web Development
* Pickle Model Serialization
* Git & GitHub
* Cloud Deployment with Render

---

# 👨‍💻 Developed By

## **M. Munisekhar**

**Python Developer | Machine Learning Enthusiast**

### Technical Skills

* Python
* Machine Learning
* Data Science
* Scikit-learn
* Pandas
* NumPy
* Flask
* HTML5
* CSS3
* Bootstrap
* SQL
* Git & GitHub

GitHub: https://github.com/YOUR_GITHUB_USERNAME

LinkedIn: https://www.linkedin.com/in/YOUR_LINKEDIN_PROFILE

Email: [your-email@example.com](mailto:your-email@example.com)

---

# 📜 License

This project is released under the MIT License and is intended for educational and portfolio purposes.

---

## ⭐ Support

If you found this project useful, please consider giving it a **Star ⭐** on GitHub.

Thank you for visiting this repository!
