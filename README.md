# Mindscapes

## Overview

Mindscapes is a machine learning and IoT-based mental health assessment system designed to identify workplace mental health risks using survey and physiological data. The system combines machine learning techniques with real-time sensor integration to provide a hybrid assessment approach.

The project uses the OSMI Mental Health in Tech Survey dataset along with additional engineered features such as symptoms and physiological indicators. A Random Forest Classifier is used as the primary prediction model. The application is deployed as a Flask-based web application with an interactive user interface.

---

# Features

* Machine learning-based mental health risk prediction
* Interactive web-based assessment form
* Real-time prediction generation
* Stress score and risk level visualization
* Explainable prediction outputs
* IoT-based NeuroPulse sensor integration
* Flask-based backend deployment
* User-friendly UI/UX
* Dual operational modes (Normal and Professional)

---

# Programming Languages Used

* Python
* HTML
* CSS
* JavaScript

---

# Software Used

* Python 3.x
* Flask Framework
* Scikit-learn
* Pandas
* NumPy
* VS Code
* Arduino IDE
* GitHub
* Web Browser (Chrome/Edge)

---

# Instructions to Execute the Code

## Step 1: Extract the ZIP File

Extract the complete project ZIP folder into a local directory.

## Step 2: Open the Project

Open the project folder using VS Code, PyCharm, or terminal.

## Step 3: Install Required Libraries

Run the following command:

```bash
pip install -r requirements.txt
```

## Step 4: Run the Flask Application

```bash
python app.py
```

## Step 5: Open in Browser

Open the following URL in your browser:

```text
http://127.0.0.1:5000
```

## Step 6: Use the Application

* Fill out the mental health assessment form.
* Submit the form to receive predictions.
* View stress scores, risk levels, and recommendations.

## Step 7: IoT Sensor Execution (Optional)

1. Connect the pulse sensor to Arduino.
2. Upload Arduino code using Arduino IDE.
3. Connect Arduino to the system.
4. Start the Flask application.
5. Use the NeuroPulse option for real-time sensor input.

---

# Technologies Used

## Programming Languages

* Python
* HTML
* CSS
* JavaScript

## Frameworks and Libraries

* Flask
* Scikit-learn
* Pandas
* NumPy
* Joblib

## IoT Components

* Arduino
* Pulse Sensor

## Tools

* VS Code
* Arduino IDE

---

# Project Structure

```
Mindscapes/
│
├── app.py
├── model.py
├── model.pkl
├── survey.csv
├── aftermath.csv
├── requirements.txt
├── README.md
│
├── templates/
│   ├── index.html
│   ├── login.html
│   ├── predict.html
│   └── accuracy.html
│
├── static/
│   ├── home.css
│   └── predict.css
│
└── IoT/
    └── Arduino sensor integration files
```

---

# Dataset

The system uses the following dataset:

* OSMI Mental Health in Tech Survey Dataset

The dataset contains workplace and mental health-related attributes such as:

* Work interference
* Family history
* Mental health treatment
* Workplace support
* Behavioral indicators

Additional engineered features include:

* Symptoms
* Pulse rate
* Blood pressure
* Physiological indicators

---

# Machine Learning Model

The project uses the Random Forest Classifier for prediction.

## Why Random Forest?

* High accuracy
* Handles categorical and numerical data effectively
* Reduces overfitting
* Good classification performance
* Suitable for structured survey datasets

---

# System Workflow

1. User logs into the system
2. User fills the assessment form
3. Sensor data is captured (optional)
4. Data is preprocessed
5. Machine learning model generates prediction
6. Results are displayed with stress score and risk level
7. Recommendations are provided to the user

---

# Installation Guide

## Step 1: Extract the ZIP Folder

Extract all project files into a local directory.

## Step 2: Open the Project

Open the project folder in VS Code or terminal.

## Step 3: Install Dependencies

Run the following command:

```bash
pip install -r requirements.txt
```

## Step 4: Run the Flask Application

```bash
python app.py
```

## Step 5: Open in Browser

Open the following URL in your browser:

```text
http://127.0.0.1:5000
```

---

# IoT Sensor Integration

The NeuroPulse module uses a pulse sensor connected through Arduino.

## Steps

1. Connect the pulse sensor to Arduino.
2. Upload Arduino code using Arduino IDE.
3. Connect Arduino to the system.
4. Start the Flask application.
5. Click the sensor input option in the web application.

---

# Performance Metrics

The system is evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC
* Inference Latency

## Key Results

* ROC-AUC Score: ~0.87
* Average Inference Latency: ~42.60 ms
* Real-time prediction support

---

# Sprint Overview

## Sprint I – Building the Intelligence Behind Mental Health Insights

* Data preprocessing
* Feature engineering
* Random Forest model training
* Model evaluation

## Sprint II – HumanLens Interface

* Frontend development
* Flask integration
* UI/UX implementation
* Result visualization

## Sprint III – NeuroPulse System

* IoT integration
* Pulse sensor implementation
* Real-time physiological data processing
* Hybrid assessment system

---

# Outcomes

* Developed an ML-based mental health assessment system
* Integrated IoT pulse sensing functionality
* Created a real-time Flask web application
* Implemented explainable and ethical predictions
* Improved accessibility for mental health awareness

---

# Ethical Considerations

Mindscapes is designed only for awareness and preliminary assessment.
The system does not provide clinical diagnosis or replace professional medical consultation.

---

# Future Enhancements

* Mobile application support
* Additional wearable sensor integration
* Cloud deployment
* Advanced explainable AI techniques
* Real-time continuous monitoring
* Multi-language support

---

# Authors

Mukund Upadhyay and Team
B.Tech Artificial Intelligence
SRM Institute of Science and Technology

---

# License

This project is developed for academic and research purposes.
