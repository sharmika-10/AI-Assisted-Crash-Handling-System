✈️ AI-Assisted Crash Handling System for Enhanced Aviation Survivability

An intelligent aircraft health monitoring system that leverages machine learning to predict engine degradation, detect anomalies, estimate Remaining Useful Life (RUL), and visualize operational risk for proactive maintenance and enhanced aviation safety.

📌 Project Overview

Aircraft engine failures can lead to serious safety risks, unexpected maintenance costs, and operational disruptions. This project presents an AI-assisted predictive maintenance system that analyzes aircraft engine sensor data to identify abnormal operating conditions before critical failures occur.

Using machine learning techniques, the system predicts engine health, estimates the Remaining Useful Life (RUL), detects anomalies, and provides visual insights to support timely maintenance decisions.

🎯 Objectives
 - Predict aircraft engine health using machine learning.
 - Detect anomalies in engine performance.
 - Estimate Remaining Useful Life (RUL).
 - Visualize engine risk distribution.
 - Support predictive maintenance for enhanced aviation safety.
 - Reduce unexpected engine failures and maintenance costs.

✨ Key Features
 ✈️ Aircraft Engine Health Prediction
 📉 Remaining Useful Life (RUL) Estimation
 🚨 Anomaly Detection
 📊 Risk Distribution Visualization
 📈 Model Performance Analysis
 🔍 Predictive Maintenance Support
 📂 Dataset

This project utilizes the NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset, which contains aircraft engine degradation data.

The dataset includes:

 - Training data (train_FD001.txt)
 - Testing data (test_FD001.txt)
 - Remaining Useful Life labels (RUL_FD001.txt)

The dataset provides multiple sensor readings collected during simulated engine operations, making it suitable for predictive maintenance research.

🛠️ Technologies Used
Programming Language
- Python

Libraries
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

Dataset
- NASA CMAPSS Aircraft Engine Dataset

📁 Project Structure

AI-Assisted-Crash-Handling-System/
│
├── data/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   └── RUL_FD001.txt
│
├── main.py
├── actual_vs_predicted.png
├── anomaly_detection.png
├── risk_distribution.png
├── training_validation_loss.png
├── requirements.txt
└── README.md

🚀 Installation
Clone the repository:
  git clone https://github.com/sharmika-10/AI-Assisted-Crash-Handling-System.git
Navigate to the project folder:
 cd AI-Assisted-Crash-Handling-System
Install the required packages:
 pip install -r requirements.txt
Run the project:
 python main.py


📊 Results

The following visualizations demonstrate the model's performance and predictive capabilities.

📈 Actual vs Predicted Remaining Useful Life

![Actual vs Predicted](actual_vs_predicted.png)

🚨 Anomaly Detection

![Anomaly Detection](anomaly_detection.png)

📉 Risk Distribution

![Risk Distribution](risk_distribution.png)

📊 Training and Validation Performance

![Training and Validation](training_validation_loss.png)


💡 Applications
 - Aircraft Predictive Maintenance
 - Engine Health Monitoring
 - Aviation Safety Systems
 - Failure Prediction
 - Aerospace Analytics
 - Maintenance Decision Support

🔮 Future Enhancements
 - Implement Deep Learning models such as LSTM and GRU.
 - Integrate real-time aircraft sensor data.
 - Develop an interactive Streamlit dashboard.
 - Deploy the model on cloud platforms.
 - Incorporate Explainable AI (XAI) techniques.
 - Enable real-time predictive maintenance alerts.

📚 Research Contribution

This project was developed as part of an IEEE research initiative focusing on the application of Artificial Intelligence and Machine Learning for aircraft engine health monitoring and predictive maintenance to enhance aviation survivability.

👩‍💻 Author

Sharmika Lakshmi R S

B.Tech – Artificial Intelligence and Machine Learning

St. Joseph's College of Engineering

GitHub: [sharmika-10](https://github.com/sharmika-10)

⭐ Acknowledgements
 - NASA CMAPSS Dataset
 - Scikit-learn
 - NumPy
 - Pandas
 - Matplotlib

📄 License

This project is intended for academic and research purposes.

If you use this work in research, publications, or educational projects, please acknowledge the author. Commercial use requires prior permission.

⭐ If you found this project helpful, consider giving it a Star on GitHub!
