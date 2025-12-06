
# app_with_assistant.py - Integrated Diabetes Prediction + Medical Assistant
from flask import Flask, request, render_template, jsonify, session
import pickle
import numpy as np
from medical_assistant_bot import DiabetesMedicalAssistant
import os
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change in production

# Load prediction model
with open('models/diabetes_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Initialize medical assistant
assistant = DiabetesMedicalAssistant(
    api_key=os.getenv('OPENAI_API_KEY', 'your-key-here'),
    model='gpt-4'
)

@app.route('/')
def home():
    """Main page with prediction form"""
    return render_template('index_with_assistant.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Predict diabetes risk"""
    try:
        # Get features
        features = [
            float(request.form['pregnancies']),
            float(request.form['glucose']),
            float(request.form['blood_pressure']),
            float(request.form['skin_thickness']),
            float(request.form['insulin']),
            float(request.form['bmi']),
            float(request.form['diabetes_pedigree']),
            float(request.form['age'])
        ]

        # Scale and predict
        features_array = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features_array)

        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]

        # Store patient data in session
        session['patient_data'] = {
            'Pregnancies': features[0],
            'Glucose': features[1],
            'BloodPressure': features[2],
            'SkinThickness': features[3],
            'Insulin': features[4],
            'BMI': features[5],
            'DiabetesPedigreeFunction': features[6],
            'Age': features[7],
            'Prediction': int(prediction),
            'Probability': float(probability[1])
        }

        result = {
            'prediction': 'High Risk - Diabetes Detected' if prediction == 1 else 'Low Risk - No Diabetes',
            'probability': f'{probability[1]*100:.1f}%',
            'risk_level': 'High' if prediction == 1 else 'Low',
            'show_assistant': True
        }

        return render_template('result_with_assistant.html', result=result)

    except Exception as e:
        return f"Error: {str(e)}", 400

@app.route('/chat', methods=['POST'])
def chat():
    """Chat with medical assistant"""
    try:
        data = request.get_json()
        user_message = data.get('message', '')

        # Get patient data from session if available
        patient_data = session.get('patient_data')

        # Get response from assistant
        response = assistant.chat(user_message, patient_data)

        return jsonify({
            'response': response,
            'status': 'success'
        })

    except Exception as e:
        return jsonify({
            'response': f'I apologize, but I encountered an error: {str(e)}',
            'status': 'error'
        }), 500

@app.route('/get_info/<topic>', methods=['GET'])
def get_info(topic):
    """Get specific medical information"""
    try:
        patient_data = session.get('patient_data')

        if topic == 'overview':
            response = assistant.get_diabetes_overview()
        elif topic == 'symptoms':
            response = assistant.explain_symptoms_diagnosis()
        elif topic == 'treatment':
            response = assistant.get_treatment_options()
        elif topic == 'prevention':
            response = assistant.get_prevention_care_tips()
        elif topic == 'prognosis':
            response = assistant.get_prognosis_research()
        elif topic == 'specialist':
            response = assistant.when_to_consult_specialist(patient_data)
        else:
            response = "Topic not found. Please ask a specific question."

        return jsonify({
            'response': response,
            'status': 'success'
        })

    except Exception as e:
        return jsonify({
            'response': f'Error: {str(e)}',
            'status': 'error'
        }), 500

@app.route('/generate_report', methods=['GET'])
def generate_report():
    """Generate comprehensive patient report"""
    try:
        patient_data = session.get('patient_data')

        if not patient_data:
            return jsonify({
                'error': 'No patient data available',
                'status': 'error'
            }), 400

        prediction_result = {
            'prediction': patient_data['Prediction'],
            'probability': patient_data['Probability']
        }

        report_summary = assistant.generate_report_summary(
            patient_data,
            prediction_result
        )

        # Create downloadable report
        report_content = f"""DIABETES RISK ASSESSMENT REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{"="*80}

PATIENT INFORMATION
Age: {patient_data['Age']} years
BMI: {patient_data['BMI']}
Glucose: {patient_data['Glucose']} mg/dL
Blood Pressure: {patient_data['BloodPressure']} mm Hg

PREDICTION RESULT
Risk Level: {'HIGH RISK - Diabetes Detected' if patient_data['Prediction'] == 1 else 'LOW RISK - No Diabetes'}
Confidence: {patient_data['Probability']*100:.1f}%

{"="*80}

ANALYSIS & RECOMMENDATIONS

{report_summary}

{"="*80}

DISCLAIMER
This report is generated by an AI-powered diabetes prediction system and should not 
replace professional medical advice. Please consult with a healthcare provider for 
proper diagnosis and treatment.
"""

        return jsonify({
            'report': report_content,
            'summary': report_summary,
            'status': 'success'
        })

    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

@app.route('/find_hospitals', methods=['POST'])
def find_hospitals():
    """Provide hospital finding guidance"""
    try:
        data = request.get_json()
        location = data.get('location', 'your area')

        response = assistant.find_nearby_hospitals(location)

        return jsonify({
            'response': response,
            'status': 'success'
        })

    except Exception as e:
        return jsonify({
            'response': f'Error: {str(e)}',
            'status': 'error'
        }), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
