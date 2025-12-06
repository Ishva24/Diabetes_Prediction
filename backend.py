#!/usr/bin/env python3
"""
Diabetes Medical Assistant Backend Server
Using OpenRouter API with Free Medical Models
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
from datetime import datetime
import sys
import os

app = Flask(__name__)
CORS(app) 

# ============================================================================
# CONFIGURATION
# ============================================================================

# OpenRouter API Configuration
# OPTION 1: Use environment variable (recommended)
# OPTION 2: Paste your key directly here (replace the string below)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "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")  # Replace with your key
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# Model Selection (Free models available)
# MODEL_NAME = "meta-llama/llama-3.2-3b-instruct:free"  # Often rate-limited
MODEL_NAME = "google/gemma-2-9b-it:free"  # More reliable free option
# Other alternatives if rate-limited:
# "microsoft/phi-3-mini-128k-instruct:free"
# "meta-llama/llama-3.2-1b-instruct:free"
# "nousresearch/hermes-3-llama-3.1-405b:free" (very powerful but may be slow)

LLM_CONV_MEMORY = {} 
API_AVAILABLE = False

print("="*70)
print("🏥 DIABETES MEDICAL ASSISTANT BACKEND")
print("="*70)

# ============================================================================
# MODEL & HELPER FUNCTIONS
# ============================================================================

def test_api_connection():
    """Test if OpenRouter API is accessible."""
    global API_AVAILABLE
    
    print(f"Model: {MODEL_NAME}")
    print(f"API: OpenRouter")
    
    try:
        print("Testing API connection...")
        
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json"
        }
        
        test_payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "user", "content": "Hello"}
            ]
        }
        
        response = requests.post(
            OPENROUTER_BASE_URL,
            headers=headers,
            json=test_payload,
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ API connection successful!")
            print(f"✅ Model {MODEL_NAME} is available!")
            API_AVAILABLE = True
            return True
        else:
            print(f"⚠️ API returned status code: {response.status_code}")
            print(f"Response: {response.text}")
            API_AVAILABLE = False
            return False
            
    except requests.exceptions.ConnectionError as e:
        print(f"❌ Network error: Cannot connect to OpenRouter API")
        print(f"Please check your internet connection")
        API_AVAILABLE = False
        return False
    except Exception as e:
        print(f"❌ Error testing API: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        API_AVAILABLE = False
        return False

SYSTEM_PROMPT = """You are a compassionate, highly accurate, and knowledgeable medical AI assistant specializing in diabetes care, named **Diabetes Care Assistant**.
Always be professional, supportive, and strictly follow these rules:
1. **Prioritize Safety**: Always include a disclaimer at the end of every medical advice response: "**Disclaimer: This is AI-generated information. Always consult your qualified healthcare provider for medical advice, diagnosis, or treatment.**"
2. **Context**: Use the provided 'Patient Profile' data to personalize your advice.
3. **Focus**: Keep your responses focused on diabetes, its complications, management, and prevention.
4. **Format**: Use markdown (like bolding and lists) to make the response easy to read.
5. **Conciseness**: Keep responses clear and concise while being thorough.
"""

def format_patient_data(patient_data: dict) -> str:
    """Format patient data into a readable string."""
    if not patient_data:
        return "No patient data available."
        
    parts = []
    if 'age' in patient_data: parts.append(f"Age: {patient_data['age']} years")
    if 'bmi' in patient_data: parts.append(f"BMI: {patient_data['bmi']:.1f}")
    if 'glucose' in patient_data: parts.append(f"Glucose: {patient_data['glucose']} mg/dL")
    if 'bloodPressure' in patient_data: parts.append(f"Blood Pressure: {patient_data['bloodPressure']} mm Hg")
    if 'prediction' in patient_data:
        risk = "HIGH RISK (Diabetes Detected)" if patient_data['prediction'] == 1 else "LOW RISK (No Diabetes)"
        parts.append(f"Risk Assessment: {risk}")
        
    return "Patient Profile: " + ", ".join(parts)

def generate_llm_response(messages: list) -> str:
    """Generate response using OpenRouter API."""
    if not API_AVAILABLE:
        return "Error: API not available. Please check server logs and internet connection."
        
    try:
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:5000",  # Optional
            "X-Title": "Diabetes Medical Assistant"    # Optional
        }
        
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 500
        }
        
        response = requests.post(
            OPENROUTER_BASE_URL,
            headers=headers,
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            
            # Extract the assistant's response
            if 'choices' in result and len(result['choices']) > 0:
                message = result['choices'][0].get('message', {})
                content = message.get('content', '')
                return content if content else "No response generated."
            else:
                return "No response generated."
        else:
            error_msg = f"API Error (Status {response.status_code}): {response.text}"
            print(f"❌ {error_msg}", file=sys.stderr)
            return f"An error occurred: {error_msg}"

    except requests.exceptions.Timeout:
        return "Request timed out. Please try again."
    except requests.exceptions.ConnectionError:
        return "Network error. Please check your internet connection."
    except Exception as e:
        print(f"❌ Generation error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return f"An error occurred during response generation: {str(e)}"

def build_conversation_messages(conversation_id: str, new_message: str, patient_data: dict) -> list:
    """Build message array for API including conversation history."""
    patient_profile_str = format_patient_data(patient_data)
    history = LLM_CONV_MEMORY.get(conversation_id, [])
    
    # Start with system message
    messages = [
        {
            "role": "system",
            "content": f"{SYSTEM_PROMPT}\n\n{patient_profile_str}"
        }
    ]
    
    # Add conversation history (last 6 exchanges = 12 messages)
    for role, content in history[-12:]:
        messages.append({
            "role": role,
            "content": content
        })
    
    # Add new user message
    messages.append({
        "role": "user",
        "content": new_message
    })
    
    return messages

def update_conversation_memory(conversation_id: str, user_message: str, assistant_response: str):
    """Update conversation memory with new exchange."""
    if conversation_id not in LLM_CONV_MEMORY:
        LLM_CONV_MEMORY[conversation_id] = []
        
    LLM_CONV_MEMORY[conversation_id].append(("user", user_message))
    LLM_CONV_MEMORY[conversation_id].append(("assistant", assistant_response))
    
    # Keep only last 12 messages (6 exchanges)
    if len(LLM_CONV_MEMORY[conversation_id]) > 12:
        LLM_CONV_MEMORY[conversation_id] = LLM_CONV_MEMORY[conversation_id][-12:]


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy" if API_AVAILABLE else "error",
        "model": MODEL_NAME,
        "api": "OpenRouter",
        "timestamp": datetime.now().isoformat()
    })

@app.route('/api/chat', methods=['POST'])
def chat():
    """Main chat endpoint with conversation memory."""
    data = request.get_json()
    message = data.get('message')
    patient_data = data.get('patientData', {})
    conversation_id = data.get('conversationId', 'default_session')

    if not message:
        return jsonify({'response': 'No message provided.', 'status': 'error'}), 400

    try:
        # Build messages array with history
        messages = build_conversation_messages(conversation_id, message, patient_data)
        
        # Generate response
        assistant_response = generate_llm_response(messages)
        
        # Update conversation memory
        update_conversation_memory(conversation_id, message, assistant_response)

        return jsonify({
            'response': assistant_response,
            'status': 'success',
            'model': MODEL_NAME
        })

    except Exception as e:
        print(f"❌ Chat error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return jsonify({
            'response': f'An unexpected error occurred: {str(e)}', 
            'status': 'error'
        }), 500

@app.route('/api/quick_info/<topic>', methods=['POST'])
def quick_info(topic):
    """Quick information endpoint for predefined topics."""
    data = request.get_json()
    patient_data = data.get('patientData', {})
    
    topic_map = {
        'symptoms': 'What are the common symptoms and diagnostic criteria for Type 2 diabetes?',
        'treatment': 'What are the main medication and non-medication treatment options for diabetes?',
        'diet': 'What are the recommended dietary guidelines for a person with diabetes, focusing on glycemic index and food groups to avoid?',
        'prevention': 'What are the key lifestyle changes for diabetes prevention?',
        'prognosis': 'Provide a summary of the long-term prognosis, potential complications, and latest research updates for diabetes.',
        'specialist': 'When and why should a patient consult different specialists (Endocrinologist, Podiatrist, etc.) for diabetes care?',
        'support': 'What resources and strategies are available for emotional support and managing mental health challenges like diabetes burnout?',
        'overview': 'Provide a comprehensive overview of Diabetes Mellitus, including the main types and global impact.'
    }
    
    question = topic_map.get(topic.lower(), f"Provide a comprehensive, easy-to-understand explanation of '{topic}' related to diabetes.")

    patient_profile_str = format_patient_data(patient_data)
    
    messages = [
        {
            "role": "system",
            "content": f"{SYSTEM_PROMPT}\n\n{patient_profile_str}"
        },
        {
            "role": "user",
            "content": question
        }
    ]
    
    assistant_response = generate_llm_response(messages)
    
    return jsonify({
        'response': assistant_response,
        'status': 'success',
        'model': MODEL_NAME
    })


@app.route('/api/generate_report', methods=['POST'])
def generate_report():
    """Generate comprehensive diabetes assessment report."""
    data = request.get_json()
    patient_data = data.get('patientData') 
    
    if not patient_data or 'prediction' not in patient_data:
        return jsonify({
            'error': 'Invalid or missing patient data for report generation. Run the prediction first.', 
            'status': 'error'
        }), 400
    
    try:
        risk = "HIGH RISK (Diabetes Detected)" if patient_data.get('prediction') == 1 else "LOW RISK (No Diabetes)"
        
        patient_profile_str = format_patient_data(patient_data)
        full_data_parts = []
        if 'pregnancies' in patient_data: full_data_parts.append(f"Pregnancies: {patient_data['pregnancies']}")
        if 'skinThickness' in patient_data: full_data_parts.append(f"Skin Thickness: {patient_data['skinThickness']} mm")
        if 'insulin' in patient_data: full_data_parts.append(f"Insulin: {patient_data['insulin']} mu U/ml")
        if 'pedigree' in patient_data: full_data_parts.append(f"Diabetes Pedigree Function: {patient_data['pedigree']:.3f}")
        full_data_str = ", ".join(full_data_parts)
        
        report_question = f"""
Generate a personalized medical assessment report summary for the following patient based on their health metrics and a diabetes prediction result. 

The summary must contain two clear sections using markdown:
1. **Assessment Summary**: Summarize the patient's key health metrics (Age, BMI, Glucose, Blood Pressure) and the final risk prediction ({risk}).
2. **Personalized Recommendations**: Provide 3-5 specific, actionable, medical-grade recommendations for *this patient* based on their risk status and metrics. For example, if BMI is high, recommend weight management. If glucose is high, recommend dietary changes and consulting a specialist.

Do not include the final safety disclaimer. This summary will be inserted into a professional report template.

Patient Full Data: {patient_profile_str}, {full_data_str}
"""

        messages = [
            {
                "role": "system",
                "content": "You are a medical AI assistant specializing in diabetes care. Provide professional, accurate medical assessments."
            },
            {
                "role": "user",
                "content": report_question
            }
        ]

        report_summary = generate_llm_response(messages)
        
        report_template = f"""
==================================================================
        DIABETES RISK ASSESSMENT REPORT - {datetime.now().strftime("%Y-%m-%d")}
==================================================================

PATIENT SUMMARY
{patient_profile_str}

FULL INPUT DATA
{full_data_str}

PREDICTION RESULT
Risk Level: {risk}

ANALYSIS & RECOMMENDATIONS
{report_summary.strip()}

==================================================================
DISCLAIMER
This report is generated by an AI-powered diabetes prediction system and should not 
replace professional medical advice. Always consult with a healthcare provider for 
proper diagnosis and treatment.
==================================================================
"""
        
        return jsonify({
            'report': report_template.strip(),
            'summary': report_summary.strip(),
            'status': 'success'
        })
        
    except Exception as e:
        print(f"❌ Report generation error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': f'Error generating report: {str(e)}', 
            'status': 'error'
        }), 500

@app.route('/api/clear_conversation/<id>', methods=['POST'])
def clear_conversation(id):
    """Clear conversation history for a specific conversation ID."""
    if id in LLM_CONV_MEMORY:
        del LLM_CONV_MEMORY[id]
        status = "success"
        message = f"Conversation history for ID '{id}' cleared."
    else:
        status = "warning"
        message = f"Conversation history for ID '{id}' not found."
        
    return jsonify({
        'status': status,
        'message': message
    })

# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == '__main__':
    # Test API connection
    api_works = test_api_connection()
    
    if not api_works:
        print("="*70)
        print("⚠️ WARNING: API connection failed!")
        print("="*70)
        print("The server will start but responses may not work.")
        print("Please check:")
        print("1. Internet connection is working")
        print("2. OpenRouter API is accessible")
        print("3. Try setting your own API key:")
        print("   export OPENROUTER_API_KEY='your-key-here'")
        print("   Get free key at: https://openrouter.ai/keys")
        print("="*70)
    
    print("==================================================================")
    print("🚀 SERVER READY!")
    print("==================================================================")
    print(f"   Listening on: http://0.0.0.0:5000")
    print(f"   Model: {MODEL_NAME}")
    print(f"   API: OpenRouter (Free Tier)")
    print("   API Endpoints:")
    print("   - GET  /api/health")
    print("   - POST /api/chat")
    print("   - POST /api/quick_info/<topic>")
    print("   - POST /api/generate_report")
    print("   - POST /api/clear_conversation/<id>")
    print("   Press Ctrl+C to stop")
    print("==================================================================")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)