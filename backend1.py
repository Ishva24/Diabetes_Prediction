#!/usr/bin/env python3
"""
Diabetes Medical Assistant Backend Server
Using Ollama - Local LLM (Easy Setup, No GPU Required)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
from datetime import datetime
import sys
import json

app = Flask(__name__)
CORS(app) 

# ============================================================================
# CONFIGURATION
# ============================================================================

# Ollama Configuration (runs locally on your machine)
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_API_URL = f"{OLLAMA_BASE_URL}/api/chat"

# Model Selection - Choose one:
# MODEL_NAME = "llama3.2:3b"           # Faster, smaller (2GB RAM)
MODEL_NAME = "llama3.2:latest"         # Better quality (4.7GB RAM)
# MODEL_NAME = "mistral:latest"        # Alternative (4.1GB RAM)
# MODEL_NAME = "gemma2:9b"             # Larger, more detailed (5.5GB RAM)
# MODEL_NAME = "meditron:7b"           # Medical-specialized (4GB RAM)

LLM_CONV_MEMORY = {} 
OLLAMA_AVAILABLE = False

print("="*70)
print("🏥 DIABETES MEDICAL ASSISTANT BACKEND")
print("="*70)

# ============================================================================
# MODEL & HELPER FUNCTIONS
# ============================================================================

def check_ollama():
    """Check if Ollama is running and model is available."""
    global OLLAMA_AVAILABLE
    
    print(f"Model: {MODEL_NAME}")
    print(f"Backend: Ollama (Local)")
    
    try:
        # Check if Ollama is running
        print("Checking Ollama service...")
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        
        if response.status_code == 200:
            models = response.json().get('models', [])
            model_names = [m['name'] for m in models]
            
            print(f"✅ Ollama is running!")
            print(f"Available models: {', '.join(model_names) if model_names else 'None'}")
            
            # Check if our model is available
            if any(MODEL_NAME in name for name in model_names):
                print(f"✅ Model {MODEL_NAME} is available!")
                OLLAMA_AVAILABLE = True
                
                # Test generation
                print("Testing model generation...")
                test_response = generate_llm_response([
                    {"role": "user", "content": "Hello, respond in 1 sentence."}
                ])
                print(f"✅ Test successful: {test_response[:100]}...")
                
                return True
            else:
                print(f"⚠️ Model {MODEL_NAME} not found!")
                print(f"\nTo install the model, run:")
                print(f"   ollama pull {MODEL_NAME}")
                OLLAMA_AVAILABLE = False
                return False
        else:
            print(f"⚠️ Ollama returned status: {response.status_code}")
            OLLAMA_AVAILABLE = False
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to Ollama!")
        print("\nPlease install and start Ollama:")
        print("1. Download from: https://ollama.com/download")
        print("2. Install and start Ollama")
        print("3. Run: ollama pull llama3.2")
        print("4. Restart this server")
        OLLAMA_AVAILABLE = False
        return False
    except Exception as e:
        print(f"❌ Error checking Ollama: {e}")
        import traceback
        traceback.print_exc()
        OLLAMA_AVAILABLE = False
        return False

SYSTEM_PROMPT = """You are a compassionate, highly accurate, and knowledgeable medical AI assistant specializing in diabetes care, named **Diabetes Care Assistant**.

Always be professional, supportive, and strictly follow these rules:

1. **Prioritize Safety**: Always include a disclaimer at the end of every medical advice response: "**Disclaimer: This is AI-generated information. Always consult your qualified healthcare provider for medical advice, diagnosis, or treatment.**"

2. **Context**: Use the provided 'Patient Profile' data to personalize your advice.

3. **Focus**: Keep your responses focused on diabetes, its complications, management, and prevention.

4. **Format**: Use markdown (like bolding and lists) to make the response easy to read.

5. **Detail & Thoroughness**: Provide comprehensive, detailed explanations:
   - Write AT LEAST 4-6 substantial paragraphs for general questions
   - Include clear explanations of medical terms and concepts
   - Provide multiple relevant examples and scenarios
   - Give step-by-step guidance when appropriate
   - Include evidence-based recommendations with reasoning
   - Cover both immediate actions and long-term strategies
   - Mention potential complications or important considerations
   - Add practical tips and real-world applications
   
6. **Depth Over Brevity**: Never give short, superficial answers. Expand thoroughly on topics with:
   - Biological and physiological mechanisms
   - Clinical evidence and research findings
   - Practical lifestyle advice with specific examples
   - Risk factors and warning signs
   - Prevention strategies
   - Management techniques

Your responses should be educational, empowering, and thorough enough that the patient feels well-informed."""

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

def generate_llm_response(messages: list, stream: bool = False) -> str:
    """Generate response using Ollama."""
    if not OLLAMA_AVAILABLE:
        return "Error: Ollama model not available. Please check server logs."
        
    try:
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 2000,  # Maximum tokens to generate
                "top_p": 0.9,
                "top_k": 40
            }
        }
        
        response = requests.post(
            OLLAMA_API_URL,
            json=payload,
            timeout=120  # 2 minutes timeout for long responses
        )
        
        if response.status_code == 200:
            result = response.json()
            
            # Extract the assistant's message
            if 'message' in result:
                content = result['message'].get('content', '')
                return content if content else "No response generated."
            else:
                return "No response generated."
        else:
            error_msg = f"Ollama Error (Status {response.status_code}): {response.text}"
            print(f"❌ {error_msg}", file=sys.stderr)
            return f"An error occurred: {error_msg}"

    except requests.exceptions.Timeout:
        return "Request timed out. The model might be generating a long response. Please try again."
    except requests.exceptions.ConnectionError:
        return "Cannot connect to Ollama. Make sure Ollama is running."
    except Exception as e:
        print(f"❌ Generation error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return f"An error occurred during response generation: {str(e)}"

def build_conversation_messages(conversation_id: str, new_message: str, patient_data: dict) -> list:
    """Build message array including conversation history."""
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
        "status": "healthy" if OLLAMA_AVAILABLE else "error",
        "model": MODEL_NAME,
        "backend": "Ollama (Local)",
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
        'symptoms': '''Provide a comprehensive and detailed explanation of Type 2 diabetes symptoms and diagnosis. Your response should include:

1. Early warning signs and how they develop
2. Advanced symptoms that appear over time
3. Detailed explanation of diagnostic criteria (fasting glucose, HbA1c, OGTT)
4. The biological mechanisms behind each symptom (why they occur)
5. What patients should monitor and when to seek medical attention
6. Differences between Type 1 and Type 2 symptoms

Write at least 5-6 detailed paragraphs with medical explanations.''',

        'treatment': '''Provide an extensive overview of diabetes treatment options. Include:

1. Detailed explanation of first-line medications (Metformin, Sulfonylureas, etc.)
2. Advanced medication classes (GLP-1 agonists, SGLT2 inhibitors, DPP-4 inhibitors)
3. Insulin therapy - types, timing, and administration
4. How each medication works at a biological level
5. Expected benefits and potential side effects
6. Non-medication approaches: diet, exercise, stress management
7. Treatment progression and combination therapy
8. Monitoring and adjusting treatment plans

Write at least 6-7 comprehensive paragraphs covering all aspects.''',

        'diet': '''Provide detailed dietary guidelines for diabetes management. Include:

1. Comprehensive explanation of glycemic index and glycemic load
2. Specific food groups: what to eat abundantly, moderately, and avoid
3. Carbohydrate counting and portion control strategies
4. Role of fiber, protein, and healthy fats in glucose control
5. Meal timing and frequency recommendations
6. Practical meal planning with specific examples
7. Reading food labels and making smart choices
8. Cultural adaptations and eating out strategies
9. Common dietary mistakes and how to avoid them

Provide at least 6-7 detailed paragraphs with multiple examples.''',

        'prevention': '''Provide a comprehensive guide to preventing Type 2 diabetes. Include:

1. Detailed lifestyle modifications backed by research
2. Exercise recommendations: types, frequency, duration, intensity
3. Weight management strategies with realistic goals
4. Dietary changes for prevention (not just management)
5. Stress reduction techniques and their impact
6. Sleep quality and its role in glucose metabolism
7. Specific risk factors and how to address each one
8. The science behind why these interventions work
9. Creating sustainable habits and avoiding burnout

Write at least 6-7 detailed paragraphs with actionable steps.''',

        'prognosis': '''Provide detailed information about diabetes prognosis and complications. Include:

1. Long-term outlook with and without proper management
2. Cardiovascular complications: mechanism, prevention, management
3. Diabetic neuropathy: types, symptoms, treatment
4. Kidney disease (nephropathy): progression and prevention
5. Eye complications (retinopathy): screening and treatment
6. Foot problems: prevention and care
7. Other complications: skin conditions, infections, cognitive effects
8. Life expectancy considerations and quality of life
9. Latest research and emerging treatments
10. Success stories and positive outcomes with good management

Write at least 7-8 comprehensive paragraphs.''',

        'specialist': '''Provide extensive guidance on healthcare specialists for diabetes. Include:

1. Endocrinologists: role, when to see them, what to expect
2. Certified Diabetes Educators: their importance and services
3. Registered Dietitians: nutritional counseling benefits
4. Podiatrists: foot care and prevention of complications
5. Ophthalmologists: eye exam importance and frequency
6. Nephrologists: kidney health monitoring
7. Cardiologists: cardiovascular risk management
8. Mental health professionals: emotional support
9. How these specialists work together in your care team
10. When referrals are needed and how to prepare for appointments
11. Questions to ask each specialist

Write at least 6-7 detailed paragraphs.''',

        'support': '''Provide comprehensive information about emotional and mental health support for diabetes. Include:

1. Psychological impact of chronic disease diagnosis
2. Diabetes burnout: signs, causes, and solutions
3. Managing anxiety and fear of complications
4. Depression and diabetes: the connection
5. Stress management techniques that work
6. Support groups: types and benefits
7. Family involvement and communication
8. Online communities and resources
9. Professional counseling options
10. Building resilience and coping strategies
11. Self-compassion and realistic expectations
12. Celebrating successes and maintaining motivation

Write at least 7-8 detailed paragraphs with practical strategies.''',

        'overview': '''Provide a comprehensive overview of Diabetes Mellitus. Include:

1. Complete definition and types (Type 1, Type 2, Gestational, LADA, MODY)
2. Detailed pathophysiology: insulin function and glucose metabolism
3. How diabetes develops at a cellular level
4. Global prevalence and demographic patterns
5. Economic and social impact
6. Historical perspective and evolution of understanding
7. Risk factors: genetic, lifestyle, environmental
8. The difference between prediabetes and diabetes
9. Current research directions and future treatments
10. Myths vs. facts about diabetes

Write at least 8-10 comprehensive paragraphs with detailed scientific explanations.'''
    }
    
    question = topic_map.get(topic.lower(), f"Provide a comprehensive, detailed, and thorough explanation of '{topic}' related to diabetes. Include multiple paragraphs with medical explanations, examples, and practical advice.")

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
Generate a detailed and comprehensive personalized medical assessment report for this patient. 

The report must contain two clear sections with substantial detail:

1. **Assessment Summary** (at least 3-4 paragraphs):
   - Analyze each health metric in detail (Age, BMI, Glucose, Blood Pressure)
   - Explain what each value means medically
   - Discuss the risk prediction ({risk}) and its implications
   - Interpret the data in context of diabetes risk factors
   - Mention any concerning patterns or positive indicators

2. **Personalized Recommendations** (at least 4-5 detailed recommendations):
   - Provide 5-7 specific, actionable, evidence-based recommendations
   - Each recommendation should include:
     * What to do (specific action)
     * Why it's important (medical reasoning)
     * How to implement it (practical steps)
     * Expected outcomes and timeline
   - Tailor recommendations to THIS patient's specific metrics
   - Include both immediate actions and long-term strategies
   - Address diet, exercise, monitoring, and lifestyle factors
   - Mention when to follow up with healthcare providers

Patient Data: {patient_profile_str}, {full_data_str}

Write a thorough, detailed assessment that is at least 6-8 substantial paragraphs total.
Do not include the final safety disclaimer as it will be added to the report template.
"""

        messages = [
            {
                "role": "system",
                "content": "You are a medical AI assistant specializing in diabetes care. Provide thorough, detailed, professional medical assessments with comprehensive explanations."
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
    # Check Ollama availability
    ollama_works = check_ollama()
    
    if not ollama_works:
        print("="*70)
        print("⚠️ CRITICAL: Ollama not available!")
        print("="*70)
        print("\n📥 SETUP INSTRUCTIONS:")
        print("1. Download Ollama: https://ollama.com/download")
        print("2. Install Ollama on your system")
        print("3. Open terminal/command prompt and run:")
        print(f"   ollama pull {MODEL_NAME}")
        print("4. Wait for download to complete")
        print("5. Restart this server")
        print("\n💡 TIP: Ollama runs locally, no API key needed!")
        print("="*70)
        sys.exit(1)
    
    print("==================================================================")
    print("🚀 SERVER READY!")
    print("==================================================================")
    print(f"   Listening on: http://0.0.0.0:5000")
    print(f"   Model: {MODEL_NAME}")
    print(f"   Backend: Ollama (Local)")
    print(f"   Ollama URL: {OLLAMA_BASE_URL}")
    print("   API Endpoints:")
    print("   - GET  /api/health")
    print("   - POST /api/chat")
    print("   - POST /api/quick_info/<topic>")
    print("   - POST /api/generate_report")
    print("   - POST /api/clear_conversation/<id>")
    print("\n   💡 Responses will be detailed and comprehensive!")
    print("   ⏱️  Note: Longer responses may take 30-60 seconds")
    print("   Press Ctrl+C to stop")
    print("==================================================================")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)