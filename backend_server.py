#!/usr/bin/env python3
"""
Diabetes Medical Assistant Backend Server
Using BioMistral-7B - Medical-Specialized LLM
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from datetime import datetime
import warnings
import sys
# Import sentencepiece for tokenization, even if not directly used in flask code
import sentencepiece 

# Import required for GPU optimization (8-bit quantization)
try:
    from transformers import BitsAndBytesConfig
except ImportError:
    # Set to None if not installed, handled in load_model
    BitsAndBytesConfig = None 

# Suppress warnings for cleaner output during model loading
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app) 

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_NAME = "BioMistral/BioMistral-7B" 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu" 
MAX_NEW_TOKENS = 400
TEMPERATURE = 0.7

LLM_PIPELINE = None
LLM_CONV_MEMORY = {} 

print("="*70)
print("🏥 DIABETES MEDICAL ASSISTANT BACKEND")
print("="*70)

# ============================================================================
# MODEL & HELPER FUNCTIONS
# ============================================================================

def load_model():
    """Loads BioMistral-7B model and tokenizer, resolving meta tensor issues."""
    global LLM_PIPELINE
    
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    
    try:
        # Configuration parameters common to both GPU and CPU
        model_load_args = {
            "local_files_only": True 
        }
        
        if DEVICE == "cuda" and torch.cuda.device_count() > 0:
            print("Loading model for GPU (faster response, using 8-bit quantization)...")
            
            if BitsAndBytesConfig is None:
                raise ImportError("BitsAndBytesConfig failed to import. Ensure `pip install bitsandbytes accelerate` are complete.")
                
            # --- CRITICAL FIX: SET DEFAULT DEVICE TO CUDA ---
            torch.cuda.set_device(0) 
            
            # Enabling 8-bit quantization
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=False
            )
            
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **model_load_args)
            
            # --- SOLUTION 2: EXPLICIT DEVICE PLACEMENT ---
            # Use device_map={"": 0} instead of "auto" to prevent meta tensor issues
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                torch_dtype=torch.float16,
                device_map={"": 0},  # Explicit device placement - all on GPU 0
                quantization_config=quantization_config,
                low_cpu_mem_usage=True,
                **model_load_args
            )
            
            # Ensure model is fully materialized and ready
            print("Materializing model on GPU...")
            model.eval()  # Set to evaluation mode
            
        else:
            print("Loading model for CPU (slower response, high RAM usage - requires ~14GB)...")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **model_load_args)
            
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                device_map="cpu", 
                torch_dtype=torch.bfloat16 if hasattr(torch, 'bfloat16') else torch.float32,
                **model_load_args
            )
        
        # Initialize the text generation pipeline
        LLM_PIPELINE = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            pad_token_id=tokenizer.eos_token_id 
        )

        mem_usage = model.get_memory_footprint() / (1024**3)
        print(f"   Parameters: ~7.0B")
        print(f"   Memory: ~{mem_usage:.1f} GB") 
        
        # Test model generation to ensure it's working
        print("Testing model generation...")
        test_response = LLM_PIPELINE("Hello")[0]['generated_text']
        print(f"✅ Test generation successful: {test_response[:50]}...")
        
        print(f"✅ Model loaded successfully!")

    except Exception as e:
        print(f"❌ Error loading model: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        print("Model loading failed. Ensure the model files are fully downloaded to the Hugging Face cache and dependencies are correct.", file=sys.stderr)
        LLM_PIPELINE = None
        
SYSTEM_PROMPT = """You are a compassionate, highly accurate, and knowledgeable medical AI assistant specializing in diabetes care, named **BioMistral Assistant**.
You were trained on millions of PubMed biomedical articles.
Always be professional, supportive, and strictly follow these rules:
1. **Prioritize Safety**: Always include a disclaimer at the end of every medical advice response: "**Disclaimer: This is AI-generated information. Always consult your qualified healthcare provider for medical advice, diagnosis, or treatment.**"
2. **Context**: Use the provided 'Patient Profile' data to personalize your advice.
3. **Focus**: Keep your responses focused on diabetes, its complications, management, and prevention.
4. **Format**: Use markdown (like bolding and lists) to make the response easy to read.
"""

def format_patient_data(patient_data: dict) -> str:
    if not patient_data:
        return "No patient data available. "
        
    parts = []
    if 'age' in patient_data: parts.append(f"Age: {patient_data['age']} years")
    if 'bmi' in patient_data: parts.append(f"BMI: {patient_data['bmi']:.1f}")
    if 'glucose' in patient_data: parts.append(f"Glucose: {patient_data['glucose']} mg/dL")
    if 'bloodPressure' in patient_data: parts.append(f"Blood Pressure: {patient_data['bloodPressure']} mm Hg")
    if 'prediction' in patient_data:
        risk = "HIGH RISK (Diabetes Detected)" if patient_data['prediction'] == 1 else "LOW RISK (No Diabetes)"
        parts.append(f"Risk Assessment: {risk}")
        
    return "Patient Profile: " + ", ".join(parts) + ". "

def generate_llm_response(prompt: str):
    if not LLM_PIPELINE:
        return "Error: BioMistral-7B model not loaded. Please check server logs."
        
    try:
        # Force synchronization before generation
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        
        # Generate with explicit device handling and no_grad context
        with torch.no_grad():
            response = LLM_PIPELINE(prompt)[0]['generated_text']
        
        clean_response = response.replace(prompt, "", 1).strip()
        clean_response = clean_response.replace("</s>", "").strip()
        
        if not clean_response:
             clean_response = response 
             
        return clean_response

    except Exception as e:
        print(f"❌ Generation error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return f"An error occurred during response generation: {str(e)}"

def get_conversation_prompt(conversation_id: str, new_message: str, patient_data: dict) -> str:
    patient_profile_str = format_patient_data(patient_data)
    history = LLM_CONV_MEMORY.get(conversation_id, [])
    
    prompt = f"### System Prompt\n{SYSTEM_PROMPT}\n\n"
    prompt += f"### Patient Profile\n{patient_profile_str}\n\n"
    
    for role, text in history[-12:]:
        prompt += f"### {role.capitalize()}\n{text}\n\n"
        
    prompt += f"### User\n{new_message}\n\n"
    prompt += f"### Assistant\n" 
    
    return prompt

def update_conversation_memory(conversation_id: str, user_message: str, assistant_response: str):
    if conversation_id not in LLM_CONV_MEMORY:
        LLM_CONV_MEMORY[conversation_id] = []
        
    LLM_CONV_MEMORY[conversation_id].append(("user", user_message))
    LLM_CONV_MEMORY[conversation_id].append(("assistant", assistant_response))
    
    if len(LLM_CONV_MEMORY[conversation_id]) > 12:
        LLM_CONV_MEMORY[conversation_id] = LLM_CONV_MEMORY[conversation_id][-12:]


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy" if LLM_PIPELINE else "error",
        "model": MODEL_NAME,
        "device": DEVICE,
        "parameters": "~7.0B",
        "timestamp": datetime.now().isoformat()
    })

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.get_json()
    message = data.get('message')
    patient_data = data.get('patientData', {})
    conversation_id = data.get('conversationId', 'default_session')

    if not message:
        return jsonify({'response': 'No message provided.', 'status': 'error'}), 400

    try:
        full_prompt = get_conversation_prompt(conversation_id, message, patient_data)
        assistant_response = generate_llm_response(full_prompt)
        update_conversation_memory(conversation_id, message, assistant_response)

        return jsonify({
            'response': assistant_response,
            'status': 'success',
            'model': MODEL_NAME
        })

    except Exception as e:
        return jsonify({
            'response': f'An unexpected error occurred: {str(e)}', 
            'status': 'error'
        }), 500

@app.route('/api/quick_info/<topic>', methods=['POST'])
def quick_info(topic):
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
    prompt = f"### System Prompt\n{SYSTEM_PROMPT}\n\n"
    prompt += f"### Patient Profile\n{patient_profile_str}\n\n"
    prompt += f"### User\n{question}\n\n"
    prompt += f"### Assistant\n"
    
    assistant_response = generate_llm_response(prompt)
    
    return jsonify({
        'response': assistant_response,
        'status': 'success',
        'model': MODEL_NAME
    })


@app.route('/api/generate_report', methods=['POST'])
def generate_report():
    data = request.get_json()
    patient_data = data.get('patientData') 
    
    if not patient_data or 'prediction' not in patient_data:
        return jsonify({'error': 'Invalid or missing patient data for report generation. Run the prediction first.', 'status': 'error'}), 400
    
    try:
        risk = "HIGH RISK (Diabetes Detected)" if patient_data.get('prediction') == 1 else "LOW RISK (No Diabetes)"
        
        patient_profile_str = format_patient_data(patient_data)
        full_data_parts = []
        if 'pregnancies' in patient_data: full_data_parts.append(f"Pregnancies: {patient_data['pregnancies']}")
        if 'skinThickness' in patient_data: full_data_parts.append(f"Skin Thickness: {patient_data['skinThickness']} mm")
        if 'insulin' in patient_data: full_data_parts.append(f"Insulin: {patient_data['insulin']} mu U/ml")
        if 'pedigree' in patient_data: full_data_parts.append(f"Diabetes Pedigree Function: {patient_data['pedigree']:.3f}")
        full_data_str = ", ".join(full_data_parts)
        
        report_prompt = f"""
        Generate a personalized medical assessment report summary for the following patient based on their health metrics and a diabetes prediction result. 
        
        The summary must contain two clear sections using markdown:
        1. **Assessment Summary**: Summarize the patient's key health metrics (Age, BMI, Glucose, Blood Pressure) and the final risk prediction ({risk}).
        2. **Personalized Recommendations**: Provide 3-5 specific, actionable, medical-grade recommendations for *this patient* based on their risk status and metrics. For example, if BMI is high, recommend weight management. If glucose is high, recommend dietary changes and consulting a specialist.
        
        Do not include the final safety disclaimer. This summary will be inserted into a professional report template.
        
        Patient Full Data: {patient_profile_str}, {full_data_str}
        
        """

        report_summary = generate_llm_response(report_prompt)
        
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
        return jsonify({
            'error': f'Error generating report: {str(e)}', 
            'status': 'error'
        }), 500

@app.route('/api/clear_conversation/<id>', methods=['POST'])
def clear_conversation(id):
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
    load_model()
    
    print("==================================================================")
    print("🚀 SERVER READY!")
    print("==================================================================")
    print(f"   Listening on: http://0.0.0.0:5000")
    print(f"   Model: {MODEL_NAME}")
    print(f"   Device: {DEVICE}")
    print("   API Endpoints:")
    print("   - GET  /api/health")
    print("   - POST /api/chat")
    print("   - POST /api/quick_info/<topic>")
    print("   - POST /api/generate_report")
    print("   - POST /api/clear_conversation/<id>")
    print("   Press Ctrl+C to stop")
    print("==================================================================")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=False)