#!/usr/bin/env python3
"""
Diabetes Medical Assistant Backend Server
Using BioMistral-7B - Medical-Specialized LLM
Enhanced for Detailed, Comprehensive Responses
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from datetime import datetime
import warnings
import sys
import traceback

# Import sentencepiece for tokenization, even if not directly used in flask code
try:
    import sentencepiece
    print("✅ SentencePiece imported successfully")
except ImportError:
    print("⚠️ SentencePiece not found - install with: pip install sentencepiece")

# Import required for GPU optimization (8-bit quantization)
try:
    from transformers import BitsAndBytesConfig
    print("✅ BitsAndBytesConfig imported successfully")
except ImportError:
    BitsAndBytesConfig = None
    print("⚠️ BitsAndBytesConfig not available - install with: pip install bitsandbytes accelerate")

# Suppress warnings for cleaner output during model loading
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app) 

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_NAME = "BioMistral/BioMistral-7B" 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu" 
MAX_NEW_TOKENS = 2000  # Increased from 400 to 2000 for detailed responses
TEMPERATURE = 0.7
TOP_P = 0.9
TOP_K = 50

LLM_PIPELINE = None
LLM_CONV_MEMORY = {} 

print("="*70)
print("🏥 DIABETES MEDICAL ASSISTANT BACKEND")
print("="*70)
print(f"Python Version: {sys.version.split()[0]}")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
print("="*70)

# ============================================================================
# MODEL & HELPER FUNCTIONS
# ============================================================================

def load_model():
    """Loads BioMistral-7B model and tokenizer, resolving meta tensor issues."""
    global LLM_PIPELINE
    
    print(f"\n📦 Loading Model: {MODEL_NAME}")
    print(f"🖥️  Device: {DEVICE}")
    
    try:
        # Configuration parameters common to both GPU and CPU
        model_load_args = {
            "local_files_only": True 
        }
        
        if DEVICE == "cuda" and torch.cuda.device_count() > 0:
            print("⚡ Loading model for GPU (faster response, using 8-bit quantization)...")
            
            if BitsAndBytesConfig is None:
                raise ImportError("BitsAndBytesConfig failed to import. Ensure `pip install bitsandbytes accelerate` are complete.")
                
            # --- CRITICAL FIX: SET DEFAULT DEVICE TO CUDA ---
            torch.cuda.set_device(0) 
            print("✓ CUDA device set to GPU 0")
            
            # Enabling 8-bit quantization
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=False
            )
            print("✓ Quantization config created")
            
            print("📥 Loading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **model_load_args)
            print("✅ Tokenizer loaded!")
            
            print("📥 Loading model (this may take 1-2 minutes)...")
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
            print("⚙️  Materializing model on GPU...")
            model.eval()  # Set to evaluation mode
            print("✅ Model materialized!")
            
        else:
            print("💻 Loading model for CPU (slower response, high RAM usage - requires ~14GB)...")
            
            print("📥 Loading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **model_load_args)
            print("✅ Tokenizer loaded!")
            
            print("📥 Loading model (this may take 2-3 minutes)...")
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                device_map="cpu", 
                torch_dtype=torch.bfloat16 if hasattr(torch, 'bfloat16') else torch.float32,
                **model_load_args
            )
            print("✅ Model loaded!")
        
        # Initialize the text generation pipeline with enhanced settings
        print("🔧 Initializing text generation pipeline...")
        LLM_PIPELINE = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
            do_sample=True,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id 
        )
        print("✅ Pipeline initialized!")

        mem_usage = model.get_memory_footprint() / (1024**3)
        print(f"\n📊 Model Statistics:")
        print(f"   Parameters: ~7.0B")
        print(f"   Memory Usage: ~{mem_usage:.1f} GB") 
        print(f"   Max Tokens: {MAX_NEW_TOKENS}")
        
        # Test model generation to ensure it's working
        print("\n🧪 Testing model generation...")
        test_response = LLM_PIPELINE("Hello, respond briefly.")[0]['generated_text']
        print(f"✅ Test generation successful!")
        print(f"   Response preview: {test_response[:80]}...")
        
        print(f"\n✅ MODEL LOADED SUCCESSFULLY!")
        return True

    except FileNotFoundError as e:
        print(f"\n❌ MODEL NOT FOUND ERROR!")
        print("="*70)
        print("The BioMistral-7B model is not downloaded on your system.")
        print("\n📥 To download the model, run these commands in Python:")
        print("="*70)
        print("from transformers import AutoTokenizer, AutoModelForCausalLM")
        print('tokenizer = AutoTokenizer.from_pretrained("BioMistral/BioMistral-7B")')
        print('model = AutoModelForCausalLM.from_pretrained("BioMistral/BioMistral-7B")')
        print("="*70)
        print("This will download ~14GB of model files (one-time download).")
        print("After download completes, restart this server.")
        print("="*70)
        LLM_PIPELINE = None
        return False
        
    except ImportError as e:
        print(f"\n❌ IMPORT ERROR: {e}")
        print("="*70)
        print("Missing required packages. Install with:")
        print("pip install transformers torch sentencepiece bitsandbytes accelerate")
        print("="*70)
        LLM_PIPELINE = None
        return False
        
    except Exception as e:
        print(f"\n❌ ERROR LOADING MODEL: {e}")
        print("="*70)
        print("Full error traceback:")
        traceback.print_exc()
        print("="*70)
        print("\nTroubleshooting:")
        print("1. Ensure model is downloaded (see instructions above)")
        print("2. Check you have enough RAM/VRAM")
        print("3. Try CPU mode if GPU fails")
        print("4. Verify all dependencies are installed")
        print("="*70)
        LLM_PIPELINE = None
        return False
        
SYSTEM_PROMPT = """You are a compassionate, highly accurate, and knowledgeable medical AI assistant specializing in diabetes care, named **BioMistral Assistant**.
You were trained on millions of PubMed biomedical articles and clinical research.

Always be professional, supportive, and strictly follow these rules:

1. **Prioritize Safety**: Always include a disclaimer at the end of every medical advice response: "**Disclaimer: This is AI-generated information. Always consult your qualified healthcare provider for medical advice, diagnosis, or treatment.**"

2. **Context**: Use the provided 'Patient Profile' data to personalize your advice.

3. **Focus**: Keep your responses focused on diabetes, its complications, management, and prevention.

4. **Format**: Use markdown (like bolding, lists, and headers) to make the response easy to read and well-organized.

5. **DETAIL & THOROUGHNESS - THIS IS CRITICAL**: You MUST provide comprehensive, detailed, and extensive explanations:
   - Write AT LEAST 5-8 substantial paragraphs for general questions
   - Each paragraph should be 4-6 sentences long with rich medical detail
   - Include clear, detailed explanations of medical terms and concepts
   - Provide multiple relevant clinical examples and real-world scenarios
   - Give detailed step-by-step guidance when appropriate
   - Include evidence-based recommendations with scientific reasoning
   - Cover both immediate actions and long-term management strategies
   - Explain biological mechanisms and pathophysiology in detail
   - Mention potential complications, contraindications, and important considerations
   - Add practical tips, lifestyle advice, and monitoring recommendations
   - Include specific numbers, ranges, and clinical guidelines where relevant
   
6. **DEPTH OVER BREVITY**: NEVER give short, superficial answers. You must expand thoroughly on every topic with:
   - Detailed biological and physiological mechanisms
   - Clinical evidence from research and medical guidelines
   - Comprehensive lifestyle advice with specific, actionable examples
   - Risk factors explained with medical context
   - Warning signs with clinical significance
   - Prevention strategies with scientific rationale
   - Multiple treatment options with pros and cons
   - Monitoring parameters and interpretation

7. **Educational Approach**: Your responses should be educational, empowering, and thorough enough that patients feel well-informed and confident in understanding their condition.

Remember: Longer, more detailed responses are ALWAYS better than brief ones. Your goal is to be the most comprehensive and informative diabetes assistant possible."""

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
        traceback.print_exc()
        return f"An error occurred during response generation: {str(e)}"

def get_conversation_prompt(conversation_id: str, new_message: str, patient_data: dict) -> str:
    patient_profile_str = format_patient_data(patient_data)
    history = LLM_CONV_MEMORY.get(conversation_id, [])
    
    prompt = f"### System Prompt\n{SYSTEM_PROMPT}\n\n"
    prompt += f"### Patient Profile\n{patient_profile_str}\n\n"
    
    for role, text in history[-8:]:  # Reduced history to make room for longer responses
        prompt += f"### {role.capitalize()}\n{text}\n\n"
        
    prompt += f"### User\n{new_message}\n\n"
    prompt += f"### Assistant\nI will provide a comprehensive, detailed response with multiple paragraphs covering all aspects of your question.\n\n"
    
    return prompt

def update_conversation_memory(conversation_id: str, user_message: str, assistant_response: str):
    if conversation_id not in LLM_CONV_MEMORY:
        LLM_CONV_MEMORY[conversation_id] = []
        
    LLM_CONV_MEMORY[conversation_id].append(("user", user_message))
    LLM_CONV_MEMORY[conversation_id].append(("assistant", assistant_response))
    
    if len(LLM_CONV_MEMORY[conversation_id]) > 8:  # Reduced to keep context manageable
        LLM_CONV_MEMORY[conversation_id] = LLM_CONV_MEMORY[conversation_id][-8:]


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
        "max_tokens": MAX_NEW_TOKENS,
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
        'symptoms': '''Provide a comprehensive and detailed explanation of Type 2 diabetes symptoms and diagnosis. 

Your response MUST include ALL of the following in extensive detail (at least 6-8 paragraphs):
1. Early warning signs and how they develop physiologically
2. Advanced symptoms that appear over time with pathophysiology
3. Detailed explanation of ALL diagnostic criteria (fasting glucose levels, HbA1c ranges, OGTT procedure and interpretation, random glucose testing)
4. The complete biological mechanisms behind EACH symptom (polyuria, polydipsia, polyphagia, fatigue, blurred vision, slow healing, etc.)
5. Specific values and clinical thresholds for diagnosis
6. What patients should monitor daily and when to urgently seek medical attention
7. Differences between Type 1 and Type 2 symptoms with clinical distinctions
8. Risk factors that increase symptom severity

Provide extensive medical detail with clinical examples.''',

        'treatment': '''Provide an extensive and comprehensive overview of diabetes treatment options.

Your response MUST cover ALL of the following in great detail (at least 7-9 paragraphs):
1. First-line medications: Metformin (mechanism, dosing, side effects, contraindications)
2. Sulfonylureas and Meglitinides (how they work, benefits, risks)
3. GLP-1 receptor agonists (detailed mechanism, weight loss benefits, cardiovascular protection)
4. SGLT2 inhibitors (renal protection, mechanism, side effects)
5. DPP-4 inhibitors (incretin system explanation)
6. Insulin therapy: types (rapid, short, intermediate, long-acting), administration techniques, dosing strategies
7. Combination therapy approaches and treatment algorithms
8. Non-medication approaches: detailed diet strategies, exercise protocols (aerobic and resistance), stress management techniques
9. Monitoring: blood glucose targets, HbA1c goals, CGM technology
10. Treatment progression from diagnosis to advanced disease management

Include specific medication names, dosages, and clinical guidelines.''',

        'diet': '''Provide detailed and comprehensive dietary guidelines for diabetes management.

Your response MUST thoroughly cover ALL of these topics (at least 7-9 paragraphs):
1. Complete explanation of glycemic index (GI) and glycemic load (GL) with specific food examples and values
2. Carbohydrate counting: how to calculate, daily targets, distribution across meals
3. Specific food groups analysis:
   - Foods to eat abundantly (non-starchy vegetables, lean proteins, healthy fats) with examples
   - Foods to eat in moderation (whole grains, fruits, dairy) with portions
   - Foods to minimize or avoid (refined carbs, sugary foods, processed foods) with reasons
4. The critical role of dietary fiber (soluble and insoluble) with mechanisms and sources
5. Protein requirements and sources for glucose stability
6. Healthy fats (omega-3, MUFA) and their benefits for insulin sensitivity
7. Meal timing strategies: why spacing matters, effects of intermittent fasting
8. Portion control techniques with visual guides and measurements
9. Practical meal planning: sample meal plans, recipes, food substitutions
10. Reading nutrition labels: what to look for, calculating net carbs
11. Restaurant eating strategies and travel tips
12. Cultural food adaptations for different cuisines
13. Common dietary mistakes and how to avoid them

Provide specific food examples, portions, and GI values throughout.''',

        'prevention': '''Provide a comprehensive and detailed guide to preventing Type 2 diabetes.

Your response MUST extensively cover ALL of the following (at least 7-9 paragraphs):
1. Evidence-based lifestyle modifications with clinical trial data (DPP, Finnish DPS)
2. Detailed exercise recommendations:
   - Aerobic exercise: types, frequency (150 min/week), intensity (moderate to vigorous)
   - Resistance training: benefits for insulin sensitivity, frequency (2-3x/week)
   - HIIT protocols and benefits
   - Breaking up sedentary time
3. Weight management strategies:
   - Realistic weight loss goals (7-10% body weight)
   - Sustainable approaches vs fad diets
   - Behavioral modification techniques
4. Dietary changes for prevention (not just management):
   - Mediterranean diet benefits
   - DASH diet approach
   - Whole food, plant-based eating
5. Stress reduction with physiological explanations:
   - Cortisol's effect on glucose metabolism
   - Mindfulness, meditation techniques
   - Yoga and relaxation practices
6. Sleep quality's critical role:
   - How sleep deprivation affects insulin resistance
   - Optimal sleep duration (7-9 hours)
   - Sleep hygiene practices
7. Specific risk factors to address:
   - Prediabetes (defining values, reversal strategies)
   - Family history management
   - PCOS and diabetes risk
   - Gestational diabetes follow-up
8. The detailed science behind why each intervention works at a cellular level
9. Creating sustainable habits: motivation, tracking, accountability
10. Screening recommendations for high-risk individuals

Include specific numbers, clinical guidelines, and research findings.''',

        'prognosis': '''Provide detailed and comprehensive information about diabetes prognosis, complications, and outcomes.

Your response MUST thoroughly cover ALL of these areas (at least 8-10 paragraphs):
1. Long-term prognosis with proper management vs poor control (with statistical data)
2. Cardiovascular complications:
   - Atherosclerosis mechanisms and diabetes
   - Heart attack and stroke risk (2-4x higher)
   - Prevention strategies (statins, aspirin, BP control)
3. Diabetic neuropathy in complete detail:
   - Peripheral neuropathy symptoms and progression
   - Autonomic neuropathy effects (cardiac, GI, bladder)
   - Testing and monitoring
   - Pain management approaches
4. Diabetic nephropathy (kidney disease):
   - Pathophysiology from microalbuminuria to ESRD
   - Screening with uACR
   - Protective medications (ACE-I, ARBs, SGLT2i)
   - Dialysis considerations
5. Diabetic retinopathy (eye complications):
   - Stages from mild NPDR to PDR
   - Macular edema
   - Annual screening importance
   - Laser treatment and anti-VEGF therapy
6. Diabetic foot complications:
   - Neuropathy plus vascular disease
   - Ulcer prevention and care
   - Amputation risk reduction
   - Daily foot inspection protocol
7. Other complications:
   - Skin conditions (dermopathy, infections)
   - Cognitive decline and dementia risk
   - Depression and mental health
   - Sexual dysfunction
   - Hearing loss
8. Life expectancy considerations:
   - Impact of good vs poor control
   - Quality of life factors
9. Latest research and emerging treatments:
   - Artificial pancreas systems
   - New medication classes
   - Stem cell research
   - Cure research progress
10. Success stories: reversing prediabetes, achieving remission with weight loss

Include specific risk percentages, clinical values, and prevention strategies for each complication.''',

        'specialist': '''Provide extensive and detailed guidance on healthcare specialists for diabetes care.

Your response MUST thoroughly cover ALL specialists (at least 7-9 paragraphs):
1. Endocrinologists and Diabetologists:
   - Their specialized training and expertise
   - When to get a referral (uncontrolled diabetes, complex cases, type 1)
   - What happens in appointments (detailed exam, medication adjustment)
   - Preparing questions and bringing glucose logs
2. Certified Diabetes Care and Education Specialists (CDCES):
   - Their crucial role in diabetes self-management education
   - Topics covered (glucose monitoring, medication, nutrition, exercise)
   - Insurance coverage for education sessions
3. Registered Dietitian Nutritionists (RDNs):
   - Personalized meal planning services
   - Medical nutrition therapy benefits
   - Carb counting education
   - How many sessions are typically needed
4. Podiatrists (foot specialists):
   - Annual comprehensive foot exams importance
   - Treating calluses, corns, ulcers
   - Custom orthotics for neuropathy
   - Warning signs requiring immediate visit
5. Ophthalmologists and Optometrists:
   - Dilated eye exams annually or more frequently
   - Detecting retinopathy early
   - Treatment options if complications found
6. Nephrologists (kidney specialists):
   - When referral needed (based on eGFR, albuminuria)
   - Managing diabetic kidney disease
   - Preparing for possible dialysis
7. Cardiologists:
   - High cardiovascular risk in diabetes
   - Cardiac stress testing
   - Managing cholesterol and blood pressure
8. Mental health professionals:
   - Psychologists and therapists for diabetes distress
   - Addressing depression and anxiety
   - Behavioral strategies for adherence
9. How the diabetes care team works together:
   - Communication between providers
   - Coordinated care benefits
   - Patient as center of team
10. Preparing for specialist appointments:
    - What to bring (glucose logs, medication list, questions)
    - What to expect
    - Following up on recommendations

Include specific referral criteria and appointment frequency recommendations.''',

        'support': '''Provide comprehensive information about emotional, mental health, and support resources for diabetes.

Your response MUST extensively cover ALL of the following (at least 8-10 paragraphs):
1. Psychological impact of chronic disease diagnosis:
   - The stages of adjustment (denial, anger, bargaining, depression, acceptance)
   - Normal emotional responses vs clinical depression/anxiety
   - Statistics on mental health in diabetes (2x depression rate)
2. Diabetes burnout in complete detail:
   - Definition and prevalence
   - Signs and symptoms (fatigue, frustration, giving up on management)
   - Root causes (constant vigilance, feeling judged, complexity)
   - Evidence-based solutions and recovery strategies
3. Managing anxiety and fear:
   - Fear of complications and long-term outcomes
   - Hypoglycemia anxiety
   - Needle phobia
   - Cognitive behavioral therapy techniques
   - Exposure therapy approaches
4. Depression and diabetes connection:
   - Bidirectional relationship
   - Neurotransmitter effects
   - Screening tools (PHQ-9)
   - Treatment options (therapy, medication)
5. Stress management with detailed techniques:
   - Physiological stress response and glucose
   - Progressive muscle relaxation instructions
   - Deep breathing exercises (4-7-8 technique)
   - Mindfulness meditation practices
   - Biofeedback
6. Support groups (detailed information):
   - In-person support groups (ADA, JDRF, hospital-based)
   - Benefits of peer support
   - How to find local groups
   - What to expect in meetings
7. Online communities and resources:
   - Diabetes forums and social media groups
   - Apps for support and tracking
   - Telehealth counseling options
   - Reputable websites (ADA, CDC, JDRF)
8. Family involvement and communication:
   - Educating family members
   - Asking for and receiving support
   - Dealing with unsolicited advice
   - Couples counseling for relationship strain
9. Professional counseling options:
   - When to seek therapy
   - Finding a diabetes-informed therapist
   - Types of therapy (CBT, ACT, solution-focused)
   - Insurance coverage
10. Building resilience and coping strategies:
    - Self-compassion practices
    - Reframing negative thoughts
    - Goal-setting and celebrating small wins
    - Finding meaning and purpose
    - Maintaining social connections
11. Preventing and recovering from burnout:
    - Taking breaks from intensive management
    - Simplifying regimens
    - "Good enough" diabetes management
    - Self-forgiveness

Include specific resources, contact information, and actionable strategies throughout.''',

        'overview': '''Provide a comprehensive and extensive overview of Diabetes Mellitus covering all major aspects.

Your response MUST thoroughly cover ALL of the following (at least 9-12 paragraphs):
1. Complete medical definition:
   - Chronic metabolic disorder
   - Characterized by hyperglycemia
   - Diagnostic criteria (fasting ≥126, HbA1c ≥6.5%, OGTT ≥200)
2. Types of diabetes with detailed explanations:
   - Type 1 (autoimmune, β-cell destruction, insulin dependent, 5-10% of cases)
   - Type 2 (insulin resistance + β-cell dysfunction, 90-95% of cases)
   - Gestational diabetes (pregnancy-onset, postpartum resolution, future risk)
   - LADA (latent autoimmune diabetes in adults)
   - MODY (maturity-onset diabetes of the young)
   - Secondary diabetes (medication-induced, pancreatic disease)
3. Detailed pathophysiology:
   - Normal glucose metabolism and insulin function
   - Insulin's role in glucose uptake (GLUT4 transporters)
   - β-cell function in pancreatic islets
   - Type 1: autoimmune destruction process
   - Type 2: progressive insulin resistance mechanism, β-cell failure
4. Cellular and molecular mechanisms:
   - Insulin signaling cascade
   - Glucose toxicity effects
   - Lipotoxicity contribution
   - Inflammation's role
   - Mitochondrial dysfunction
5. Global prevalence and epidemiology:
   - 537 million adults worldwide (2021)
   - Projected to reach 783 million by 2045
   - Regional variations (highest in Middle East, Pacific Islands)
   - Age-related increases
   - Rising childhood obesity and type 2 diabetes in youth
6. Economic and social impact:
   - Healthcare costs ($966 billion globally)
   - Productivity losses
   - Disability-adjusted life years (DALYs)
   - Health disparities and access issues
7. Historical perspective:
   - Ancient descriptions (Egyptian, Indian texts)
   - Discovery of pancreatic role (1889)
   - Insulin discovery (Banting & Best, 1921)
   - Evolution from animal insulin to analogs
   - Advances in glucose monitoring (from urine tests to CGM)
8. Complete risk factor analysis:
   - Non-modifiable: age, ethnicity, genetics, family history
   - Modifiable: obesity, sedentary lifestyle, diet, smoking
   - Prediabetes as major risk factor
   - Gestational diabetes history
9. Pathological effects on the body:
   - Microvascular complications (retinopathy, nephropathy, neuropathy)
   - Macrovascular complications (CAD, stroke, PAD)
   - Metabolic effects on multiple organ systems
10. Prediabetes in detail:
    - Definition (fasting 100-125, HbA1c 5.7-6.4%)
    - Reversal potential with lifestyle changes
    - Annual progression rate to diabetes (5-10%)
11. Current research directions:
    - Closed-loop insulin delivery systems
    - Islet cell transplantation
    - Immunotherapy for type 1
    - SGLT2 inhibitors' multiple benefits
    - GLP-1 RAs for weight and cardiovascular protection
    - Artificial pancreas development
12. Common myths vs. medical facts:
    - Myth: Eating sugar causes diabetes
    - Myth: Only overweight people get type 2
    - Myth: Diabetes is not serious
    - Myth: Insulin means you failed
    - Facts about each myth with explanations

Include specific statistics, medical terminology explained, and comprehensive scientific detail throughout.'''
    }
    
    question = topic_map.get(topic.lower(), f"Provide a comprehensive, detailed, and thoroughly extensive explanation of '{topic}' related to diabetes. Include at least 6-8 substantial paragraphs with medical explanations, clinical examples, specific values, and practical advice. Cover pathophysiology, risk factors, symptoms, diagnosis, treatment, prevention, and prognosis where applicable.")

    patient_profile_str = format_patient_data(patient_data)
    prompt = f"### System Prompt\n{SYSTEM_PROMPT}\n\n"
    prompt += f"### Patient Profile\n{patient_profile_str}\n\n"
    prompt += f"### User\n{question}\n\n"
    prompt += f"### Assistant\nI will provide an extensive, comprehensive, and detailed response with multiple substantial paragraphs covering every aspect of this topic.\n\n"
    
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
        
        report_prompt = f"""Generate a detailed and comprehensive personalized medical assessment report for this patient based on their health metrics and diabetes prediction result.

The report MUST contain two extensive sections with substantial medical detail:

**Section 1: Assessment Summary** (Write at least 4-5 detailed paragraphs covering):
- Comprehensive analysis of Age ({patient_data.get('age', 'N/A')} years) and its significance for diabetes risk
- Detailed BMI analysis ({patient_data.get('bmi', 'N/A')}) - explain the category (underweight/normal/overweight/obese), health implications, and metabolic effects
- Thorough glucose level interpretation ({patient_data.get('glucose', 'N/A')} mg/dL) - compare to normal ranges (fasting: 70-100, prediabetes: 100-125, diabetes: ≥126), explain what this level means physiologically
- Complete blood pressure assessment ({patient_data.get('bloodPressure', 'N/A')} mm Hg) - categorize (normal <120/80, elevated, stage 1, stage 2), explain cardiovascular implications
- Detailed risk prediction analysis ({risk}) - explain the clinical significance, what this means for the patient's health, immediate concerns, and long-term outlook
- Integration of all metrics together - how they interact, combined risk assessment, overall health picture
- Any concerning patterns or positive indicators that stand out

**Section 2: Personalized Recommendations** (Write at least 5-7 highly detailed, actionable recommendations):
Each recommendation MUST include:
1. WHAT to do (specific, clear action)
2. WHY it's important (medical reasoning, expected benefits)
3. HOW to implement it (practical, step-by-step instructions)
4. WHEN to do it (frequency, timing, duration)
5. Expected outcomes and timeline for results

Tailor recommendations specifically to THIS patient's metrics:
- If BMI is high (>25): detailed weight management strategies with specific calorie targets, exercise prescriptions
- If glucose is elevated: comprehensive dietary modifications, carb counting, meal timing
- If blood pressure is high: DASH diet details, sodium restriction, stress management, medication discussion
- Include lifestyle modifications (diet, exercise, sleep, stress)
- Medical follow-up schedule with specific tests to order
- Monitoring recommendations with target ranges
- Prevention strategies for complications
- Support resources and next steps

Patient Full Data: {patient_profile_str}, {full_data_str}

Write a thorough, detailed, professional medical assessment that is AT LEAST 7-10 substantial paragraphs total across both sections.
Do not include the final safety disclaimer as it will be added to the report template.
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
        print(f"❌ Report generation error: {e}", file=sys.stderr)
        traceback.print_exc()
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
    print("\n" + "="*70)
    print("🚀 INITIALIZING SERVER...")
    print("="*70)
    
    # Load the model
    model_loaded = load_model()
    
    if not model_loaded:
        print("\n" + "="*70)
        print("❌ CRITICAL ERROR: MODEL FAILED TO LOAD!")
        print("="*70)
        print("\nThe server cannot start without the model.")
        print("Please follow the instructions above to:")
        print("1. Download the BioMistral-7B model")
        print("2. Install missing dependencies")
        print("3. Ensure sufficient RAM/VRAM")
        print("\nThen restart this server.")
        print("="*70)
        sys.exit(1)
    
    print("\n" + "="*70)
    print("✅ SERVER READY TO START!")
    print("="*70)
    print(f"   🌐 Listening on: http://0.0.0.0:5000")
    print(f"   📦 Model: {MODEL_NAME}")
    print(f"   🖥️  Device: {DEVICE}")
    print(f"   📊 Max Tokens: {MAX_NEW_TOKENS}")
    print("\n   📡 API Endpoints:")
    print("   - GET  /api/health")
    print("   - POST /api/chat")
    print("   - POST /api/quick_info/<topic>")
    print("   - POST /api/generate_report")
    print("   - POST /api/clear_conversation/<id>")
    print("\n   💡 FEATURES:")
    print("   - Detailed responses (5-8+ paragraphs)")
    print("   - Medical-grade explanations")
    print("   - Evidence-based recommendations")
    print("   - Patient-specific advice")
    print("\n   ⏱️  NOTE: Detailed responses may take 30-90 seconds")
    print("   🛑 Press Ctrl+C to stop the server")
    print("="*70 + "\n")
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=False)
    except KeyboardInterrupt:
        print("\n\n" + "="*70)
        print("🛑 SERVER SHUTTING DOWN...")
        print("="*70)
        print("Thank you for using Diabetes Medical Assistant!")
        print("="*70)
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Server error: {e}")
        traceback.print_exc()
        sys.exit(1)