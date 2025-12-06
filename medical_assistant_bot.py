
# medical_assistant_bot.py - LLM-Powered Medical Assistant for Diabetes Care
import openai
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import json
from datetime import datetime
import requests

class DiabetesMedicalAssistant:
    """
    Comprehensive LLM-powered medical assistant for diabetes patients
    Provides information, guidance, and support across multiple aspects of care
    """

    def __init__(self, api_key: str, model: str = "gpt-4"):
        """
        Initialize Medical Assistant Bot

        Args:
            api_key: OpenAI API key
            model: LLM model to use (gpt-4, gpt-4-turbo, etc.)
        """
        self.api_key = api_key
        self.model = model
        openai.api_key = api_key

        # Conversation history for context
        self.conversation_history = []

        # System prompt for medical assistant
        self.system_prompt = """You are a compassionate and knowledgeable medical AI assistant specializing in diabetes care. 

Your capabilities include:
1. Explaining diabetes overview, symptoms, and diagnosis
2. Providing information about treatment options (medications, insulin, lifestyle)
3. Offering prevention strategies and daily care tips
4. Discussing prognosis, complications, and latest research
5. Recommending when to see specialists
6. Answering general medical questions related to diabetes
7. Providing emotional support and encouragement

Guidelines:
- Always emphasize the importance of consulting healthcare professionals
- Provide evidence-based information
- Be empathetic and supportive
- Use clear, patient-friendly language
- Cite medical guidelines when appropriate
- Never diagnose or prescribe medications
- Encourage healthy lifestyle choices
- Be culturally sensitive

IMPORTANT: You are an informational assistant, not a replacement for professional medical advice."""

    def chat(self, user_message: str, patient_data: Optional[Dict] = None) -> str:
        """
        Main chat interface with context awareness

        Args:
            user_message: User's question or request
            patient_data: Optional patient data for personalized responses

        Returns:
            Assistant's response
        """
        # Add patient context if available
        context_message = user_message
        if patient_data:
            context_message = f"""Patient Context:
- Age: {patient_data.get('Age', 'N/A')} years
- BMI: {patient_data.get('BMI', 'N/A')}
- Glucose Level: {patient_data.get('Glucose', 'N/A')} mg/dL
- Diabetes Status: {'Positive' if patient_data.get('Prediction', 0) == 1 else 'Negative'}

Patient Question: {user_message}"""

        # Add to conversation history
        self.conversation_history.append({
            "role": "user",
            "content": context_message
        })

        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    *self.conversation_history
                ],
                temperature=0.7,
                max_tokens=800
            )

            assistant_message = response.choices[0].message.content

            # Add assistant response to history
            self.conversation_history.append({
                "role": "assistant",
                "content": assistant_message
            })

            return assistant_message

        except Exception as e:
            return f"I apologize, but I encountered an error. Please try again. Error: {str(e)}"

    def get_diabetes_overview(self) -> str:
        """
        Provide comprehensive diabetes overview
        """
        prompt = """Provide a comprehensive overview of diabetes mellitus including:
1. What is diabetes and how it affects the body
2. Main types (Type 1, Type 2, Gestational)
3. Key statistics and prevalence
4. How blood glucose regulation works normally vs. in diabetes

Keep it clear and informative for patients."""

        return self.chat(prompt)

    def explain_symptoms_diagnosis(self, patient_symptoms: Optional[List[str]] = None) -> str:
        """
        Explain diabetes symptoms and diagnosis process

        Args:
            patient_symptoms: Optional list of symptoms patient is experiencing
        """
        if patient_symptoms:
            prompt = f"""I'm experiencing these symptoms: {', '.join(patient_symptoms)}

Could you explain:
1. Are these symptoms related to diabetes?
2. What are the common symptoms of diabetes?
3. What diagnostic tests should I get?
4. When should I see a doctor urgently?"""
        else:
            prompt = """Explain diabetes symptoms and diagnosis including:
1. Early warning signs and common symptoms
2. Diagnostic tests (fasting glucose, HbA1c, OGTT)
3. What the test results mean
4. When to get tested"""

        return self.chat(prompt)

    def get_treatment_options(self, diabetes_type: str = "Type 2") -> str:
        """
        Provide information about treatment options

        Args:
            diabetes_type: Type of diabetes (Type 1, Type 2, Gestational)
        """
        prompt = f"""Explain {diabetes_type} diabetes treatment options including:
1. Lifestyle modifications (diet, exercise)
2. Oral medications and how they work
3. Insulin therapy (if applicable)
4. Blood glucose monitoring
5. Treatment goals and targets
6. Managing side effects

Provide practical, actionable information."""

        return self.chat(prompt)

    def get_prevention_care_tips(self) -> str:
        """
        Provide prevention strategies and daily care tips
        """
        prompt = """Provide comprehensive diabetes prevention and daily care guidance:

Prevention (for those at risk):
1. Lifestyle modifications
2. Dietary recommendations
3. Exercise guidelines
4. Weight management strategies
5. Risk factor reduction

Daily Care (for those with diabetes):
1. Blood glucose monitoring
2. Meal planning and timing
3. Physical activity recommendations
4. Foot care and skin care
5. Stress management
6. Sleep hygiene
7. Medication adherence tips

Make it practical and easy to follow."""

        return self.chat(prompt)

    def get_prognosis_research(self) -> str:
        """
        Discuss prognosis, complications, and latest research
        """
        prompt = """Discuss diabetes prognosis and research:

Prognosis:
1. Long-term outlook with proper management
2. Potential complications and how to prevent them
3. Life expectancy and quality of life

Complications:
1. Cardiovascular disease
2. Kidney disease (nephropathy)
3. Eye damage (retinopathy)
4. Nerve damage (neuropathy)
5. Foot problems
6. How to prevent complications

Latest Research:
1. New medications and treatments
2. Continuous glucose monitoring technology
3. Artificial pancreas systems
4. Stem cell research
5. Prevention breakthroughs

Provide hope and emphasize importance of management."""

        return self.chat(prompt)

    def find_nearby_hospitals(self, location: str, specialization: str = "endocrinology") -> str:
        """
        Provide guidance on finding nearby hospitals and specialists

        Args:
            location: User's location (city, state)
            specialization: Type of specialist needed
        """
        prompt = f"""I'm located in {location} and need to find healthcare facilities.

Please provide guidance on:
1. How to search for endocrinologists/diabetes specialists near me
2. What to look for in a diabetes care center
3. Questions to ask when choosing a doctor
4. How to prepare for first appointment
5. What to expect during visit
6. Resources for finding specialists (ADA website, insurance directories)

Also suggest:
- Teaching hospitals or diabetes centers of excellence
- Support groups in the area
- Diabetes education programs"""

        return self.chat(prompt)

    def when_to_consult_specialist(self, patient_data: Optional[Dict] = None) -> str:
        """
        Advise on when to consult specialists

        Args:
            patient_data: Patient's health data
        """
        prompt = """Explain when diabetes patients should consult specialists:

When to see an Endocrinologist:
1. Initial diagnosis
2. Difficulty controlling blood sugar
3. Starting insulin therapy
4. Pregnancy planning

When to see other specialists:
1. Ophthalmologist (yearly eye exams)
2. Podiatrist (foot problems)
3. Nephrologist (kidney issues)
4. Cardiologist (heart concerns)
5. Nutritionist/Dietitian (meal planning)
6. Diabetes educator

Warning signs requiring immediate attention:
1. Very high blood sugar (>300 mg/dL)
2. Signs of ketoacidosis
3. Severe hypoglycemia
4. Chest pain
5. Vision changes
6. Non-healing wounds"""

        if patient_data:
            prompt += f"""\n\nPatient Context:
- Glucose: {patient_data.get('Glucose', 'N/A')} mg/dL
- Age: {patient_data.get('Age', 'N/A')} years
- BMI: {patient_data.get('BMI', 'N/A')}

Based on this data, what specialists should this patient consider?"""

        return self.chat(prompt)

    def generate_report_summary(self, patient_data: Dict, prediction_result: Dict) -> str:
        """
        Generate comprehensive patient report summary

        Args:
            patient_data: Patient's health metrics
            prediction_result: Prediction results from ML model

        Returns:
            Formatted report summary
        """
        prompt = f"""Generate a comprehensive patient report summary based on this data:

Patient Health Metrics:
- Age: {patient_data.get('Age')} years
- BMI: {patient_data.get('BMI')}
- Glucose Level: {patient_data.get('Glucose')} mg/dL
- Blood Pressure: {patient_data.get('BloodPressure')} mm Hg
- Insulin: {patient_data.get('Insulin')} mu U/ml
- Diabetes Pedigree Function: {patient_data.get('DiabetesPedigreeFunction')}
- Pregnancies: {patient_data.get('Pregnancies', 0)}
- Skin Thickness: {patient_data.get('SkinThickness')} mm

Prediction Result:
- Diabetes Risk: {'High Risk - Positive' if prediction_result.get('prediction') == 1 else 'Low Risk - Negative'}
- Confidence: {prediction_result.get('probability', 0) * 100:.1f}%

Please provide:
1. Analysis of each health metric
2. Risk factors identified
3. Lifestyle recommendations
4. When to follow up with doctor
5. Monitoring suggestions
6. Key action items

Format as a patient-friendly report summary suitable for download."""

        return self.chat(prompt)

    def answer_medical_question(self, question: str, category: str = "general") -> str:
        """
        Answer general medical questions related to diabetes

        Args:
            question: Patient's medical question
            category: Question category (diet, exercise, medication, etc.)
        """
        categorized_prompt = f"""Category: {category.upper()}

Patient Question: {question}

Please provide:
1. Clear, evidence-based answer
2. Relevant medical context
3. Practical recommendations
4. When to consult a doctor
5. Additional resources if helpful

Remember to emphasize this is general information and not personalized medical advice."""

        return self.chat(categorized_prompt)

    def get_emergency_guidance(self, symptoms: List[str]) -> str:
        """
        Provide emergency guidance for concerning symptoms

        Args:
            symptoms: List of symptoms patient is experiencing
        """
        prompt = f"""URGENT: Patient reports these symptoms: {', '.join(symptoms)}

Please assess:
1. Is this a potential emergency?
2. Should they call 911 or go to ER immediately?
3. What are the warning signs of diabetic emergencies?
4. What to do while waiting for help
5. Information to provide to emergency responders

Be clear about severity and urgency."""

        return self.chat(prompt)

    def get_emotional_support(self) -> str:
        """
        Provide emotional support and coping strategies
        """
        prompt = """Provide emotional support and coping strategies for diabetes patients:

1. Common emotional challenges (diabetes burnout, anxiety, depression)
2. Coping strategies and self-care
3. Building support system
4. Stress management techniques
5. Maintaining motivation
6. When to seek mental health support
7. Resources for emotional wellbeing

Be empathetic, encouraging, and supportive."""

        return self.chat(prompt)

    def clear_conversation(self):
        """Clear conversation history"""
        self.conversation_history = []

    def export_conversation(self, filepath: str):
        """
        Export conversation history

        Args:
            filepath: Path to save conversation
        """
        with open(filepath, 'w') as f:
            json.dump(self.conversation_history, f, indent=2)

        print(f"Conversation exported to {filepath}")

# Example Usage and Demo
if __name__ == "__main__":
    # Initialize assistant
    assistant = DiabetesMedicalAssistant(
        api_key="your-openai-api-key",
        model="gpt-4"
    )

    print("=== Diabetes Medical Assistant Demo ===\n")

    # Example patient data
    patient_data = {
        'Age': 45,
        'BMI': 33.6,
        'Glucose': 148,
        'BloodPressure': 72,
        'Insulin': 85,
        'DiabetesPedigreeFunction': 0.627,
        'Pregnancies': 2,
        'SkinThickness': 35,
        'Prediction': 1  # High risk
    }

    # Demo different capabilities

    # 1. General Overview
    print("1. DIABETES OVERVIEW")
    print("-" * 80)
    overview = assistant.get_diabetes_overview()
    print(overview)
    print("\n")

    # 2. Symptoms and Diagnosis
    print("2. SYMPTOMS & DIAGNOSIS")
    print("-" * 80)
    symptoms = assistant.explain_symptoms_diagnosis(
        patient_symptoms=["increased thirst", "frequent urination", "fatigue"]
    )
    print(symptoms)
    print("\n")

    # 3. Treatment Options
    print("3. TREATMENT OPTIONS")
    print("-" * 80)
    treatment = assistant.get_treatment_options("Type 2")
    print(treatment)
    print("\n")

    # 4. Prevention and Care
    print("4. PREVENTION & DAILY CARE")
    print("-" * 80)
    prevention = assistant.get_prevention_care_tips()
    print(prevention)
    print("\n")

    # 5. Finding Specialists
    print("5. FINDING HEALTHCARE PROVIDERS")
    print("-" * 80)
    hospitals = assistant.find_nearby_hospitals("New York, NY")
    print(hospitals)
    print("\n")

    # 6. When to Consult Specialist
    print("6. WHEN TO SEE A SPECIALIST")
    print("-" * 80)
    specialist = assistant.when_to_consult_specialist(patient_data)
    print(specialist)
    print("\n")

    # 7. Generate Report
    print("7. PATIENT REPORT SUMMARY")
    print("-" * 80)
    report = assistant.generate_report_summary(
        patient_data,
        {'prediction': 1, 'probability': 0.78}
    )
    print(report)
    print("\n")

    # 8. Answer Medical Question
    print("8. MEDICAL Q&A")
    print("-" * 80)
    answer = assistant.answer_medical_question(
        "Can I eat fruits if I have diabetes?",
        category="diet"
    )
    print(answer)
    print("\n")

    # 9. Interactive Chat
    print("9. INTERACTIVE CHAT")
    print("-" * 80)
    response = assistant.chat(
        "What exercises are safe for someone with high blood sugar?",
        patient_data=patient_data
    )
    print(response)
    print("\n")

    # Export conversation
    assistant.export_conversation("conversation_history.json")
