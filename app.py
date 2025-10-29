# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os
from typing import Tuple # Added for clarity in function definitions

app = Flask(__name__)
CORS(app) 

# --- Configuration ---
MODEL_DIR = 'model'
MODEL_FILE = os.path.join(MODEL_DIR, 'trained_model.pkl')
SYMPTOM_LIST_FILE = os.path.join(MODEL_DIR, 'symptom_columns.txt')
TARGET_ENCODER_FILE = os.path.join(MODEL_DIR, 'disease_encoder.pkl')

MODEL = None
SYMPTOM_COLUMNS = []
DISEASE_ENCODER = None

def load_model_artifacts():
    global MODEL, SYMPTOM_COLUMNS, DISEASE_ENCODER
    try:
        MODEL = joblib.load(MODEL_FILE)
        with open(SYMPTOM_LIST_FILE, 'r') as f:
            SYMPTOM_COLUMNS = [line.strip() for line in f]
        DISEASE_ENCODER = joblib.load(TARGET_ENCODER_FILE)
        print(f"✅ Backend ready. Model loaded with {len(SYMPTOM_COLUMNS)} features.")
        return True
    
    except FileNotFoundError:
        print("❌ Model files not found. Please run 'python model_trainer.py' first.")
        return False
    except Exception as e:
        print(f"❌ Error loading model artifacts: {e}")
        return False

load_model_artifacts()

# ##############################################################################
# # ---------- ADVANCED URGENCY CONFIG & HELPER FUNCTIONS ----------
# ##############################################################################

# explicit manual overrides (most conservative: life/organ-threatening)
MANUAL_VERY_URGENT = {
    # immediate life/organ threats
    "heart attack", "myocardial infarction", "cardiac arrest", "pulmonary embolism",
    "sepsis", "septicemia", "meningitis", "encephalitis", "intracranial hemorrhage", "subarachnoid hemorrhage",
    "intracerebral hemorrhage", "epidural hemorrhage", "subdural hemorrhage",
    "aortic dissection", "abdominal aortic aneurysm", "cardiac tamponade",
    "testicular torsion", "ovarian torsion", "ectopic pregnancy", "placental abruption",
    "acute pancreatitis", "appendicitis", "peritonitis", "acute respiratory distress syndrome",
    "acute kidney injury", "diabetic ketoacidosis", "tension pneumothorax", "pneumothorax",
    "acute limb ischemia", "traumatic spinal cord injury", "spinal cord injury",
    "airway obstruction", "anaphylaxis", "acute severe asthma", "status epilepticus",
    "drowning", "carbon monoxide poisoning", "ethylene glycol poisoning", "organophosphate poisoning",
    # major bleeding / hemorrhage
    "gastrointestinal hemorrhage", "massive hemoptysis", "hemorrhagic shock",
    # major infections in critical sites
    "necrotizing fasciitis", "endocarditis", "intracranial abscess"
    # Note: Removed "(if with visual compromise)" as string matching is simpler
    # obstetric emergencies
    "eclampsia", "severe preeclampsia", "severe postpartum hemorrhage"
}

# manual fairly-urgent (should be seen soon by clinician)
MANUAL_FAIRLY_URGENT = {
    "cancer", "malignancy", "metastatic cancer", "brain cancer", "lung cancer",
    "breast cancer", "colon cancer", "ovarian cancer", "endometrial cancer",
    "kidney cancer", "leukemia", "lymphoma", "testicular cancer", "pancreatic cancer",
    "acute appendicitis", "acute cholecystitis", "ascending cholangitis",
    "pulmonary embolism (subacute)", "deep vein thrombosis", "acute bacterial pneumonia",
    "pyelonephritis", "myocarditis", "pericarditis", "acute severe infections not yet septic"
}

# labels to return
LABELS = {
    "very_urgent": {
        "display": "🚨 Emergency — Seek Immediate Care",
        "icon": "🚨",
        "color": "red"
    },
    "fairly_urgent": {
        "display": "⚠️ Consult Doctor Soon",
        "icon": "⚠️",
        "color": "orange"
    },
    "not_urgent": {
        "display": "✅ Self-Care / Routine Care",
        "icon": "✅",
        "color": "green"
    }
}

# heuristics
CRITICAL_AREA_KEYWORDS = {"head", "neck", "chest", "abdomen", "spine", "spinal", "brain"}
MENTAL_HEALTH_URGENT = {"psychosis", "suicidal", "suicidality", "homicidal", "violent", "danger to self", "danger to others"}
POISONING_KEYWORDS = {"poisoning", "overdose", "carbon monoxide", "ethylene glycol", "anticonvulsants", "opioids", "antidepressants", "antihypertensives"}
INFECTION_KEYWORDS = {"sepsis", "necrotizing", "abscess", "cellulitis", "empyema", "orbital cellulitis", "intracranial abscess", "ascending cholangitis"}
SURGICAL_ACUTE_KEYWORDS = {"torsion", "ectopic", "appendicitis", "perforation", "obstruction", "ischemia", "volvulus", "intussusception"}
BLEEDING_KEYWORDS = {"hemorrhage", "hemorrhagic", "bleeding", "hematoma", "hemoptysis", "gastrointestinal hemorrhage", "rectal bleeding"}

def make_result(token: str, reason: str) -> dict:
    label = LABELS[token]
    return {
        "triage_level": label["display"],
        "triage_token": token,
        "triage_icon": label["icon"],
        "triage_color": label["color"],
        "urgency_reason": reason
    }

def classify_disease_urgency(predicted_disease: str, symptoms_present: list) -> dict:
    """
    Classifies the predicted disease into an urgency level based on manual overrides and heuristics.
    """
    name = (predicted_disease or "").strip().lower()

    # 1) explicit manual VERY URGENT check
    for key in MANUAL_VERY_URGENT:
        if key in name:
            return make_result("very_urgent", f"High-risk condition matched: '{key.title()}'")

    # 2) explicit manual FAIRLY URGENT check (cancers, serious chronic disease)
    for key in MANUAL_FAIRLY_URGENT:
        if key in name:
            return make_result("fairly_urgent", f"Condition typically requires prompt specialist evaluation: '{key.title()}'")

    # 3) Poisoning / overdose / intoxication
    for pk in POISONING_KEYWORDS:
        if pk in name:
            return make_result("very_urgent", "Possible poisoning/overdose — requires urgent assessment")

    # 4) bleeding / hemorrhage phrases
    for bk in BLEEDING_KEYWORDS:
        if bk in name:
            return make_result("very_urgent", "Active bleeding / hemorrhage risk")

    # 5) surgical acute keywords (torsion/obstruction/ischemia)
    for sk in SURGICAL_ACUTE_KEYWORDS:
        if sk in name:
            return make_result("very_urgent", "Acute surgical condition — urgent evaluation advised")

    # 6) major infections in critical sites
    for ik in INFECTION_KEYWORDS:
        if ik in name:
            return make_result("very_urgent", "Serious infection — may need urgent care/IV antibiotics")

    # 7) stroke / heart synonyms
    if any(x in name for x in ("stroke", "transient ischemic attack", "brain ischemia", "cva")):
        return make_result("very_urgent", "Neurological emergency — treat as stroke until proven otherwise")
    if any(x in name for x in ("heart attack", "myocardial infarction", "acute coronary", "cardiac arrest", "angina unstable")):
        return make_result("very_urgent", "Cardiac emergency")

    # 8) trauma heuristic based on Q1=B: only critical area trauma = very urgent
    if "fracture" in name or "open wound" in name or "injury" in name or "contusion" in name:
        if any(area in name for area in CRITICAL_AREA_KEYWORDS):
            return make_result("very_urgent", "Trauma involving critical area — urgent evaluation")
        else:
            return make_result("fairly_urgent", "Trauma likely requiring prompt outpatient/orthopedic review")

    # 9) mental health per Q2=C
    if any(m in name for m in MENTAL_HEALTH_URGENT):
        return make_result("very_urgent", "Acute mental health crisis (psychosis/suicidality) — urgent")
    if any(x in name for x in ("suicide", "self harm", "violent")):
        return make_result("very_urgent", "Safety risk — urgent")

    # 10) acute organ dysfunction keywords escalate
    if any(x in name for x in ("acute kidney", "acute respiratory", "acute liver", "acute liver failure", "acute heart", "acute failure", "acute respiratory distress")):
        return make_result("very_urgent", "Acute organ dysfunction — urgent care")

    # 11) common-sense cancer rule: ANY 'cancer' in name -> fairly urgent (unless metastasis or sepsis => caught above)
    if "cancer" in name or "carcinoma" in name or "malign" in name:
        return make_result("fairly_urgent", "Possible malignancy — prompt specialist referral recommended")

    # 12) infections generally -> fairly urgent if bacterial/organ-involved (pyelonephritis, pneumonia), else not urgent
    if any(x in name for x in ("pneumonia", "pyelonephritis", "cellulitis", "abscess", "mastoiditis", "orbital cellulitis", "empyema", "endophthalmitis")):
        return make_result("fairly_urgent", "Infection often requiring medical therapy soon")

    # 13) chronic disease baseline => fairly urgent (per Q3=C)
    chronic_indicators = ("diabetes", "hypertension", "heart failure", "copd", "chronic kidney", "chronic obstructive", "coronary", "ischaemic", "ischemic")
    if any(x in name for x in chronic_indicators):
        return make_result("fairly_urgent", "Chronic condition — regular medical care needed; acute flares escalate")

    # 14) ENT/derm/ophth common mild problems => not urgent
    mild_indicators = ("acne", "allergy", "conjunctivitis", "cold", "common cold", "dandruff", "seborrheic", "actinic", "actinic keratosis", "wart", "viral warts", "pinguecula")
    if any(x in name for x in mild_indicators):
        return make_result("not_urgent", "Typically managed in primary care / self-care")

    # 15) default fallback (conservative): not urgent (If it passed all urgent checks, it's safer to default to routine care)
    return make_result("not_urgent", "No specific urgent indicators found; routine medical review advised.")
    
# ##############################################################################
# # ---------- END URGENCY HELPER FUNCTIONS ----------
# ##############################################################################


# --- API Route ---
@app.route('/api/check_symptoms', methods=['POST'])
def check_symptoms():
    if not MODEL:
        return jsonify({"error": "Model not ready."}), 503

    try:
        # Expected input: {"symptoms": ["fatigue", "headache", "high_fever"]}
        data = request.json
        # Normalize incoming symptom names to match training data format
        # IMPORTANT: Symptom keys MUST be stored as snake_case in symptoms_present list for the urgency checker to work if needed.
        symptoms_present = [s.strip().lower().replace(' ', '_') for s in data.get('symptoms', [])]
        
        # 1. Create the input array (Feature Vector: 0s and 1s)
        input_vector = np.zeros(len(SYMPTOM_COLUMNS))
        
        # Set 1 for the symptoms reported by the user
        for symptom in symptoms_present:
            if symptom in SYMPTOM_COLUMNS:
                index = SYMPTOM_COLUMNS.index(symptom)
                input_vector[index] = 1

        input_df = pd.DataFrame([input_vector], columns=SYMPTOM_COLUMNS)

        # 2. Make Prediction & Decode
        prediction_encoded = MODEL.predict(input_df)[0]
        predicted_disease = DISEASE_ENCODER.inverse_transform([prediction_encoded])[0]
        
        # 3. Apply the NEW, robust Triage Logic
        # The predicted disease must be lowercased and spaces replaced for effective key checking
        triage_result = classify_disease_urgency(
            predicted_disease.lower().replace(' ', '_'), 
            symptoms_present
        )
        
        # 4. Return the result, including the rich triage data
        return jsonify({
            "predicted_disease": predicted_disease.title().replace('_', ' '),
            "triage_level": triage_result["triage_level"], # e.g., 🚨 Emergency — Seek Immediate Care
            "triage_token": triage_result["triage_token"], # e.g., very_urgent (for Angular CSS class)
            "triage_icon": triage_result["triage_icon"],   # e.g., 🚨
            "triage_color": triage_result["triage_color"], # e.g., red
            "urgency_reason": triage_result["urgency_reason"],
            "symptom_count": len(symptoms_present)
        })

    except Exception as e:
        app.logger.error(f"Prediction error: {e}", exc_info=True)
        return jsonify({"error": "An internal server error occurred during prediction."}), 500
    
    
@app.route('/api/health', methods=['GET'])
def health_check():
    # Check if the model has been loaded successfully
    status = "OK" if MODEL else "ERROR (Model Not Loaded)"
    return jsonify({
        "status": status, 
        "message": "Symptom Checker API is running!",
        "feature_count": len(SYMPTOM_COLUMNS)
    })

if __name__ == '__main__':
    print("\nStarting Flask Development Server...")
    app.run(debug=True, port=5000)