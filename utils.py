import pandas as pd
import pickle
import numpy as np
import os
import ast

class MedicineRecommender:
    def __init__(self):
        # Determine the base path (absolute path to the directory containing this file)
        self.base_path = os.path.dirname(os.path.abspath(__file__))
        
        # Load datasets
        self.sym_des = pd.read_csv(os.path.join(self.base_path, "datasets/symtoms_df.csv"))
        self.precautions = pd.read_csv(os.path.join(self.base_path, "datasets/precautions_df.csv"))
        self.workout = pd.read_csv(os.path.join(self.base_path, "datasets/workout_df.csv"))
        self.description = pd.read_csv(os.path.join(self.base_path, "datasets/description.csv"))
        self.medications = pd.read_csv(os.path.join(self.base_path, "datasets/medications.csv"))
        self.diets = pd.read_csv(os.path.join(self.base_path, "datasets/diets.csv"))

        # Load model
        self.svc = pickle.load(open(os.path.join(self.base_path, 'models/svc.pkl'), 'rb'))

        # Load Training data for symptoms and disease mapping
        training_df = pd.read_csv(os.path.join(self.base_path, "datasets/Training.csv"))
        severity_df = pd.read_csv(os.path.join(self.base_path, "datasets/Symptom-severity.csv"))
        
        # Build severity mapping
        # Normalize function to handle inconsistencies like 'foul_smell_of urine' vs 'foul_smell_ofurine'
        def normalize(s):
            return str(s).replace(' ', '').replace('_', '').lower().strip()

        severity_map = {normalize(row['Symptom']): row['weight'] for _, row in severity_df.iterrows()}
        
        # Symptoms are columns except the last one ('prognosis')
        cols = [col.strip() for col in training_df.columns[:-1]]
        
        # Build enriched symptoms list
        self.enriched_symptoms = []
        for col in cols:
            norm_col = normalize(col)
            # pandas renames duplicate columns with .1, .2 etc (like fluid_overload.1)
            # we should map these back to the base symptom for severity
            base_norm_col = norm_col.split('.')[0] 
            
            weight = severity_map.get(base_norm_col, 1) # default to 1 if not found
            self.enriched_symptoms.append({
                'name': col,
                'weight': int(weight)
            })

        self.symptoms_dict = {s['name']: i for i, s in enumerate(self.enriched_symptoms)}
        
        # Diseases mapping (prognosis labels sorted alphabetically map to indices 0-40)
        prognoses = [p.strip() for p in sorted(training_df['prognosis'].unique())]
        self.diseases_list = {i: disease for i, disease in enumerate(prognoses)}

    def get_predicted_value(self, patient_symptoms):
        input_vector = np.zeros(len(self.symptoms_dict))
        for item in patient_symptoms:
            if item in self.symptoms_dict:
                input_vector[self.symptoms_dict[item]] = 1
        return self.diseases_list[self.svc.predict([input_vector])[0]]

    def get_all_symptoms(self):
        """Returns enriched symptom data including weight and common definitions."""
        return self.enriched_symptoms

    def helper(self, dis):
        # Description
        desc = self.description[self.description['Disease'] == dis]['Description']
        desc = " ".join([w for w in desc]) if not desc.empty else "No description available."

        # Precautions
        pre = self.precautions[self.precautions['Disease'] == dis][['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']]
        pre = [col for col in pre.values] if not pre.empty else [[]]

        # Medications (Stored as string representation of list in CSV)
        med_row = self.medications[self.medications['Disease'] == dis]['Medication']
        if not med_row.empty:
            try:
                # Use literal_eval to safely parse the string "['a', 'b']" into a list
                medications = ast.literal_eval(med_row.values[0])
            except (ValueError, SyntaxError):
                medications = [med_row.values[0]]
        else:
            medications = []

        # Diet (Stored as string representation of list in CSV)
        diet_row = self.diets[self.diets['Disease'] == dis]['Diet']
        if not diet_row.empty:
            try:
                # Use literal_eval to safely parse the string "['a', 'b']" into a list
                diets = ast.literal_eval(diet_row.values[0])
            except (ValueError, SyntaxError):
                diets = [diet_row.values[0]]
        else:
            diets = []

        # Workout
        wrkout = self.workout[self.workout['disease'] == dis]['workout']
        wrkout = wrkout.tolist() if not wrkout.empty else []
        
        return desc, pre, medications, diets, wrkout

# Singleton instance
recommender = MedicineRecommender()
