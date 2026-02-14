import os
import sys

# Ensure the script directory is at the top of the path
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# Import local recommender
from utils import recommender

def test_prediction():
    try:
        symptoms = ['itching', 'skin_rash', 'fatigue']
        print(f"Testing symptoms: {symptoms}")
        predicted_disease = recommender.get_predicted_value(symptoms)
        print(f"Predicted Disease: {predicted_disease}")
        
        desc, precautions, medications, rec_diet, workout = recommender.helper(predicted_disease)
        print(f"Description: {desc[:100]}...")
        print(f"Precautions: {precautions}")
        print(f"Medications: {medications}")
        print(f"Diet: {rec_diet}")
        print(f"Workout: {workout}")
        
        print("\nTest passed successfully!")
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_prediction()
