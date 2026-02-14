from flask import Flask, request, render_template, jsonify
from utils import recommender 

# flask app
app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")

@app.route('/api/symptoms')
def get_symptoms():
    print("API: get_symptoms called")
    return jsonify(recommender.get_all_symptoms())

@app.route('/predict', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        # Handle both multi-select list and comma-separated string
        symptoms_raw = request.form.getlist('symptoms')
        if not symptoms_raw or (len(symptoms_raw) == 1 and ',' in symptoms_raw[0]):
            # If it's a single string with commas (legacy support)
            raw_val = request.form.get('symptoms', '')
            user_symptoms = [s.strip() for s in raw_val.split(',')]
        else:
            user_symptoms = symptoms_raw

        # Clean symptoms
        user_symptoms = [s.strip("[]' ") for s in user_symptoms if s.strip()]
        
        if not user_symptoms or user_symptoms[0] == "Symptoms":
            message = "Please select at least one symptom for analysis."
            return render_template('index.html', message=message)
        else:
            try:
                predicted_disease = recommender.get_predicted_value(user_symptoms)
                dis_des, precautions, medications, rec_diet, workout = recommender.helper(predicted_disease)
                
                # Flatten precautions if it's a list containing a list/array
                my_precautions = []
                if isinstance(precautions, list) and len(precautions) > 0:
                    first_item = precautions[0]
                    if hasattr(first_item, '__iter__') and not isinstance(first_item, (str, bytes)):
                        for p in first_item:
                            my_precautions.append(p)
                    else:
                        my_precautions.append(first_item)

                return render_template('index.html', 
                                       predicted_disease=predicted_disease, 
                                       dis_des=dis_des,
                                       my_precautions=my_precautions, 
                                       medications=medications, 
                                       my_diet=rec_diet,
                                       workout=workout,
                                       symptoms=user_symptoms)
            except Exception as e:
                print(f"Prediction error: {e}")
                return render_template('index.html', message="Could not predict disease. Please check symptom spelling.")

    return render_template('index.html')

@app.route('/about')
def about():
    return render_template("about.html")

@app.route('/contact')
def contact():
    return render_template("contact.html")

@app.route('/developer')
def developer():
    return render_template("developer.html")

@app.route('/blog')
def blog():
    return render_template("blog.html")

if __name__ == '__main__':
    app.run(debug=True)