import pickle
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load pre-trained model
model_svc = pickle.load(open('model_svc.pkl', 'rb'))

# Load the processed data for dropdown options
df = pd.read_csv('processed_data.csv')

# Extract unique values for each feature (excluding specific columns)
dropdown_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin','BMI', 'DiabetesPedigreeFunction', 'Age']
dropdown_values = {col: df[col].unique() for col in dropdown_columns}

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Extract selected values from the form, including the missing features
        form_data = {col: request.form[col] for col in dropdown_columns}
        
        #my data set has no missing values so I will set them to zero

        # Collect the values from the form and create an input for prediction
        input_data = [
            int(form_data['Pregnancies']),
            int(form_data['Glucose']),
            int(form_data['BloodPressure']),
            int(form_data['SkinThickness']),
            int(form_data['Insulin']),
            float(form_data['BMI']),
            float(form_data['DiabetesPedigreeFunction']),
            int(form_data['Age'])
        ]
        
        # Predict using the model
        prediction = model_svc.predict([input_data])
        predicted_price = prediction[0]

        return render_template('index.html', dropdown_values=dropdown_values, predicted_price=predicted_price)
    
    return render_template('index.html', dropdown_values=dropdown_values, predicted_price=None)

if __name__ == '__main__':
    app.run(debug=True)