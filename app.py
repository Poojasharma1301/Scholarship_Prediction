from flask import Flask, render_template, request
import joblib
import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import RandomOverSampler

app = Flask(__name__)

with open('model_new.pkl', 'rb') as f:
    loaded_model = pickle.load(f)
with open('scalar_new.pkl', 'rb') as f:
    loaded_scaler = pickle.load(f)

def preprocess_input(input_dict):

    myList = []
    x = input_dict
    required_list = ['GPA', '10th Percentage', '12th Percentage', 'Family Income', 'Extracurricular Activities_high', 'Extracurricular Activities_low', 'Extracurricular Activities_medium', 'Essay Quality_excellent', 'Essay Quality_fair', 'Essay Quality_good', 'Essay Quality_poor', 'Letters of Recommendation_moderate', 'Letters of Recommendation_strong', 'Letters of Recommendation_weak', 'Financial Need_high', 'Financial Need_low', 'Financial Need_medium', 'Major_Arts', 'Major_Business', 'Major_Engineering', 'Major_Medicine', 'Major_Science', 'State of Residence_Delhi', 'State of Residence_Karnataka', 'State of Residence_Kerala', 'State of Residence_Maharashtra', 'State of Residence_Tamil Nadu', 'State of Residence_Uttar Pradesh', 'Leadership Experience_no', 'Leadership Experience_yes', 'Volunteer Work_no', 'Volunteer Work_yes', 'Work Experience_no', 'Work Experience_yes', 'Family Background_high', 'Family Background_low', 'Family Background_medium']
    for cols in required_list:
      if cols=='GPA':
        myList.append(x['GPA'])
      elif cols=='10th Percentage':
        myList.append(x['10th Percentage'])
      elif cols=='12th Percentage':
        myList.append(x['12th Percentage'])
      elif cols=='Family Income':
        myList.append(x['Family Income'])
      elif cols.split("_")[0] in x:

        if cols.split("_")[1]==x[cols.split("_")[0]]:
          myList.append(True)
        else:
          myList.append(False)

    with open('scaler_tensorflow.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    input_df_scaled = scaler.transform([myList])
    
    return input_df_scaled

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get user input from the form
    student_data = request.form.to_dict()
    
    #print(student_data)
    print(student_data.values())
    
    model = tf.keras.models.load_model('my_model.h5')
    
    input_data_scaled = preprocess_input(student_data)
    predictions = model.predict(input_data_scaled)
    predicted_class = np.argmax(predictions, axis=1)[0]
    
    with open('label_encoder_tensorflow.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    
    #predicted_class_label = ""
    predicted_class_label = label_encoder.inverse_transform([predicted_class])[0]
    print(predicted_class_label)

    return render_template('index.html', prediction=predicted_class_label)
    #return render_template('index.html')
if __name__ == '__main__':
    app.run(debug=True)













"""


x = '''6,7.734948498,66.28719017,93.40837349,medium,excellent,weak,high,Arts,Tamil Nadu,yes,no,no,low,93058.20144,"Aayog-Matric Scholarship Scheme- Up to 60,000 per annum"
8,9.043406364,62.54556797,86.34573652,low,good,strong,medium,Medicine,Uttar Pradesh,no,yes,no,high,76274.96113,"Dr. Ambedkar Scholarship - 75,000 per annum"
15,3.36623298,68.52477199,89.10933649,low,excellent,strong,high,Arts,Uttar Pradesh,no,yes,yes,high,101936.3608,"Tata-Matric Scholarship for Minorities - 50,000 per annum"
16,9.844423926,75.26261781,60.15138308,medium,excellent,weak,medium,Engineering,Karnataka,yes,yes,no,high,70998.91282,"Kishore Vaigyanik Protsahan Yojana (KVPY) Fellowship - 5,000 to 7,000 per month"
17,7.647208043,82.16968558,99.02664917,medium,fair,moderate,medium,Engineering,Delhi,yes,no,no,low,195847.4495,"Swami Vivekananda Merit-cum-Means Scholarship - Up to 12,000 per annum"
19,8.47483819,73.14819174,92.19243768,low,poor,weak,low,Engineering,Maharashtra,yes,yes,no,high,71523.6068,"AICTE Pragati Scholarship - 50,000 per annum"
26,9.775134889,61.61229735,86.4842737,low,poor,moderate,medium,Engineering,Kerala,yes,yes,yes,low,85643.59202,"Santoor Scholarship - 24,000 per annum"
30,9.288991465,76.71859042,98.13238105,medium,poor,weak,low,Science,Kerala,yes,yes,yes,medium,29306.60643,"Santoor Scholarship - 24,000 per annum"
33,8.23049622,88.27468214,68.65768023,low,excellent,weak,medium,Arts,Karnataka,yes,yes,no,high,105443.6239,"Fair and Lovely Scholarship - Up to 50,000"
36,8.010973057,78.36436451,98.79180182,medium,excellent,weak,low,Medicine,Maharashtra,no,no,yes,medium,52500.71318,"Post-Graduate Indira Gandhi Scholarship - 36,200 per annum"
38,6.062004217,86.57883994,73.0265436,high,excellent,strong,medium,Engineering,Karnataka,yes,yes,yes,high,127739.5493,"Tata-Matric Scholarship for Minorities - 50,000 per annum"
39,9.61391791,77.39416566,91.18283522,high,excellent,moderate,medium,Engineering,Karnataka,no,no,no,low,132155.6125,"Goonj Scholarship - 45,000 per annum"
41,9.89087185,93.68927409,67.0286682,medium,good,moderate,low,Engineering,Karnataka,yes,yes,yes,high,158513.6515,"Fair and Lovely Scholarship - Up to 50,000"
42,6.49375528,69.64121541,76.01862744,low,excellent,strong,medium,Arts,Tamil Nadu,yes,yes,yes,low,81520.03412,"Tata-Matric Scholarship for Minorities - 50,000 per annum"
49,8.495770982,83.50570931,89.40427158,high,excellent,weak,low,Business,Uttar Pradesh,no,yes,no,high,92097.67699,"Goonj Scholarship - 45,000 per annum"
50,9.155436097,86.31917749,88.17818588,high,good,moderate,high,Business,Maharashtra,no,yes,no,high,97837.13457,"Kishore Vaigyanik Protsahan Yojana (KVPY) Fellowship - 5,000 to 7,000 per month"
54,9.968794568,77.40842321,94.10576763,high,good,strong,high,Engineering,Tamil Nadu,yes,yes,no,low,153657.887,"Reliance  Scholarship - Up to 50,000 per annum"
60,8.174201371,64.4217582,75.25234167,medium,poor,strong,high,Engineering,Karnataka,no,no,no,medium,177867.3092,"Fair and Lovely Scholarship - Up to 50,000"
61,9.789627861,98.81051107,98.63414664,high,good,strong,high,Engineering,Tamil Nadu,no,no,no,high,162369.6414,"Reliance  Scholarship - Up to 50,000 per annum"
65,4.658321842,82.47724749,69.29747632,medium,excellent,strong,medium,Engineering,Delhi,yes,no,no,medium,84212.40375,"Tata-Matric Scholarship for Minorities - 50,000 per annum"'''

for ele in x.split("\n"):
    #print(ele.split(","))
    gpa = ele.split(",")[1]
    gpa = round(float(gpa), 2)
    print(f"document.getElementById('GPA').value='{str(gpa)}'")
    gpa = ele.split(",")[2]
    gpa = round(float(gpa), 2)
    print(f"document.getElementById('10th_Percentage').value='{str(gpa)}'")
    gpa = ele.split(",")[3]
    gpa = round(float(gpa), 2)
    print(f"document.getElementById('12th_Percentage').value='{str(gpa)}'")
    gpa = ele.split(",")[14]
    gpa = round(float(gpa), 2)
    print(f"document.getElementById('Family_Income').value='{str(gpa)}'")
    gpa = ele.split(",")[4]
    print(f"document.getElementById('extracurricular').value='{str(gpa)}'")
    gpa = ele.split(",")[5]
    print(f"document.getElementById('essay_quality').value='{str(gpa)}'")
    gpa = ele.split(",")[6]
    print(f"document.getElementById('recommendation').value='{str(gpa)}'")
    gpa = ele.split(",")[7]
    print(f"document.getElementById('financial_need').value='{str(gpa)}'")
    gpa = ele.split(",")[8]
    print(f"document.getElementById('major').value='{str(gpa)}'")
    gpa = ele.split(",")[9]
    print(f"document.getElementById('state_of_residence').value='{str(gpa)}'")
    gpa = ele.split(",")[10]
    print(f"document.getElementById('leadership_experience').value='{str(gpa)}'")
    gpa = ele.split(",")[11]
    print(f"document.getElementById('volunteer_work').value='{str(gpa)}'")
    gpa = ele.split(",")[12]
    print(f"document.getElementById('work_experience').value='{str(gpa)}'")
    gpa = ele.split(",")[13]
    print(f"document.getElementById('family_background').value='{str(gpa)}'")
    gpa = ele.split(",")[14]
    
    print(ele.split(",")[15])
    
    print("------------------")
    
    
"""