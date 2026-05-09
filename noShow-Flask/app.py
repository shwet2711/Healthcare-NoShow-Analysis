# from flask import Flask, render_template, request
# import pickle
# import numpy as np

# app = Flask(__name__)

# # =========================
# # Load ML model
# # =========================
# with open("model.pkl", "rb") as file:
#     model = pickle.load(file)

# # =========================
# # Home Page
# # =========================
# @app.route("/")
# def home():
#     return render_template("index.html")

# # =========================
# # Prediction Route
# # =========================
# @app.route("/predict", methods=["POST"])
# def predict():
#     gender = request.form["gender"]
#     age = int(request.form["age"])
#     scholarship = int(request.form["scholarship"])
#     hypertension = int(request.form["hypertension"])
#     diabetes = int(request.form["diabetes"])
#     alcoholism = int(request.form["alcoholism"])
#     handicap = int(request.form["handicap"])
#     sms = int(request.form["sms"])
#     waiting_days = int(request.form["waiting_days"])

#     # Encode Gender
#     gender_encoded = 1 if gender == "M" else 0

#     final_input = np.array([[gender_encoded, age, scholarship,
#                              hypertension, diabetes, alcoholism,
#                              handicap, sms, waiting_days]])

#     prediction = model.predict(final_input)

#     if prediction[0] == 1:
#         result = "❌ Patient is likely to MISS the appointment"
#     else:
#         result = "✅ Patient is likely to ATTEND the appointment"

#     return render_template("index.html", prediction=result)

# if __name__ == "__main__":
#     app.run(debug=True)
from flask import Flask, render_template, request
import pandas as pd
import pickle
import numpy as np
import plotly.express as px

app = Flask(__name__)

# =========================
# Load ML model
# =========================
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# =========================
# Load dataset for dashboard
# =========================
df = pd.read_csv("data/final_cleaned_no_show_data.csv")

# =========================
# HOME → Prediction Page
# =========================
@app.route("/")
def home():
    return render_template("index.html")

# =========================
# PREDICTION ROUTE
# =========================
@app.route("/predict", methods=["POST"])
def predict():

    gender = int(request.form["gender"])   # 0 Female, 1 Male
    age = int(request.form["age"])
    scholarship = int(request.form["scholarship"])
    hypertension = int(request.form["hypertension"])
    diabetes = int(request.form["diabetes"])
    alcoholism = int(request.form["alcoholism"])
    handicap = int(request.form["handicap"])
    sms = int(request.form["sms"])
    waiting_days = int(request.form["waiting_days"])

    final_input = np.array([[gender, age, scholarship,
                             hypertension, diabetes,
                             alcoholism, handicap,
                             sms, waiting_days]])

    prediction = model.predict(final_input)[0]
    probability = model.predict_proba(final_input)[0][prediction] * 100

    if prediction == 1:
        result = f"❌ Likely to MISS appointment ({probability:.1f}%)"
    else:
        result = f"✅ Likely to ATTEND appointment ({probability:.1f}%)"

    return render_template("index.html", prediction=result)

# =========================
# DASHBOARD ROUTE
# =========================
@app.route("/dashboard")
def dashboard():

    total_appointments = len(df)
    total_noshows = df['No-show'].sum()
    noshow_rate = round((total_noshows / total_appointments) * 100, 2)

    # Gender chart
    gender_df = df.groupby('Gender')['No-show'].mean().reset_index()
    gender_fig = px.bar(gender_df, x='Gender', y='No-show',
                        title="No-Show Rate by Gender")

    # Age group chart
    bins = [0, 18, 35, 50, 65, 100]
    labels = ['Child', 'Young Adult', 'Adult', 'Senior', 'Elderly']
    df['Age_Group'] = pd.cut(df['Age'], bins=bins, labels=labels)

    age_df = df.groupby('Age_Group')['No-show'].mean().reset_index()
    age_fig = px.bar(age_df, x='Age_Group', y='No-show',
                     title="No-Show Rate by Age Group")

    # SMS effect
    sms_df = df.groupby('SMS_received')['No-show'].mean().reset_index()
    sms_df['SMS_received'] = sms_df['SMS_received'].map({0: 'No SMS', 1: 'SMS Sent'})
    sms_fig = px.bar(sms_df, x='SMS_received', y='No-show',
                     title="SMS Reminder Impact")

    # Waiting days
    wait_df = df.groupby('Waiting_Days')['No-show'].mean().reset_index()
    wait_fig = px.line(wait_df, x='Waiting_Days', y='No-show',
                       title="Waiting Days vs No-Show Rate")

    return render_template(
        "dashboard.html",
        total_appointments=total_appointments,
        total_noshows=total_noshows,
        noshow_rate=noshow_rate,
        gender_chart=gender_fig.to_html(full_html=False),
        age_chart=age_fig.to_html(full_html=False),
        sms_chart=sms_fig.to_html(full_html=False),
        wait_chart=wait_fig.to_html(full_html=False)
    )

if __name__ == "__main__":
    app.run(debug=True)
