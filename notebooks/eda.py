# =====================================
# STEP 6: EXPLORATORY DATA ANALYSIS (EDA)
# Healthcare Appointment No-Show Project
# =====================================

# 1️⃣ Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

# =====================================
# 2️⃣ Load cleaned dataset
# =====================================
df = pd.read_csv("data/final_cleaned_no_show_data.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# =====================================
# 3️⃣ Overall No-Show Rate
# =====================================
no_show_rate = df['No-show'].mean() * 100
print(f"\nOverall No-Show Rate: {no_show_rate:.2f}%")

# =====================================
# 4️⃣ No-Show by Gender
# =====================================
gender_noshow = df.groupby('Gender')['No-show'].mean() * 100
print("\nNo-Show Rate by Gender:")
print(gender_noshow)

sns.countplot(x='Gender', hue='No-show', data=df)
plt.title("No-show Appointments by Gender")
plt.show()

# =====================================
# 5️⃣ No-Show by Age Group
# =====================================
bins = [0, 18, 35, 50, 65, 100]
labels = ['Child', 'Young Adult', 'Adult', 'Senior', 'Elderly']

df['Age_Group'] = pd.cut(df['Age'], bins=bins, labels=labels)

age_noshow = df.groupby('Age_Group')['No-show'].mean() * 100
print("\nNo-Show Rate by Age Group:")
print(age_noshow)

sns.barplot(x=age_noshow.index, y=age_noshow.values)
plt.ylabel("No-show %")
plt.title("No-show Rate by Age Group")
plt.show()

# =====================================
# 6️⃣ Waiting Days vs No-Show
# =====================================
waiting_noshow = df.groupby('Waiting_Days')['No-show'].mean()
print("\nWaiting Days vs No-show (sample):")
print(waiting_noshow.head(10))

sns.boxplot(x='No-show', y='Waiting_Days', data=df)
plt.title("Waiting Days vs No-show")
plt.show()

# =====================================
# 7️⃣ SMS Reminder Effect
# =====================================
sms_noshow = df.groupby('SMS_received')['No-show'].mean() * 100
print("\nNo-Show Rate by SMS Reminder:")
print(sms_noshow)

sns.barplot(x=sms_noshow.index, y=sms_noshow.values)
plt.xticks([0, 1], ['No SMS', 'SMS Sent'])
plt.ylabel("No-show %")
plt.title("Impact of SMS Reminders on No-show")
plt.show()

# =====================================
# 8️⃣ No-Show by Appointment Day
# =====================================
day_noshow = df.groupby('Appointment_DayName')['No-show'].mean() * 100
print("\nNo-Show Rate by Appointment Day:")
print(day_noshow)

plt.figure(figsize=(10, 5))
sns.barplot(x=day_noshow.index, y=day_noshow.values)
plt.xticks(rotation=45)
plt.ylabel("No-show %")
plt.title("No-show Rate by Appointment Day")
plt.show()

# =====================================
# 9️⃣ Medical Conditions vs No-Show
# =====================================
conditions = ['Hypertension', 'Diabetes', 'Alcoholism', 'Handicap']

for condition in conditions:
    print(f"\nNo-Show Rate for {condition}:")
    print(df.groupby(condition)['No-show'].mean() * 100)

# =====================================
# END OF STEP 6
# =====================================
