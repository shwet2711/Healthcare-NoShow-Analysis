import pandas as pd
df = pd.read_csv("data/KaggleV2-May-2016.csv")
# df.head()
# df.columns
# df.info()
# df.describe()
df = df[df['Age'] >= 0]
df = df[df['Age'] <= 100]

df['ScheduledDay'] = pd.to_datetime(df['ScheduledDay'])
df['AppointmentDay'] = pd.to_datetime(df['AppointmentDay'])
df.rename(columns={
    'Hipertension': 'Hypertension',
    'Handcap': 'Handicap'
}, inplace=True)
df['Handicap'] = df['Handicap'].apply(lambda x: 1 if x > 0 else 0)
df['No-show'] = df['No-show'].map({'Yes': 1, 'No': 0})
df['Appointment_DayName'] = df['AppointmentDay'].dt.day_name()
df['Waiting_Days'] = (
    df['AppointmentDay'].dt.date - df['ScheduledDay'].dt.date
).apply(lambda x: x.days)
df = df[df['Waiting_Days'] >= 0]
# print(df['Waiting_Days'].min())
# print(df['Waiting_Days'].max())

print(df.info())
print(df.head())
df.to_csv("data/final_cleaned_no_show_data.csv", index=False)
df.to_csv("data/no_show_pbi_dataset.csv", index=False)
print("Power BI dataset exported successfully")
