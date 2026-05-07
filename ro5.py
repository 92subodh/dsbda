import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

df_air = pd.read_csv('airquality.csv')

print("--- Original Air Quality Data Preview ---")
display(df_air.head(3))




print("\n--- a. Data Cleaning ---")

df_air.dropna(how='all', axis=1, inplace=True)

df_air.dropna(how='all', axis=0, inplace=True)

df_air.replace(-200, np.nan, inplace=True)

df_air.dropna(inplace=True)

print(f"Data shape after cleaning: {df_air.shape}")


print("\n--- b. Data Integration ---")

df_air['Record_ID'] = df_air.index

sensors = df_air[['Record_ID', 'PT08.S1(CO)', 'PT08.S2(NMHC)']]

ground_truth = df_air[['Record_ID', 'NO2(GT)']]

merged_air = pd.merge(sensors, ground_truth, on='Record_ID')

display(merged_air.head(3))



print("\n--- c. Data Transformation ---")

df_air['Datetime_Combined'] = (
    df_air['Date'].astype(str) + " - " + df_air['Time'].astype(str)
)

display(df_air[['Date', 'Time', 'Datetime_Combined']].head(3))




print("\n--- d. Error Correcting ---")

cleaned_air = df_air[df_air['Ozone'] < 112]

print(f"Rows before error correction: {len(df_air)}")
print(f"Rows after removing negative anomalies: {len(cleaned_air)}")





print("\n--- e. Data Model Building (Regression) ---")

X_air = cleaned_air[['PT08.S1(CO)', 'PT08.S2(NMHC)']]
y_air = cleaned_air['NO2(GT)']

X_train, X_test, y_train, y_test = train_test_split(
    X_air, y_air, test_size=0.2, random_state=42
)

model_air = LinearRegression()

model_air.fit(X_train, y_train)





predictions_air = model_air.predict(X_test)

mse = mean_squared_error(y_test, predictions_air)

print("Linear Regression Model built successfully!")
print(f"Mean Squared Error on Test Data: {mse:.2f}")