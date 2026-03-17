import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

import warnings
warnings.filterwarnings("ignore")

# 1. Load dataset
file_id = '1TWPR8CQub5oBTIOpqdkbNqlkWvR4Xq-o'
file_url = 'https://drive.google.com/uc?id=1TWPR8CQub5oBTIOpqdkbNqlkWvR4Xq-o'
df = pd.read_csv(file_url)
df.columns = df.columns.str.strip() # loại bỏ khaong trắng ở đầu và cuối tên cột
df = df.drop(columns=["UDI","Product ID","Failure Type","Type"], errors="ignore") #loại bỏ cột data không cần 
# feature và label
X = df.drop(columns=["Target"])
y = df["Target"]
# 3. Chọn feature và label
# chỉnh lại tên cột nếu dataset khác

# 4. Chia train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Chuẩn hóa dữ liệu
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Tạo model MLP
model = MLPClassifier(
    hidden_layer_sizes=(64,32),
    activation="relu",
    max_iter=500,
    random_state=42
)

# 7. Train model
model.fit(X_train, y_train)

# 8. Predict
y_pred = model.predict(X_test)

# 9. Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# 10. Classification report
print("\nClassification Report")
print(classification_report(y_test, y_pred))
# Ví dụ dữ liệu máy mới
air_temperature = float(input("Enter Air temperature [K]: "))
process_temperature = float(input("Enter Process temperature [K]: "))
rotational_speed = float(input("Enter Rotational speed [rpm]: "))
torque = float(input("Enter Torque [Nm]: "))
tool_wear = float(input("Enter Tool wear [min]: "))
new_machine = pd.DataFrame([{
    "Air temperature [K]": air_temperature,
    "Process temperature [K]": process_temperature,
    "Rotational speed [rpm]": rotational_speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}])

new_machine_scaled = scaler.transform(new_machine)

proba = model.predict_proba(new_machine_scaled)

probability = proba[0][1] * 100
if probability > 90 :
    print ("machine fail ❌")
else :
    print ("everything OK ✅")

print(f"Failure probability: {probability:.2f}%")