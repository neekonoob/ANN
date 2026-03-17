import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score , classification_report
# input database 
file_id = '1TWPR8CQub5oBTIOpqdkbNqlkWvR4Xq-o'
file_url = 'https://drive.google.com/uc?id=1TWPR8CQub5oBTIOpqdkbNqlkWvR4Xq-o'
df = pd.read_csv(file_url)
df.columns = df.columns.str.strip() # loại bỏ khaong trắng ở đầu và cuối tên cột
df = df.drop(columns=["Type"])

# chọn feature
X = df[[
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]]

# label
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000) # neuron = 10, số lần train = 1000 

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
pred = model.predict(X_test)
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")
print(classification_report(y_test, pred))
air_temperature = float(input("Enter Air temperature [K]: "))
process_temperature = float(input("Enter Process temperature [K]: "))
rotational_speed = float(input("Enter Rotational speed [rpm]: "))
torque = float(input("Enter Torque [Nm]: "))
tool_wear = float(input("Enter Tool wear [min]: "))
# test may moi 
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