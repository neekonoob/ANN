import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, r2_score , mean_squared_error
from sklearn.metrics import classification_report 

import warnings
warnings.filterwarnings("ignore")
# 1. Load dataset

file_id = "1lj8r6ikxXqNK2jCkBi6-nxkMe6_YPySy"
file_url = "https://drive.google.com/uc?id=1lj8r6ikxXqNK2jCkBi6-nxkMe6_YPySy"
df = pd.read_csv(file_url)
df.columns = df.columns.str.strip()

cols = ["Su","Sy","A5","Bhn","HV"]

for col in cols:
    df[col] = df[col].astype(str).str.extract(r'(\d+\.?\d*)').astype(float)
df = df.dropna(subset=["Su","Sy","A5","Bhn"])
# 2. Drop cột không cần

df = df.drop(columns=[
    "Std","ID","Desc","E","G","mu","Ro","pH"
], errors="ignore")

# 3. Encode text columns

df = pd.get_dummies(df, columns=["Material","Heat treatment"])
df["Bhn"] = df["Bhn"].astype(str).str.extract(r'(\d+)').astype(float)
# 4. Feature / Label

X = df.drop(columns=["Bhn","HV"], errors="ignore")
y = df["Bhn"]

# 5. Train / Test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Normalize

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 7. Train ANN

model = MLPRegressor(
    hidden_layer_sizes=(20,10),
    max_iter=2000,
    random_state=42
)

model.fit(X_train, y_train)

# 8. Evaluate

pred = model.predict(X_test)
y_pred = model.predict(X_test)
# khong dung classifcation report duoc vi regression du doan ra so lien tuc con classification report chi có thể hiểu các class
print("MSE:", round(mean_squared_error(y_test , pred), 2)) # sai số bình phương 
print("MAE:", round(mean_absolute_error(y_test, pred),2)) # sai số trung bình 
print("R2:", round(r2_score(y_test, pred),3)) # độ fit model 
# 9. Predict new material

print("\nEnter new material data")

su = float(input("Su (Tensile strength): "))
sy = float(input("Sy (Yield strength): "))
a5 = float(input("A5 (elongation %): "))

# tạo dataframe mới
new_data = pd.DataFrame([[su, sy, a5]], columns=["Su","Sy","A5"])

# thêm các cột dummy còn thiếu
new_data = new_data.reindex(columns=X.columns, fill_value=0)

# sắp xếp đúng thứ tự cột
new_data = new_data[X.columns]

# scale
new_scaled = scaler.transform(new_data)

# predict
prediction = model.predict(new_scaled)

print(f"\nPredicted Hardness (BHN): {prediction[0]:.2f}")