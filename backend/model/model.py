#Import Python Library
import numpy as np
from sklearn import linear_model
from sklearn.model_selection import train_test_split
import pandas as pd
import joblib

# โหลดข้อมูล
data = pd.read_csv('WIG20_historical_data.csv')

# เลือกเฉพาะคอลัมน์ Date กับ WIG20_price
data = data[['Date', 'WIG20_price']]

# (ถ้าต้องการบันทึกไฟล์ใหม่)
data.to_csv('WIG20_price_only.csv', index=False)

# แปลง WIG20_price เป็น float (ลบ , ออกก่อน)
data['WIG20_price'] = data['WIG20_price'].replace(',', '', regex=True).astype(float)

data['year'] = pd.to_datetime(data['Date'], dayfirst=True).dt.year
data['month'] = pd.to_datetime(data['Date'], dayfirst=True).dt.month
x = data[['year', 'month']]
y = data['WIG20_price']  # เปลี่ยนชื่อคอลัมน์ให้ตรงกับไฟล์จริง

# ลบแถวที่มี missing values เฉพาะคอลัมน์ที่ใช้เทรน
# สมมติคอลัมน์สุดท้ายเป็นราคาน้ำมัน, คอลัมน์แรกเป็นวันที่
# x = data.iloc[:, 1:-1]  # เลือกเฉพาะคอลัมน์ตัวเลข (ข้ามวันที่)
# y = data.iloc[:, -1]

# ลบแถวที่มี missing ใน x หรือ y
data_clean = pd.concat([x, y], axis=1).dropna()
x = data_clean.iloc[:, :-1]
y = data_clean.iloc[:, -1]

# แปลง y ให้เป็น 1D array
y = np.array(y).ravel()

# ตรวจสอบ missing values
assert not x.isnull().any().any(), "Missing values in x"
assert not np.isnan(y.astype(float)).any(), "Missing values in y"

#Divide Training/Test Data แบบ Hold out
x_train, x_test, y_train, y_test = train_test_split(x, y,
                                                    test_size=0.3,
                                                    random_state=0)
#Build Model
net=linear_model.LinearRegression()
net.fit(x_train, y_train)

#Test Model
y_pred=net.predict(x_test)

#Evaluate Models
mape=np.mean(np.absolute(y_test - y_pred) / y_test * 100)
print('MAPE :', np.round(mape,2))

#Export Model
joblib.dump(net,"WIG20_historical_data.pkl")