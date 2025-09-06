import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error



data = pd.read_csv("house_data.csv",encoding='utf-8-sig')
data.columns=data.columns.str.strip()
print("columns in CSV:",list(data.columns))



x =data[['Area (sqft)','Bedrooms','Age (years)']]  
y = data['Price (Lakhs)'] 
print("Shape of x:", x.shape)
print("Shape of y:", y.shape)                     


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3,random_state=0)


print("Shape of x_train:", x_train.shape)
print("Shape of x_test:", x_test.shape)
print("Shape of y_train:", y_train.shape)
print("Shape of y_test:", y_test.shape)

model = LinearRegression()
model.fit(x_train, y_train)


y_pred = model.predict(x_test)
from sklearn.metrics import mean_squared_error
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)


plt.figure()
plt.scatter(y_test, y_pred, color='blue')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Price")
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='red', linewidth=2)
plt.grid(True)
plt.show()
new_data=[[1200,3,5]]
print("predicted price:",model.predict(new_data))

plt.figure()
plt.scatter(x_test['Age (years)'], y_pred, color='green')
plt.xlabel("Age of House (years)")
plt.ylabel("Predicted Price (Lakhs)")
plt.title("Predicted House Price vs Age of House")
plt.grid(True)
plt.show()


sample_house = [[3500, 4, 10]]  # Area, Bedrooms, Age
predicted_price = model.predict(sample_house)
print("Predicted price for a house with 3500 sqft, 4 bedrooms, and 10 years old is:", int(predicted_price[0]))
