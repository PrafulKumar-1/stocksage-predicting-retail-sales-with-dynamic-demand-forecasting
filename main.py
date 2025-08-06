import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder

# Generate synthetic sales data
np.random.seed(42)
dates = pd.date_range(start='2022-01-01', end='2023-12-31', freq='W')
products = ['Product A', 'Product B', 'Product C']
stores = ['Store X', 'Store Y']

data = []
for date in dates:
    for product in products:
        for store in stores:
            sales = int(np.random.randint(10, 100) + np.sin(date.toordinal()/100)*20) # Simulate seasonality
            price = round(np.random.uniform(5, 50), 2)
            data.append([date, product, store, sales, price])

df = pd.DataFrame(data, columns=['Date', 'Product', 'Store', 'Sales', 'Price'])

# Feature Engineering
df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year
df['DayOfWeek'] = df['Date'].dt.dayofweek

# Encode categorical variables
label_encoder_product = LabelEncoder()
df['Product'] = label_encoder_product.fit_transform(df['Product'])
label_encoder_store = LabelEncoder()
df['Store'] = label_encoder_store.fit_transform(df['Store'])

# Define features (X) and target (y)
X = df[['Product', 'Store', 'Price', 'WeekOfYear', 'Month', 'Year', 'DayOfWeek']]
y = df['Sales']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f'Root Mean Squared Error: {rmse}')

# Example: Predict sales for the next week for a specific product and store
last_date = df['Date'].max()
next_week = last_date + pd.Timedelta(weeks=1)

# Create a DataFrame for the prediction
new_data = pd.DataFrame({
    'Date': [next_week],
    'Product': [products[0]],
    'Store': [stores[0]],
    'Price': [25.0]
})

# Feature Engineering for the new data
new_data['WeekOfYear'] = new_data['Date'].dt.isocalendar().week.astype(int)
new_data['Month'] = new_data['Date'].dt.month
new_data['Year'] = new_data['Date'].dt.year
new_data['DayOfWeek'] = new_data['Date'].dt.dayofweek

# Encode categorical variables for the new data
new_data['Product'] = label_encoder_product.transform(new_data['Product'])
new_data['Store'] = label_encoder_store.transform(new_data['Store'])

# Prepare input for prediction
X_new = new_data[['Product', 'Store', 'Price', 'WeekOfYear', 'Month', 'Year', 'DayOfWeek']]

# Make the prediction
predicted_sales = model.predict(X_new)[0]
print(f'Predicted sales for {products[0]} at {stores[0]} for the week of {next_week}: {predicted_sales:.2f}')

# Plotting (Optional - requires matplotlib)
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs. Predicted Sales")
plt.show()