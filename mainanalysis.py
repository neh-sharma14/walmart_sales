import pandas as pd 
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import r2_score
# Load the dataset 
df = pd.read_csv("Walmart_Sales.csv"); 
#prepare the data 
x = df[["Weekly_Sales"]] 
y= df["Fuel_Price"] 
# Create and fit the model 
model = LinearRegression(); 
model.fit(x,y); 
# Make predictions 
print(model.coef_, model.intercept_)