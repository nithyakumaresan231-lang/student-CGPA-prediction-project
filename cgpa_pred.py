import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
import matplotlib.pyplot as plt


df=pd.read_csv("cgpa.csv")

print(df.head())

print("dataset shpae:",df.shape)

X=df[['SEM 1','SEM 2','SEM 3','SEM 4']]

Y=df['SEM 5']

X_train, X_test, Y_train, Y_test =train_test_split(X,Y,test_size=0.2,random_state=42) 

model=LinearRegression()
model.fit(X_train,Y_train)

Y_pred = model.predict(X_test)

print("Predicted CGPA:",Y_pred[:5])
print("Actual CGPA:",Y_test.values[:5])


print("Mean Squared Error:",mean_squared_error(Y_test,Y_pred))
print("R2 score:",r2_score(Y_test,Y_pred))


plt.figure()
plt.scatter(Y_test,Y_pred)
plt.xlabel("Actual SEM 5 CGPA")
plt.ylabel("Predicted SEM 5 CGPA")
plt.title("Actual Vs Predicetd SEM 5 CGPA")

plt.plot([Y_test.min(), Y_test.max()],[Y_test.min(),Y_test.max()])

plt.show()