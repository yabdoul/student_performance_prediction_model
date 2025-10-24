from sklearn.linear_model import LinearRegression   
import joblib  as jb  
x_train =  jb.load("X_train.pkl")   
y_train =  jb.load("y_train.pkl")   
x_test =   jb.load("X_test.pkl")   
y_test  =  jb.load("y_test.pkl")   
model =  LinearRegression()     
model.fit(x_train , y_train )     
print(model.score(x_test , y_test )   )