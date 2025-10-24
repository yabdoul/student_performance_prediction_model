import pandas as pd   
from  sklearn.preprocessing import LabelEncoder      
from sklearn.model_selection import train_test_split     
import joblib as  jb   

pd.set_option('future.no_silent_downcasting', True)  

data =  pd.read_csv("StudentsPerformance.csv")       
data.fillna({'math_score' :  data['math_score'].median()   , 'reading_score' :    data['reading_score'] .median()   ,'writing_score' :  data['writing_score']})
le = LabelEncoder()   
data['gender'] =  le.fit_transform(data['gender']  )   
data['lunch']  =  le.fit_transform(data['lunch'])       
data['test_preparation_course']  = le.fit_transform(data['test_preparation_course'])    
data =   pd.get_dummies(data ,   columns=['race']  )    
data =  pd.get_dummies(data , columns=['parental_level_of_education']  )    
X = data.drop(columns=['math_score'] )
y = data['math_score']

data.replace({True :   1 ,  False :  0 }  ,  inplace=  True )   
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
jb.dump(X_train   , "X_train.pkl")  
jb.dump(X_test   ,   "X_test.pkl")  
jb.dump(y_train   , "y_train.pkl")  
jb.dump(y_test  ,  "y_test.pkl")  
