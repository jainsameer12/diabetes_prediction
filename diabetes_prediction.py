import numpy as np 
import pandas as pd 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
diabetic_data = pd.read_csv(r"C:\Users\samee\Downloads\diabetes (1).csv")
pd.set_option('display.max_columns',None)
print(diabetic_data.describe())
'''
0 --> non - diabetic
1 --> diabetic 
'''
# separating data and labels 
x = diabetic_data.drop(columns= 'Outcome', axis =1)
y = diabetic_data['Outcome']
scaler = StandardScaler()
scaler.fit(x)
standardized_data = scaler.transform(x)

x = standardized_data
#train and test split 
x_train , x_test , y_train , y_test = train_test_split(x,y,test_size=0.2,stratify=y , random_state=2)
#training model 
classifier = svm.SVC(kernel='linear')
classifier.fit(x_train,y_train)
#model evaluation 
x_train_prediction = classifier.predict(x_train)
training_data_accuracy = accuracy_score(x_train_prediction,y_train)
print('accuracy score of training data: ',training_data_accuracy)
x_test_prediction = classifier.predict(x_test)
test_data_accuracy = accuracy_score(x_test_prediction,y_test)
print('accuracy score of test data: ',test_data_accuracy)
#making a predictive model 
input_data = (2,197,70,45,543,30.5,0.158,53)
input_array = np.asarray(input_data)
input_data_reshaped = input_array.reshape(1,-1)
std_data = scaler.transform(input_data_reshaped)
prediction = classifier.predict(std_data)
print(prediction)
