import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = {"study_hours": [1,2,3,4,5,6,7,8],
        "result": ["Fail", "Fail", "Fail", "Pass","Pass","Pass","Pass","Pass"]
        }

#to convert into dataframe
df = pd.DataFrame(data)

print(df)




#to separate data as feature and target

x= df[["study_hours"]]
y= df["result"]

print("Features (X):")
print(x)

print("Target (y):")
print(y)




#to separate the training and testing data
print("TESTING AND TRAINING")


x_train, x_test, y_train, y_test = train_test_split (
                                        x, y, test_size=0.2, random_state=42 )

print("Training data:")
print(x_train)

print("Testing data:")
print(x_test)

print("Training target:")
print(y_train)

print("Testing target:")
print(y_test)




#to create a model
model = LogisticRegression()

#to train the model
model.fit(x_train, y_train)

#to test the model
print("Testinggg")
y_pred = model.predict(x_test)
print(y_pred)




#to check the accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)




#predicting for a new student
new_student = pd.DataFrame({"study_hours": [5]})

prediction = model.predict(new_student)

print("Predicted Result:", prediction)







probability = model.predict_proba(new_student)

print(probability)

print(model.classes_)