# Rahaf Hussain
# 501114733
# CPS616

import pandas as pd
from scipy.io.arff import loadarff
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn import tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# Creating the dataframe
arff = loadarff('Dry_Bean_Dataset.arff')
data = pd.DataFrame(arff[0])

# Converting categorical class values to numerical
le = LabelEncoder()
data['Class'] = le.fit_transform(data['Class'])

# Separating the atributes from the target class
classData = data['Class']
attributeData = data.iloc[:, 0:-1]

# Splitting the data for training and testing
dataTrain, dataTest, classTrain, classTest = train_test_split(attributeData, classData, test_size=0.3, stratify=classData, random_state=42)

# ----- DECISION TREE
max_depths = [None,1,2,3,4,5,6,7,8,9,10]
for depth in max_depths:
    clf = tree.DecisionTreeClassifier(max_depth=depth, random_state=42)
    clf.fit(dataTrain, classTrain)
    pred = clf.predict(dataTest)
    print(f"DT accuracy with max depth {depth}: {accuracy_score(classTest, pred)}")
    
# ----- K-NEIGHBORS
neighbors = [1,2,3,4,5,6,7,8,9,10]
for neighbor in neighbors:
    clf = KNeighborsClassifier(n_neighbors=neighbor)
    clf.fit(dataTrain.values, classTrain.values)
    pred = clf.predict(dataTest.values)
    print(f"KN accuracy with {neighbor} neighbors: {accuracy_score(classTest, pred)}")
    
# ----- NAIVE BAYES
clf = GaussianNB()
clf.fit(dataTrain, classTrain)
pred = clf.predict(dataTest)
print(f"Accuracy of Naive Bayes classifier: {accuracy_score(classTest, pred)}")

# ----- SUPPORT VECTOR
kernels = ['rbf', 'linear', 'poly', 'sigmoid']
for k in kernels:
    clf = SVC(kernel=k)
    clf.fit(dataTrain, classTrain)
    pred = clf.predict(dataTest)
    print(f"SV accuracy with {k} kernel: {accuracy_score(classTest, pred)}")

# ----- NEURAL NETWORK
activation_functions = ['relu', 'identity', 'logistic', 'tanh']
for function in activation_functions:
    clf = MLPClassifier(activation=function, random_state=42)
    clf.fit(dataTrain, classTrain)
    pred = clf.predict(dataTest)
    print(f"NN accuracy with {function} activation function: {accuracy_score(classTest, pred)}")