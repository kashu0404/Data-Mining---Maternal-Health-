# -*- coding: utf-8 -*-
"""
Created on Thu Feb 19 23:05:55 2026

@author: kashm
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import StandardScaler
from sklearn import tree
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier


# Pre Processing

df = pd.read_csv('MaternalHealthRiskDataSet.csv')
print(df.head())

    # checking and removing duplicates; part of pre-processing
dup = df.duplicated()
numDup = dup.sum()
print(numDup)
df = df.drop_duplicates()
print(df.shape[0])

    # checking for outliers
df.boxplot(figsize=(20,4))
plt.show()

    # turn risk level ordinal data to integer for easier training

encoder = OrdinalEncoder(categories=[['low risk', 'mid risk', 'high risk']])
df['RiskLevel'] = encoder.fit_transform(df[['RiskLevel']])
print(df.head())

    # features and class for classification 

y = df.iloc[:, -1] # target variable risklevel
x = df.iloc[:, :-1] # all predictable variables except=

    # split training and testing data.
xTrain, xTest, yTrain, yTest = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)

    # mean=0 and std=1 for features
scaler = StandardScaler()
    # calculates mean and std and standardizes the training set
xTrain_scaled = scaler.fit_transform(xTrain)
    # standardizes the test data.
xTest_scaled = scaler.fit_transform(xTest)



# Decision Tree - use raw data, not scaled
train_accuracies = []
test_accuracies = []
for depth in range(1, 42):
    clf = tree.DecisionTreeClassifier(criterion='gini', max_depth=depth,  random_state=42)
    clf.fit(xTrain, yTrain)
    trainPredY = clf.predict(xTrain)
    train_accuracies.append(accuracy_score(yTrain, trainPredY))
    testPredY = clf.predict(xTest)
    test_accuracies.append(accuracy_score(yTest, testPredY))

plt.plot(range(1, 42),train_accuracies,'rv-',range(1, 42),test_accuracies,'bo--')
plt.legend(['Training Accuracy','Test Accuracy'])
plt.xlabel('Tree Depth')
plt.ylabel('Classifier Accuracy')

plt.show()

bestDepth = np.argmax(test_accuracies) + 1
best_test_acc = test_accuracies[bestDepth - 1]
best_train_acc = train_accuracies[bestDepth - 1]
print("Best depth from test:", bestDepth)
print(f"Training accuracy: {round(best_train_acc*100,2)}%")
print(f"Test accuracy: {round(best_test_acc*100,2)}%")

    # overfitting happens at depths > 5 and best test depth is 5
    
    # decision tree classifier

depths = range(1, 42)
accuracies = []

    # perform cross validation check
for depth in depths:
    clf_cv = tree.DecisionTreeClassifier(
        criterion='gini',
        max_depth=depth,
        random_state=42
    )
    scores = cross_val_score(clf_cv, xTrain, yTrain, cv=5, scoring='accuracy')
    accuracies.append(np.mean(scores)) # add avg of scores from each subset

    # check new best depth after cross val
bestMax = np.argmax(accuracies) + 1
print("Optimal depth:", bestMax)

    # training accuracy after cross val
print(f"Best cross-validation accuracy: {round(max(accuracies)*100,2)}%")

    # generate final decision tree using the optimal best depth
newCLF = tree.DecisionTreeClassifier(criterion='gini', max_depth=bestMax, random_state=42)
newCLF.fit(xTrain, yTrain)

    # predict from test
yPred  = newCLF.predict(xTest)
test_acc  = accuracy_score(yTest, yPred)
print(f"Final Test Accuracy: {round(test_acc*100,2)}%")
print(classification_report(yTest, yPred))

plt.figure(figsize=(18, 10))
tree.plot_tree(newCLF,filled=True,max_depth=bestMax,feature_names=df.columns.values[:-1], class_names=['low risk','mid risk','high risk'])
plt.show()


# KNN Classifier

    # find K nearest neigbor's best value

kValues = range(1, 21)
kScore = []

    # iterate through different k values
for k in kValues:
    kNN = KNeighborsClassifier(n_neighbors=k)
    kVal = cross_val_score(kNN, xTrain_scaled, yTrain, cv=5, scoring='accuracy') # cross val check
    kScore.append(np.mean(kVal)) # append all averages from cross-val

    # best K value
kBest = kValues[np.argmax(kScore)]
print("Best K Value:", kBest)

clf_knn = KNeighborsClassifier(n_neighbors= kBest)
clf_knn.fit(xTrain_scaled, yTrain) # train model
yPredK = clf_knn.predict(xTest_scaled) # predict values of the test set

print("Standard Deviation: ", round(np.std(kScore)*100,2))
print(f"KNN Accuracy: {round(accuracy_score(yTest, yPredK)*100, 2)}")
print(classification_report(yTest, yPredK))

# Support Vector Machine SVM

    # Linear kernel
clf_svm = SVC(kernel='linear', random_state=42)
clf_svm.fit(xTrain_scaled,yTrain) # train model
predYSVM = clf_svm.predict(xTest_scaled) # predict and test accuracy
print("Linear Testing Accuracy:", round(accuracy_score(yTest,predYSVM),2)*100)
print(classification_report(yTest, predYSVM, zero_division=0))

    # Gaussian RBF kernel
clf_svm = SVC(kernel='rbf', random_state=42)
clf_svm.fit(xTrain_scaled,yTrain) # train model
predYSVM = clf_svm.predict(xTest_scaled) # predict and test accuracy
print("RBF Testing Accuracy:", round(accuracy_score(yTest,predYSVM),2)*100)
print(classification_report(yTest, predYSVM, zero_division=0))

    # Polynomial kernel
clf_svm = SVC(kernel='poly', random_state=42)
clf_svm.fit(xTrain_scaled,yTrain) # train model
predYSVM = clf_svm.predict(xTest_scaled) # predict and test accuracy
print("Polynomial Testing Accuracy:", round(accuracy_score(yTest,predYSVM),2)*100)
print(classification_report(yTest, predYSVM, zero_division=0))

    # Soft margins classification using C values
cValues = [0.1, 1, 10, 100]
for c in cValues:
    clf_svm = SVC(kernel='rbf', C=c, random_state=42)
    clf_svm.fit(xTrain_scaled, yTrain)
    predYSVM = clf_svm.predict(xTest_scaled) # test accuracy with each c value
    print(f"Testing accuracy with RBF kernel with C={c}",round(accuracy_score(yTest,predYSVM),2)*100)
    print(classification_report(yTest, predYSVM, zero_division=0))


# Naive Bayes

clf_gaussian = GaussianNB()
clf_gaussian.fit(xTrain, yTrain) # train model w/ raw data
predYNB = clf_gaussian.predict(xTest) # predict on test data
print("Naive Bayes Accuracy:",round(accuracy_score(yTest, predYNB)*100, 2))
print(classification_report(yTest, predYNB))


# Artificial Neural Networks ANN

    # activation function is sigmoid
clf_ann = MLPClassifier(hidden_layer_sizes=(100,), activation='logistic', solver='adam', max_iter=500, random_state=42)
clf_ann.fit(xTrain_scaled, yTrain) #train model
yPredANN = clf_ann.predict(xTest_scaled) #predict on test data
print("ANN sigmoid accuracy:", round(accuracy_score(yTest, yPredANN)*100, 2))
print(classification_report(yTest, yPredANN))

    # activation function is relu
clf_ann = MLPClassifier(hidden_layer_sizes=(100,), activation='relu', solver='adam', max_iter=1000, random_state=42, early_stopping=True)
clf_ann.fit(xTrain_scaled, yTrain) #train model
yPredANN = clf_ann.predict(xTest_scaled) #predict on test data
print("ANN ReLU accuracy:", round(accuracy_score(yTest, yPredANN)*100, 2))
print(classification_report(yTest, yPredANN,  zero_division=0))