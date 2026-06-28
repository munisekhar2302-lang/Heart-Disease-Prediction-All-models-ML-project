import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import os
import sys
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve
import pickle
class ALL_MODELS:
    def __init__(self,path):
      try:
        self.path = path
        self.df = pd.read_csv(self.path)
        self.df['Heart Disease'] = self.df['Heart Disease'].map({'Presence': 1, 'Absence': 0})
        self.X = self.df.iloc[:,:-1]
        self.y = self.df.iloc[:,-1]
        self.X_train,self.X_test,self.y_train,self.y_test = train_test_split(self.X,self.y,test_size=0.2,random_state=42)
        print((self.X_train.shape),len(self.X_test.shape))
        print((self.y_train.shape), len(self.y_test.shape))
      except Exception as e:
          er_typ,er_msg,er_lineno = sys.exc_info()
          print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')
    def knn (self):
      try:
        self.KNN_reg = KNeighborsClassifier(n_neighbors=5)
        self.KNN_reg.fit(self.X_train,self.y_train)
        self.KNN_pred = self.KNN_reg.predict(self.X_test)
        print(f'KNN_confusion_matric:\n: {accuracy_score(self.y_test, self.KNN_pred)}')
        print(f'KNN Accuracy :\n: {accuracy_score(self.y_test,self.KNN_pred)}')
        print(f'KNN Accuracy :\n: {classification_report(self.y_test,self.KNN_pred)}')
      except Exception as e:
          er_typ,er_msg,er_lineno = sys.exc_info()
          print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')

    def nb (self):
        try:
            self.nb_reg = GaussianNB()
            self.nb_reg.fit(self.X_train, self.y_train)
            self.nb_pred = self.nb_reg.predict(self.X_test)
            print(f'nb_confusion_matric:\n: {accuracy_score(self.y_test, self.nb_pred)}')
            print(f'nb Accuracy :\n: {accuracy_score(self.y_test, self.nb_pred)}')
            print(f'nb Accuracy :\n: {classification_report(self.y_test, self.nb_pred)}')
        except Exception as e:
            er_typ, er_msg, er_lineno = sys.exc_info()
            print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')
    def lr (self):
        try:
            self.lr_reg = LogisticRegression()
            self.lr_reg.fit(self.X_train, self.y_train)
            self.lr_pred = self.lr_reg.predict(self.X_test)
            print(f'lr_confusion_matric:\n: {accuracy_score(self.y_test, self.lr_pred)}')
            print(f'lr Accuracy :\n: {accuracy_score(self.y_test, self.lr_pred)}')
            print(f'lr Accuracy :\n: {classification_report(self.y_test, self.lr_pred)}')
        except Exception as e:
            er_typ, er_msg, er_lineno = sys.exc_info()
            print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')
    def dt (self):
        try:
            self.dt_reg = DecisionTreeClassifier(criterion='entropy')
            self.dt_reg.fit(self.X_train, self.y_train)
            self.dt_pred = self.dt_reg.predict(self.X_test)
            print(f'dt_confusion_matric:\n: {accuracy_score(self.y_test, self.dt_pred)}')
            print(f'dt Accuracy :\n: {accuracy_score(self.y_test, self.dt_pred)}')
            print(f'dt Accuracy :\n: {classification_report(self.y_test, self.dt_pred)}')
        except Exception as e:
            er_typ, er_msg, er_lineno = sys.exc_info()
            print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')

    def rf(self):
        try:
            self.rf_reg = RandomForestClassifier(criterion='entropy',n_estimators=5)
            self.rf_reg.fit(self.X_train, self.y_train)
            self.rf_pred = self.rf_reg.predict(self.X_test)
            print(f'rf_confusion_matric:\n: {accuracy_score(self.y_test, self.rf_pred)}')
            print(f'rf Accuracy :\n: {accuracy_score(self.y_test, self.rf_pred)}')
            print(f'rf classification report :\n: {classification_report(self.y_test, self.rf_pred)}')
        except Exception as e:
            er_typ, er_msg, er_lineno = sys.exc_info()
            print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')

    def adb(self):
        try:
            t = LogisticRegression()
            self.adb_reg = AdaBoostClassifier(estimator = t ,n_estimators = 5,random_state = 42)
            self.adb_reg.fit(self.X_train, self.y_train)
            self.adb_pred = self.adb_reg.predict(self.X_test)
            print(f'adb_confusion_matric:\n: {accuracy_score(self.y_test, self.adb_pred)}')
            print(f'adb Accuracy :\n: {accuracy_score(self.y_test, self.adb_pred)}')
            print(f'adb classification report :\n: {classification_report(self.y_test, self.adb_pred)}')
        except Exception as e:
            er_typ, er_msg, er_lineno = sys.exc_info()
            print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')
    def gdb(self):
        try:
            self.gdb_reg = GradientBoostingClassifier(n_estimators = 5)
            self.gdb_reg.fit(self.X_train, self.y_train)
            self.gdb_pred = self.gdb_reg.predict(self.X_test)
            print(f'gdb_confusion_matric:\n: {accuracy_score(self.y_test, self.gdb_pred)}')
            print(f'gdb Accuracy :\n: {accuracy_score(self.y_test, self.gdb_pred)}')
            print(f'gdb classification report :\n: {classification_report(self.y_test, self.gdb_pred)}')
        except Exception as e:
            er_typ, er_msg, er_lineno = sys.exc_info()
            print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')
    def svm(self):
        try:
            self.svm_reg = SVC(kernel = 'rbf')
            self.svm_reg.fit(self.X_train, self.y_train)
            self.svm_pred = self.svm_reg.predict(self.X_test)
            print(f'svm_confusion_matric:\n: {accuracy_score(self.y_test, self.svm_pred)}')
            print(f'svm Accuracy :\n: {accuracy_score(self.y_test, self.svm_pred)}')
            print(f'svm classification report :\n: {classification_report(self.y_test, self.svm_pred)}')
        except Exception as e:
            er_typ, er_msg, er_lineno = sys.exc_info()
            print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')
    # find the best model use roc
    def best_model(self):
       try:
            self.Knn_fpr, self.Knn_tpr, self.Knn_threshold = roc_curve(self.y_test, self.KNN_pred)
            self.nb_fpr, self.nb_tpr, self.nb_threshold = roc_curve(self.y_test, self.nb_pred)
            self.lr_fpr, self.lr_tpr, self.lr_threshold = roc_curve(self.y_test, self.lr_pred)
            self.dt_fpr, self.dt_tpr, self.dt_threshold = roc_curve(self.y_test, self.dt_pred)
            self.rf_fpr, self.rf_tpr, self.rf_threshold = roc_curve(self.y_test, self.rf_pred)
            self.adb_fpr, self.adb_tpr, self.adb_threshold = roc_curve(self.y_test, self.adb_pred)
            self.gdb_fpr, self.gdb_tpr, self.gdb_threshold = roc_curve(self.y_test, self.gdb_pred)
            self.svm_fpr, self.svm_tpr, self.svm_threshold = roc_curve(self.y_test, self.svm_pred)

            plt.figure()
            plt.title('ROC curve')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True positive rate')
            plt.plot(self.Knn_fpr, self.Knn_tpr, label='KNN')
            plt.plot(self.nb_fpr, self.nb_tpr, label='NB')
            plt.plot(self.lr_fpr,self.lr_tpr,label='LR')
            plt.plot(self.dt_fpr, self.dt_tpr, label='DT')
            plt.plot(self.rf_fpr,self.rf_tpr,label='RF')
            plt.plot(self.adb_fpr,self.adb_tpr,label='ADB')
            plt.plot(self.gdb_fpr, self.gdb_tpr,label='GDB')
            plt.plot(self.svm_fpr,self.svm_tpr,label='SVM')
            plt.legend()
            plt.show()
       except Exception as e:
           er_typ, er_msg, er_lineno = sys.exc_info()
           print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')

    def select_model (self):
        try:
            self.lrs_reg = LogisticRegression(
                                                        penalty='l2',
                                                        C=1.0,
                                                        solver='lbfgs',
                                                        max_iter=500,
                                                        random_state=42,
                                                        fit_intercept=True,
                                                        class_weight='balanced',
                                                        tol=1e-4,
                                                        warm_start=False
                                                    )

            self.lrs_reg.fit(self.X_train, self.y_train)
            self.lrs_pred = self.lrs_reg.predict(self.X_test)
            print(f'lrs_confusion_matric:\n: {accuracy_score(self.y_test, self.lrs_pred)}')
            print(f'lrs Accuracy :\n: {accuracy_score(self.y_test, self.lrs_pred)}')
            print(f'lrs Accuracy :\n: {classification_report(self.y_test, self.lrs_pred)}')
        except Exception as e:
            er_typ, er_msg, er_lineno = sys.exc_info()
            print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')


    def load_file (self):
        try:
            with open ('lr_model.pkl','wb') as f:
                pickle.dump(self.lrs_reg, f)
        except Exception as e:
            er_typ, er_msg, er_lineno = sys.exc_info()
            print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')

    def load(self):
       try:
          with open('lr_model.pkl', 'rb') as f:
            self.model = pickle.load(f)
       except Exception as e:
           er_typ, er_msg, er_lineno = sys.exc_info()
           print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')


    def sample(self,user):
      try:
        data = np.array(user).reshape(1,-1)
        result = self.model.predict(data)[0]
        if result == 0:
            print(f'heat diseases is absence ')
        else:
            print(f'heat diseases presence ')

      except Exception as e:
          er_typ, er_msg, er_lineno = sys.exc_info()
          print(f'error line no : {er_lineno.tb_lineno}: due to :{er_typ}:reason : {er_msg}')


if __name__ == '__main__':
    obj=ALL_MODELS('Heart_Disease_Prediction.csv')
    obj.knn()
    obj.nb()
    obj.lr()
    obj.dt()
    obj.rf()
    obj.adb()
    obj.gdb()
    obj.svm()
    obj.best_model()
    obj.select_model()
    obj.load_file()
    obj.load()
    sample = np.random.random(13)
    obj.sample(sample)

