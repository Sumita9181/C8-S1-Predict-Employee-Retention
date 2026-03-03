#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# In[ ]:


df = pd.read_excel('ML470_S1_HR_Data_Practice')
df.head()


# In[ ]:


df.size


# In[ ]:


#Task 1.2  
# salary and left
# left --1 --empl left
#left  --0  --empl stayed


# In[ ]:





# In[ ]:


plt.figure()
sns.countplot(x='salary',hue='left',data=df)
plt.xlabel('Salary Level')
plt.ylabel('Employee count')

plt.title('Impact Of Salary On Empe Retention')
plt.show()


# In[ ]:


#Task 1.3

plt.figure()
sns.countplot(x='Department',hue='left',data=df)
plt.xticks(rotation=45)
plt.xlabel('Salary Level')
plt.ylabel('Department count')

plt.title('Impact Of Department On Empe Retention')
plt.show()


# # Task -2 Data Preprocessing

# In[ ]:


#Task 2.1 Missing Values Treatment

df.isnull().sum()    # Total number of missing value w.r.t to each column


# In[ ]:


df.isnull().sum().sum()     # total number of missing value in the dataset


# In[ ]:


#Task 2.2 detect the correletion


# In[ ]:





# In[ ]:


plt.figure(figsize=(10,6))
sns.heatmap(df.corr(),annot=True)
plt.show()


# In[ ]:


plt.figure(figsize=(10,6))
sns.heatmap(df.corr(),annot=True,cmap='coolwarm')
plt.show()


# In[ ]:


#Task 2.3

#Convert Text Data into Numerical--LableEncoder

# Encode salary and dep col


# In[ ]:


from sklearn.preprocessing import LabelEncoder


# In[ ]:


df['salary']=LabelEncoder().fit_transform(df['salary'])
df['Department']=LabelEncoder().fit_transform(df['Department'])


# In[ ]:


df['salary']


# In[ ]:


# Task 2.4 Split the data into train and test
#input(x) and output(y) --


x=df.drop('left',axis=1) # input
y=df['left']   # output



from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.30,random_state=42)


# In[ ]:


#Task 3

#Train the model naive bayes

from sklearn.naive_bayes import GaussianNB  #

model=GaussianNB()


# In[ ]:


model.fit(x_train,y_train)   #1 laks 20k


# In[ ]:


#3.2  predict the outcome for test data

y_pred=model.predict(x_test)


# In[ ]:


y_pred


# In[ ]:


y_pred   vs y actlual


# In[ ]:





# In[ ]:


# 2.4


# In[ ]:


from sklearn.metrics import accuracy_score,confusion_matrix,classification_report


# In[ ]:


print(accuracy_score(y_test,y_pred))


# In[ ]:


print(confusion_matrix(y_test,y_pred))


# In[ ]:


print(classification_report(y_test,y_pred))


# In[ ]:


def evalaute_class(y_test,y_pred):
    print(accuracy_score(y_test,y_pred))  
    print(confusion_matrix(y_test,y_pred))
    print(classification_report(y_test,y_pred))


# In[ ]:


evalaute_class(y_test,y_pred)   # fun call


# In[ ]:




