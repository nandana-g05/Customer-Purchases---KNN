#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[2]:


import numpy as np


# In[31]:


data = pd.read_csv("C:/Users/nanda/Downloads/Customer_Review.csv")
data


# In[32]:


data.dtypes


# In[33]:


data.describe()


# In[ ]:


#DATA CLEANING


# In[34]:


data.isnull()


# In[35]:


data.isnull().sum()


# In[21]:


import sklearn


# In[22]:


from sklearn import preprocessing


# In[23]:


pip install scikit-learn


# In[25]:


from sklearn.preprocessing import LabelEncoder


# In[26]:


lb=preprocessing.LabelEncoder()
lb


# In[36]:


for col in data.columns:
    data[col]=lb.fit_transform(data[col])


# In[37]:


data.dtypes


# In[43]:


x=data.iloc[:,:5]
x


# In[44]:


y=data.iloc[:,5:]
y


# In[45]:


x=data.iloc[:,1:5].values
y=data.iloc[:,-1].values


# In[46]:


x


# In[47]:


y


# In[48]:


from sklearn.preprocessing import StandardScaler


# In[49]:


sc=preprocessing.StandardScaler()


# In[50]:


x=sc.fit_transform(x)
x


# In[51]:


from sklearn.model_selection import train_test_split


# In[52]:


x_train, x_test, y_train, y_test=train_test_split(x,y,test_size=0.25)


# In[53]:


x_train, x_test, y_train, y_test


# In[54]:


x_train


# In[56]:


y_train


# In[57]:


x_test


# In[58]:


y_test


# In[59]:


from sklearn.neighbors import KNeighborsClassifier


# In[60]:


clf=KNeighborsClassifier(n_neighbors = 8)
clf


# In[61]:


clf.fit(x_train,y_train)


# In[62]:


y_pred=clf.predict(x_test)
y_pred


# In[63]:


from sklearn.metrics import classification_report


# In[64]:


print(classification_report(y_pred,y_test))


# In[65]:


from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


# In[66]:


cm = confusion_matrix(y_test, y_pred)


# In[67]:


labels = ['No (0)', 'Yes (1)']


# In[68]:


plt.figure(figsize=(6, 5))


# In[69]:


sns.heatmap(
    cm, 
    annot=True,
    fmt='d',
    cmap='Blues',
    cbar=False,
    xticklabels=labels,
    yticklabels=labels
)


# In[ ]:




