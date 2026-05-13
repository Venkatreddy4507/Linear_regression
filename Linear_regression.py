#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[2]:


import matplotlib.pyplot as plt


# In[63]:


import seaborn as sns


# In[8]:


df=pd.read_csv('E:/Projects/Ecommerce Customers')


# In[9]:


df.head()


# In[10]:


df.info()


# In[11]:


df.describe()


# In[13]:


sns.jointplot(x='Time on Website',y='Yearly Amount Spent',data=df,alpha=0.5)


# In[14]:


sns.jointplot(x='Time on App',y='Yearly Amount Spent',data=df,alpha=0.5)


# In[15]:


sns.pairplot(df, kind='scatter')


# In[16]:


sns.pairplot(df, kind='scatter', plot_kws={'alpha': 0.5})


# In[21]:


sns.lmplot(x='Length of Membership',y='Yearly Amount Spent', data=df, scatter_kws={'alpha':0.4})


# In[22]:


from sklearn.model_selection import train_test_split


# In[28]:


x=df[['Avg. Session Length','Time on App','Time on Website','Length of Membership']]
y=df['Yearly Amount Spent']


# In[30]:


x.head()


# In[34]:


X_train, X_test, Y_train, Y_test= train_test_split(x,y,test_size=0.3, random_state=42)


# In[35]:


X_train


# In[36]:


X_test


# In[37]:


from sklearn.linear_model import LinearRegression


# In[38]:


lm=LinearRegression()


# In[39]:


lm.fit(X_train, Y_train)


# In[40]:


lm.coef_


# In[46]:


cdf=pd.DataFrame(lm.coef_, X_train.columns, columns=['coef'])


# In[47]:


cdf


# In[48]:


predictions=lm.predict(X_test)


# In[49]:


predictions


# In[55]:


sns.scatterplot(predictions, Y_test)
plt.xlabel('Predictions')
plt.title('Evaluation of LM model ')


# In[56]:


from sklearn.metrics import mean_squared_error, mean_absolute_error


# In[64]:


import math


# In[65]:


print("Mean Absolute error: ",  mean_absolute_error(Y_test, predictions))
print("Mean Squared error: ",  mean_squared_error(Y_test, predictions))
print("RSME: ",  math.sqrt(mean_squared_error(Y_test, predictions)))


# In[67]:


residuals=Y_test- predictions


# In[70]:


sns.displot(residuals, bins=30, kde=True)


# In[71]:


import pylab

import scipy.stats as stats

stats.probplot(residuals, dist='norm', plot=pylab)

pylab.show()


# In[ ]:




