import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.write(""" this app predicts your health risk based on a variety of factors""")

st.sidebar.header('User input parameters')

def user_input_features():
    resp_rate= st.sidebar.slider('Respiratory rate',12,40,16)
    ox_sat=st.sidebar.slider('Oxygen Saturation:',74,100,95)
    o2_scale=st.sidebar.slider('number of oxygen scales',1,2,1)
    sys_bp=st.sidebar.slider('Systolic Blood Pressure',50,146,100)
    hr=st.sidebar.slider('Heart Rate',60,163,70)
    temp=st.sidebar.slider('Body Temperature',35.6,41.8,36.0)
    #conc=st.sidebar.slider('Level of conciousness',"A","V",'P','C','U')#might need to convert to numerical
    on_ox=st.sidebar.slider('On Oxygen',0,1,0)
    data={'Respiratory_Rate':resp_rate,'Oxygen_Saturation':ox_sat,'O2_Scale':o2_scale,
            'Systolic_BP':sys_bp,'Heart_Rate':hr,
                'Temperature':temp,
                'On_Oxygen':on_ox}
    
    features=pd.DataFrame(data,index=[0])
    return features

df=user_input_features()

st.subheader('User Input Parameters')
st.write(df)

health_risk=pd.read_csv(r'C:\Users\alali\Downloads\programming\ml\health-risk\Health_Risk_Dataset.csv')
X=health_risk[['Respiratory_Rate','Oxygen_Saturation','O2_Scale','Systolic_BP','Heart_Rate','Temperature','On_Oxygen']]
Y=health_risk['Risk_Level']

clf=RandomForestClassifier()
clf.fit(X,Y)

prediction=clf.predict(df)
prediction_proba=clf.predict_proba(df)


#st.subheader('Class labels and their corresponding index numbers')
#st.write(health_risk.Risk_Level[prediction])


st.subheader('Health risk prediction')
st.write(prediction)
pred_prob_df=pd.DataFrame(prediction_proba,columns=['high','medium','low','normal'])
st.subheader('Prediction Probability')
st.write(pred_prob_df)