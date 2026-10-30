import streamlit as st
import pandas as pd, numpy as np, joblib, time
import plotly.express as px, plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

df = pd.read_csv('msme_consumption.csv', parse_dates=['month'])
meta = pd.read_csv('udyam_registry.csv')
model_obj = joblib.load('risk_model.pkl')
model = model_obj['model']; feat_names = model_obj['features']

def compute_features_local(msme_id):
    ts = df[df['msme_id']==msme_id].sort_values('month')
    vals = ts['consumption_kwh'].values.astype(float)
    X = np.arange(len(vals)).reshape(-1,1)
    lr = LinearRegression().fit(X, vals)
    slope = float(lr.coef_[0])
    pct_change_3m = float((vals[-3:].mean() - vals[-12:-9].mean()) / (vals[-12:-9].mean() + 1e-9)) if len(vals)>=12 else 0.0
    pct_drop_6m = float((vals[-6:].mean() - vals[-12:-6].mean()) / (vals[-12:-6].mean() + 1e-9)) if len(vals)>=12 else 0.0
    std_last6 = float(vals[-6:].std())
    mean_all = float(vals.mean())
    return {'slope':slope,'pct_change_3m':pct_change_3m,'pct_drop_6m':pct_drop_6m,'std_last6':std_last6,'mean_all':mean_all,'ts':ts}

def predict_label(feats_row):
    X_demo = np.array([[feats_row['slope'], feats_row['pct_change_3m'], feats_row['pct_drop_6m'], feats_row['std_last6'], feats_row['mean_all']]])
    pred = model.predict(X_demo)[0]
    return {0:'Low',1:'Medium',2:'High'}[int(pred)]

st.set_page_config(page_title='PowerPredictor', layout='wide')
st.warning('Synthetic demonstration only. Labels reproduce a consumption-drop rule, not validated business distress or credit risk. No customer outcomes are measured.')
st.sidebar.title('⚡ PowerPredictor')
page = st.sidebar.radio('Navigate', ['Dashboard','Risk Analysis','Alerts','AI Chatbot'])

# filters
districts = sorted(df['district'].unique()); sectors = sorted(df['sector'].unique())
sel_district = st.sidebar.selectbox('District filter', ['All']+districts)
sel_sector = st.sidebar.selectbox('Sector filter', ['All']+sectors)

df_filtered = df.copy()
if sel_district != 'All': df_filtered = df_filtered[df_filtered['district']==sel_district]
if sel_sector != 'All': df_filtered = df_filtered[df_filtered['sector']==sel_sector]

# compute features for filtered MSMEs
def compute_feat_df(df_in):
    feat_rows = []
    for msme, g in df_in.groupby('msme_id'):
        g = g.sort_values('month')
        vals = g['consumption_kwh'].values.astype(float)
        if len(vals) < 6: continue
        X = np.arange(len(vals)).reshape(-1,1)
        lr = LinearRegression().fit(X, vals)
        slope = float(lr.coef_[0])
        pct_change_3m = float((vals[-3:].mean() - vals[-12:-9].mean()) / (vals[-12:-9].mean() + 1e-9)) if len(vals)>=12 else 0.0
        pct_drop_6m = float((vals[-6:].mean() - vals[-12:-6].mean())/(vals[-12:-6].mean()+1e-9)) if len(vals)>=12 else 0.0
        std_last6 = float(vals[-6:].std()); mean_all = float(vals.mean())
        meta_row = g.iloc[-1].to_dict()
        feat_rows.append({'msme_id': msme, 'slope':slope,'pct_change_3m': pct_change_3m, 'pct_drop_6m':pct_drop_6m,'std_last6':std_last6,'mean_all':mean_all,'sector':meta_row.get('sector'),'district':meta_row.get('district'),'lat':meta_row.get('lat'),'lon':meta_row.get('lon')})
    return pd.DataFrame(feat_rows).set_index('msme_id')

if df_filtered.empty:
    st.info('No synthetic enterprises match these filters. Choose another combination.')
    st.stop()
feat_df = compute_feat_df(df_filtered)

# Dashboard
if page == 'Dashboard':
    st.title('📊 Dashboard — Portfolio Overview')
    st.markdown('Treemap (by risk) and Geo map for Govt/Bank view.')
    feat_df['risk'] = feat_df.apply(lambda r: predict_label(r), axis=1)
    color_map = {'Low':'#2a9d8f','Medium':'#f4a261','High':'#e76f51'}
    treemap = px.treemap(feat_df.reset_index(), path=['risk','msme_id'], values='mean_all', color='risk', color_discrete_map=color_map, title='Portfolio Risk Treemap')
    st.plotly_chart(treemap, use_container_width=True)
    st.markdown('### Geo map (MSME locations)')
    map_df = feat_df.reset_index()[['msme_id','lat','lon','mean_all','risk']]
    fig = px.scatter_mapbox(map_df, lat='lat', lon='lon', color='risk', size='mean_all', zoom=4, height=500, color_discrete_map=color_map)
    fig.update_layout(mapbox_style='open-street-map', margin={'r':0,'t':0,'l':0,'b':0})
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('### Sector benchmarks')
    bench = feat_df.reset_index().groupby('sector').agg({'mean_all':'median','pct_drop_6m':'median'}).rename(columns={'mean_all':'median_mean','pct_drop_6m':'median_drop'}).reset_index()
    st.table(bench)

# Risk Analysis
elif page == 'Risk Analysis':
    st.title('🔎 Risk Analysis - Per MSME')
    msme_sel = st.selectbox('Select MSME', sorted(feat_df.index))
    meta_row = meta[meta['msme_id']==msme_sel].iloc[0]
    st.markdown(f"**{meta_row['msme_name']}**<br>"
                f"Udyam ID: {meta_row['udyam_id']}<br>"
                f"Class: {meta_row['udyam_class']}<br>"
                f"Sector: {meta_row['sector']}<br>"
                f"District: {meta_row['district']}")
    feats = compute_features_local(msme_sel)
    risk = predict_label(feats)
    st.markdown(f'### Risk: **{risk}**')
    left, right = st.columns([2,1])
    with left:
        st.plotly_chart(px.line(feats['ts'], x='month', y='consumption_kwh', title='Electricity consumption'), use_container_width=True)
        # forecast linear
        vals = feats['ts']['consumption_kwh'].values
        X = np.arange(len(vals)).reshape(-1,1)
        lr = LinearRegression().fit(X, vals)
        future = lr.predict(np.arange(len(vals)+6).reshape(-1,1))
        future_dates = pd.date_range(start=feats['ts']['month'].min(), periods=len(future), freq='ME')
        st.plotly_chart(px.line(pd.DataFrame({'month':future_dates,'pred':future}), x='month', y='pred', title='Unvalidated linear extrapolation (six months)'), use_container_width=True)
    with right:
        score_map = {'Low':25,'Medium':60,'High':92}
        score = score_map[risk]
        gauge = go.Figure(go.Indicator(mode='gauge+number', value=score, gauge={'axis':{'range':[0,100]}, 'steps':[{'range':[0,33],'color':'#2a9d8f'},{'range':[33,66],'color':'#f4a261'},{'range':[66,100],'color':'#e76f51'}]}))
        st.plotly_chart(gauge, use_container_width=True)
        st.markdown('#### Input feature values (not causal explanations)')
        vals_list = [feats['slope'], feats['pct_change_3m'], feats['pct_drop_6m'], feats['std_last6'], feats['mean_all']]
        st.bar_chart(pd.DataFrame({'feature': feat_names, 'value': vals_list}).set_index('feature'))

# Alerts
elif page == 'Alerts':
    st.title('🚨 Alerts — MSME & Cluster')
    alerts = []
    for msme, row in feat_df.iterrows():
        if row['pct_drop_6m'] < -0.15:
            alerts.append({'msme_id': msme, 'pct_drop': row['pct_drop_6m'], 'sector': row['sector'], 'district': row['district']})
    if not alerts:
        st.success('No active alerts.')
    else:
        st.markdown('### Individual alerts')
        for a in alerts:
            color = '#e76f51' if a['pct_drop'] < -0.30 else '#f4a261'
            cols = st.columns([4,1])
            with cols[0]:
                st.markdown(f"""<div style='padding:12px;border-radius:8px;background:{color};color:white'>
                    <strong>{a['msme_id']}</strong> — {a['sector']} — {a['district']}<br><small>Recent drop: {a['pct_drop']:.1%}</small>
                </div>""", unsafe_allow_html=True)
            with cols[1]:
                if st.button('Acknowledge', key=a['msme_id']): st.success(f"Acknowledged {a['msme_id']}")
        st.markdown('---'); st.markdown('### Cluster alerts (district x sector counts)')
        cldf = pd.DataFrame(alerts).groupby(['district','sector']).size().reset_index(name='count').sort_values('count', ascending=False)
        st.table(cldf.head(10))

# AI Chatbot
elif page == 'AI Chatbot':
    st.title('🤖 AI Advisor')
    st.markdown('Context-aware advisor: explains causes and suggests sector-specific initiatives. (Demo uses rule-based logic; replace with Gemini/OpenAI API easily.)')
    msme_chat = st.selectbox('Select MSME to ask about', sorted(feat_df.index))
    q = st.text_input('Type your question (e.g., Why is my MSME declining?)')
    if st.button('Ask AI'):
        g = df[df['msme_id']==msme_chat].sort_values('month')
        vals = g['consumption_kwh'].values
        last6 = vals[-6:].mean(); prev6 = vals[-12:-6].mean() if len(vals)>=12 else last6
        pct_drop = (last6 - prev6) / (prev6 + 1e-9)
        sector = g.iloc[-1]['sector']; district = g.iloc[-1]['district']
        resp = [f"MSME {msme_chat} ({sector}, {district}) shows a {pct_drop:.1%} change in avg kWh over last 6 months."]
        if pct_drop < -0.30:
            resp.append('Major decline: consider emergency outreach, working capital, inspect supply chain or local disruptions.')
        elif pct_drop < -0.15:
            resp.append('Moderate decline: consider demand stimulation, marketing support, temporary credit.')
        else:
            resp.append('No major decline: monitor and consider growth programs.')
        # sector suggestions
        if sector == 'Textiles':
            resp.append('Textiles: energy-efficiency incentives, cluster finance, export promotion programs.')
        if sector == 'Agro':
            resp.append('Agro: storage/logistics support, crop insurance, input subsidy programs.')
        if sector == 'Manufacturing':
            resp.append('Manufacturing: supplier financing, credit guarantee schemes, working capital assistance.')
        st.markdown('**Advisor response:**')
        for r in resp: st.write('- ' + r)