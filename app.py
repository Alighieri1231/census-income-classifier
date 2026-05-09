import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
  page_title='Clasificador de Ingresos Census',
  page_icon='💰',
  layout='wide',
  initial_sidebar_state='expanded',
)

st.markdown("""
  <style>
    .pred-card { padding: 1.5rem; border-radius: 12px; text-align: center; margin: 1rem 0; }
    .pred-card.high { background: linear-gradient(135deg, #d4edda, #c3e6cb); border: 2px solid #28a745; }
    .pred-card.low { background: linear-gradient(135deg, #f8d7da, #f5c6cb); border: 2px solid #dc3545; }
    .pred-card .label { font-size: 1.1rem; font-weight: 600; margin-bottom: 0.3rem; }
    .pred-card .value { font-size: 2.2rem; font-weight: 800; }
    .pred-card .prob-bar { height: 10px; border-radius: 5px; margin-top: 0.8rem; background: #e9ecef; }
    .pred-card .prob-bar-fill { height: 100%; border-radius: 5px; transition: width 0.5s; }
    .section-title { font-size: 1rem; font-weight: 700; color: #1f77b4; margin: 0.8rem 0 0.4rem 0; padding-bottom: 0.3rem; border-bottom: 2px solid #1f77b4; }
    .metric-card { background: #f8f9fa; border-radius: 10px; padding: 0.8rem; text-align: center; border: 1px solid #dee2e6; }
    .metric-card .metric-value { font-size: 1.3rem; font-weight: 700; color: #1f77b4; }
    .metric-card .metric-label { font-size: 0.75rem; color: #6c757d; }
    .footer-info { font-size: 0.8rem; color: #6c757d; text-align: center; margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #dee2e6; }
  """, unsafe_allow_html=True)

artifact = joblib.load('xgb_adult_income_model.joblib')
model = artifact['model']
feature_names = artifact['feature_names']
numeric_features = artifact['numeric_features']
categorical_features = artifact['categorical_features']
defaults = artifact['feature_defaults']
category_options = artifact['category_options']
label_map = artifact['label_map']
best_params = artifact.get('best_params', {})
test_metrics = artifact.get('test_metrics', {})

FEATURE_DESCRIPTIONS = {
  'age': 'Edad en años',
  'workclass': 'Tipo de empleo',
  'fnlwgt': 'Ponderación poblacional (censo)',
  'education': 'Nivel educativo',
  'education-num': 'Años de educación',
  'marital-status': 'Estado civil',
  'occupation': 'Ocupación laboral',
  'relationship': 'Relación familiar',
  'race': 'Raza',
  'sex': 'Sexo',
  'capital-gain': 'Ganancias de capital (USD)',
  'capital-loss': 'Pérdidas de capital (USD)',
  'hours-per-week': 'Horas trabajadas por semana',
  'native-country': 'País de origen',
}

EXAMPLES = [
  {'name': 'Profesional promedio', 'age': 37.0, 'workclass': 'Private', 'fnlwgt': 177833.0, 'education': 'HS-grad', 'education-num': 10.0, 'marital-status': 'Married-civ-spouse', 'occupation': 'Prof-specialty', 'relationship': 'Husband', 'race': 'White', 'sex': 'Male', 'capital-gain': 0.0, 'capital-loss': 0.0, 'hours-per-week': 40.0, 'native-country': 'United-States'},
  {'name': 'Joven soltero', 'age': 25.0, 'workclass': 'State-gov', 'fnlwgt': 148000.0, 'education': 'Some-college', 'education-num': 10.0, 'marital-status': 'Never-married', 'occupation': 'Adm-clerical', 'relationship': 'Not-in-family', 'race': 'White', 'sex': 'Female', 'capital-gain': 0.0, 'capital-loss': 0.0, 'hours-per-week': 35.0, 'native-country': 'United-States'},
  {'name': 'Ejecutivo senior', 'age': 55.0, 'workclass': 'Private', 'fnlwgt': 200000.0, 'education': 'Masters', 'education-num': 14.0, 'marital-status': 'Married-civ-spouse', 'occupation': 'Exec-managerial', 'relationship': 'Husband', 'race': 'White', 'sex': 'Male', 'capital-gain': 5000.0, 'capital-loss': 0.0, 'hours-per-week': 50.0, 'native-country': 'United-States'},
  {'name': 'Joven sin experiencia', 'age': 22.0, 'workclass': 'Private', 'fnlwgt': 95000.0, 'education': '11th', 'education-num': 8.0, 'marital-status': 'Never-married', 'occupation': 'Other-service', 'relationship': 'Own-child', 'race': 'Black', 'sex': 'Male', 'capital-gain': 0.0, 'capital-loss': 0.0, 'hours-per-week': 20.0, 'native-country': 'United-States'},
]

st.markdown("""
  <div style="text-align: center; padding: 1rem 0 0.5rem 0;">
    <h1 style="font-size: 2.2rem; margin: 0;">💰 Clasificador de Ingresos Census</h1>
    <p style="font-size: 1rem; color: #6c757d; margin: 0.3rem 0 0 0;">
      Predice si una persona genera ingresos <strong>mayores o iguales a 50K USD</strong> al año
    </p>
  </div>
""", unsafe_allow_html=True)

with st.sidebar:
  st.markdown("## ⚙️ Datos de entrada")

  with st.expander("📖 Ayuda", expanded=False):
    st.markdown("Ajusta los valores en los controles y presiona **Predecir** para ver el resultado.")

  c1, c2 = st.columns(2)
  for i, ex in enumerate(EXAMPLES):
    with (c1 if i % 2 == 0 else c2):
      if st.button(f"📋 {ex['name']}", key=f"ex_{i}", use_container_width=True):
        for k in feature_names:
          st.session_state[k] = ex[k]
        st.session_state.run_prediction = True

  st.markdown('<div class="section-title">👤 Demografía</div>', unsafe_allow_html=True)
  age_key = float(st.session_state.get('age', defaults['age']))
  age = st.number_input("Edad", min_value=16.0, max_value=100.0, value=age_key, help=FEATURE_DESCRIPTIONS['age'])
  sex_key = st.session_state.get('sex', defaults['sex'])
  sex = st.selectbox("Sexo", options=category_options['sex'], index=category_options['sex'].index(sex_key), help=FEATURE_DESCRIPTIONS['sex'])
  race_key = st.session_state.get('race', defaults['race'])
  race = st.selectbox("Raza", options=category_options['race'], index=category_options['race'].index(race_key), help=FEATURE_DESCRIPTIONS['race'])
  nat_key = st.session_state.get('native-country', defaults['native-country'])
  native_country = st.selectbox("País de origen", options=category_options['native-country'], index=category_options['native-country'].index(nat_key), help=FEATURE_DESCRIPTIONS['native-country'])

  st.markdown('<div class="section-title">🎓 Educación</div>', unsafe_allow_html=True)
  edu_key = st.session_state.get('education', defaults['education'])
  education = st.selectbox("Nivel educativo", options=category_options['education'], index=category_options['education'].index(edu_key), help=FEATURE_DESCRIPTIONS['education'])
  ednum_key = float(st.session_state.get('education-num', defaults['education-num']))
  education_num = st.number_input("Años de educación", min_value=1.0, max_value=20.0, value=ednum_key, help=FEATURE_DESCRIPTIONS['education-num'])

  st.markdown('<div class="section-title">💼 Trabajo</div>', unsafe_allow_html=True)
  wc_key = st.session_state.get('workclass', defaults['workclass'])
  workclass = st.selectbox("Tipo de empleo", options=category_options['workclass'], index=category_options['workclass'].index(wc_key), help=FEATURE_DESCRIPTIONS['workclass'])
  occ_key = st.session_state.get('occupation', defaults['occupation'])
  occupation = st.selectbox("Ocupación", options=category_options['occupation'], index=category_options['occupation'].index(occ_key), help=FEATURE_DESCRIPTIONS['occupation'])
  hpw_key = float(st.session_state.get('hours-per-week', defaults['hours-per-week']))
  hours_per_week = st.number_input("Horas por semana", min_value=1.0, max_value=100.0, value=hpw_key, help=FEATURE_DESCRIPTIONS['hours-per-week'])
  fnl_key = float(st.session_state.get('fnlwgt', defaults['fnlwgt']))
  fnlwgt = st.number_input("Ponderación poblacional", min_value=0.0, value=fnl_key, help=FEATURE_DESCRIPTIONS['fnlwgt'])

  st.markdown('<div class="section-title">❤️ Estado civil</div>', unsafe_allow_html=True)
  ms_key = st.session_state.get('marital-status', defaults['marital-status'])
  marital_status = st.selectbox("Estado civil", options=category_options['marital-status'], index=category_options['marital-status'].index(ms_key), help=FEATURE_DESCRIPTIONS['marital-status'])
  rel_key = st.session_state.get('relationship', defaults['relationship'])
  relationship = st.selectbox("Relación familiar", options=category_options['relationship'], index=category_options['relationship'].index(rel_key), help=FEATURE_DESCRIPTIONS['relationship'])

  st.markdown('<div class="section-title">🏦 Finanzas</div>', unsafe_allow_html=True)
  cg_key = float(st.session_state.get('capital-gain', defaults['capital-gain']))
  capital_gain = st.number_input("Ganancias de capital (USD)", min_value=0.0, value=cg_key, help=FEATURE_DESCRIPTIONS['capital-gain'])
  cl_key = float(st.session_state.get('capital-loss', defaults['capital-loss']))
  capital_loss = st.number_input("Pérdidas de capital (USD)", min_value=0.0, value=cl_key, help=FEATURE_DESCRIPTIONS['capital-loss'])

  predict_btn = st.button("🚀 Predecir ingreso", type="primary", use_container_width=True)

row = {
  'age': age, 'workclass': workclass, 'fnlwgt': fnlwgt,
  'education': education, 'education-num': education_num,
  'marital-status': marital_status, 'occupation': occupation,
  'relationship': relationship, 'race': race, 'sex': sex,
  'capital-gain': capital_gain, 'capital-loss': capital_loss,
  'hours-per-week': hours_per_week, 'native-country': native_country,
}

should_predict = predict_btn or st.session_state.get('run_prediction', False)
st.session_state.run_prediction = False

res_col1, res_col2 = st.columns([3, 2])

with res_col1:
  st.markdown("### 📋 Resumen de entrada")
  input_df = pd.DataFrame([row], columns=feature_names)
  styled = input_df.style.format(precision=0).set_table_attributes('style="font-size:0.85rem"')
  st.dataframe(styled, use_container_width=True, hide_index=True)

with res_col2:
  st.markdown("### 📊 Métricas del modelo")
  if test_metrics:
    m_cols = st.columns(3)
    metrics_display = [
      ('Accuracy', test_metrics.get('accuracy', 0), '🎯'),
      ('Precision', test_metrics.get('precision', 0), '✅'),
      ('Recall', test_metrics.get('recall', 0), '🔍'),
      ('F1-Score', test_metrics.get('f1', 0), '⚖️'),
      ('ROC AUC', test_metrics.get('roc_auc', 0), '📈'),
      ('Specificity', test_metrics.get('specificity', 0), '🎯'),
    ]
    for i, (mlabel, mval, emoji) in enumerate(metrics_display):
      with m_cols[i % 3]:
        st.markdown(f"""
          <div class="metric-card">
            <div class="metric-value">{emoji} {mval:.0%}</div>
            <div class="metric-label">{mlabel}</div>
          </div>
        """, unsafe_allow_html=True)

if should_predict:
  df = pd.DataFrame([row])
  for col in numeric_features:
    df[col] = pd.to_numeric(df[col], errors='coerce')
  for col in feature_names:
    df[col] = df[col].fillna(defaults[col])

  proba = float(model.predict_proba(df)[:, 1][0])
  pred = int(proba >= 0.5)
  label = label_map[pred]
  prob_pct = proba * 100
  bar_color = '#28a745' if pred == 1 else '#dc3545'
  bar_pct = prob_pct if pred == 1 else 100 - prob_pct

  st.markdown("---")
  pcol1, pcol2, pcol3 = st.columns([1, 2, 1])
  with pcol2:
    card_class = 'high' if pred == 1 else 'low'
    label_text = '>50K' if pred == 1 else '≤50K'
    st.markdown(f"""
      <div class="pred-card {card_class}">
        <div class="label">Predicción de ingreso</div>
        <div class="value">{label_text}</div>
        <div style="margin-top: 0.5rem; font-size: 0.95rem;">
          Probabilidad de >50K: <strong>{prob_pct:.1f}%</strong>
        </div>
        <div class="prob-bar">
          <div class="prob-bar-fill" style="width: {bar_pct}%; background: {bar_color};"></div>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #6c757d; margin-top: 0.2rem;">
          <span>≤50K</span>
          <span>>50K</span>
        </div>
      </div>
    """, unsafe_allow_html=True)

with st.expander("⚙️ Hiperparámetros del modelo", expanded=False):
  hp_cols = st.columns(4)
  param_labels = {
    'model__max_depth': 'Max Depth',
    'model__learning_rate': 'Learning Rate',
    'model__n_estimators': 'N Estimators',
    'model__subsample': 'Subsample',
    'model__colsample_bytree': 'Colsample',
    'model__min_child_weight': 'Min Child Weight',
    'model__gamma': 'Gamma',
    'model__reg_lambda': 'Reg Lambda',
  }
  for i, (pk, pv) in enumerate(best_params.items()):
    with hp_cols[i % 4]:
      st.markdown(f"""
        <div class="metric-card">
          <div class="metric-value" style="font-size:1rem;">{pv}</div>
          <div class="metric-label">{param_labels.get(pk, pk)}</div>
        </div>
      """, unsafe_allow_html=True)

st.markdown("""
  <div class="footer-info">
    <strong>Modelo:</strong> XGBoost · Dataset Adult Income (UCI) ·
    <strong>Pipeline:</strong> One-hot encoding + imputación ·
    <strong>Entrenado con:</strong> validación cruzada 5-fold + W&B sweeps
  </div>
""", unsafe_allow_html=True)
