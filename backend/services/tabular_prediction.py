"""Small supervised baseline driven by the active dataset's verified schema."""
def predict(schema, record, feature_plan):
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    target, features = feature_plan['target'], feature_plan['features']
    if not target or not features:
        raise ValueError('Specify one unambiguous target and at least one non-identifier feature.')
    path = schema['path']
    frame = pd.read_excel(path, nrows=20000) if path.lower().endswith('.xlsx') else pd.read_csv(path, nrows=20000)
    # Never train on the same entity, including its other encounters.
    keep = pd.Series(True, index=frame.index)
    for identifier in schema.get('id_columns', []):
        if identifier in frame and record.get(identifier) is not None:
            keep &= frame[identifier].astype(str) != str(record[identifier])
    frame = frame.loc[keep].dropna(subset=[target])
    if len(frame) < 20 or not 2 <= frame[target].nunique() <= 20:
        raise ValueError('Not enough independent labeled rows for a classification baseline.')
    features = [name for name in features if name in frame and frame[name].notna().any()]
    if not features:
        raise ValueError('No usable features remain after excluding identifiers and target columns.')
    numeric = [name for name in features if name in schema.get('numeric_columns', [])]
    categorical = [name for name in features if name not in numeric]
    x = frame[features].copy()
    query = pd.DataFrame([{name: record.get(name) for name in features}])
    for name in numeric:
        x[name] = pd.to_numeric(x[name], errors='coerce')
        query[name] = pd.to_numeric(query[name], errors='coerce')
    for name in categorical:
        x[name] = x[name].fillna('missing').astype(str)
        query[name] = query[name].fillna('missing').astype(str)
    transforms = []
    if numeric:
        transforms.append(('numeric', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), numeric))
    if categorical:
        transforms.append(('categorical', OneHotEncoder(handle_unknown='ignore'), categorical))
    estimator = LogisticRegression(max_iter=500, random_state=42) if frame[target].nunique() == 2 else DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42)
    model = Pipeline([('features', ColumnTransformer(transforms)), ('classifier', estimator)])
    model.fit(x, frame[target].astype(str))
    probabilities = model.predict_proba(query)[0]
    classes = model.named_steps['classifier'].classes_
    selected = int(probabilities.argmax())
    return {'target': target, 'prediction': str(classes[selected]), 'probability': float(probabilities[selected]),
            'class_probabilities': {str(label): float(value) for label, value in zip(classes, probabilities)},
            'model': type(estimator).__name__, 'training_rows': len(frame), 'feature_columns': features,
            'excluded_columns': feature_plan['excluded_columns'],
            'validation': 'Exploratory baseline; no held-out performance or calibrated probability has been established.'}
