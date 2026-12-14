#!/usr/bin/env python3
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import util


def load_data(matrix, target):
    X = pd.read_csv(matrix, index_col=0)
    y = pd.read_csv(target)
    if y.shape[1] == 2:
        y = y.set_index(y.columns[0])
        if not y.index.is_unique or set(y.index.astype(str)) != set(X.index.astype(str)):
            raise ValueError('IDs de X e y incompatíveis')
        y.index = y.index.astype(str)
        y = y.loc[X.index.astype(str)]
    elif y.shape[1] != 1:
        raise ValueError('y deve conter atividade ou ID e atividade')
    y = y.iloc[:, 0].to_numpy(dtype=float)
    if len(X) != len(y) or not X.index.is_unique or not np.isfinite(X.to_numpy(dtype=float)).all() or not np.isfinite(y).all():
        raise ValueError('Dados incompatíveis, IDs duplicados ou valores não finitos')
    return X, y


def metrics(y, pred, suffix):
    return {f'R2_{suffix}': r2_score(y,pred), f'RMSE_{suffix}': float(np.sqrt(mean_squared_error(y,pred))), f'MAE_{suffix}': mean_absolute_error(y,pred)}


def main():
    p = argparse.ArgumentParser()
    for arg in ['matrix-train','y-train','matrix-test','y-test','regressors']:
        p.add_argument('--'+arg, required=True)
    p.add_argument('--output', default='results_hKMO')
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--mapping', default=str(Path(__file__).with_name('model_mapping.json')))
    a = p.parse_args()
    X,y = load_data(a.matrix_train,a.y_train)
    Xt,yt = load_data(a.matrix_test,a.y_test)
    if set(X.columns) != set(Xt.columns): raise ValueError('Descritores de treino e teste diferentes')
    Xt = Xt.loc[:,X.columns]
    if set(X.index.astype(str)) & set(Xt.index.astype(str)):
        raise ValueError('IDs de treino e teste sobrepostos; use IDs moleculares originais')
    out = Path(a.output); out.mkdir(parents=True,exist_ok=True)
    config = json.loads(Path(a.regressors).read_text())
    mapping = util.import_model_mapping(a.mapping)
    inner = KFold(5,shuffle=True,random_state=42)
    outer = KFold(5,shuffle=True,random_state=43)
    rows=[]; failures={}
    for name,cfg in config.items():
        start=time.perf_counter()
        print(f'Executando {name}',flush=True)
        try:
            model = util.import_sklearn_model(name,mapping)()
            if cfg.get('scale',1): model=Pipeline([('scaler',StandardScaler()),(name,model)])
            grid={k:util.parse_parameter_value(v) for k,v in cfg['parameters'].items()}
            search=GridSearchCV(model,grid,cv=inner,scoring='neg_root_mean_squared_error',n_jobs=a.jobs,error_score='raise')
            pred_cv=cross_val_predict(search,X,y,cv=outer,n_jobs=1)
            search.fit(X,y)
            pred=search.predict(X); pred_test=search.predict(Xt)
            row={'model':name,'best_params':search.best_params_, 'grid_RMSE':-search.best_score_, **metrics(y,pred,'train'), **metrics(y,pred_cv,'nested_cv'), **metrics(yt,pred_test,'test'), 'seconds':time.perf_counter()-start}
            joblib.dump(search.best_estimator_,out/f'{name}.joblib')
            pd.DataFrame(search.cv_results_).to_csv(out/f'{name}_grid.csv',index=False)
            pd.DataFrame({'ID':X.index,'experimental':y,'train_prediction':pred,'nested_cv_prediction':pred_cv}).to_csv(out/f'{name}_train.csv',index=False)
            pd.DataFrame({'ID':Xt.index,'experimental':yt,'prediction':pred_test}).to_csv(out/f'{name}_test.csv',index=False)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
            (out/'metrics.json').write_text(json.dumps(rows,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))
            print(row,flush=True)
        except Exception as e:
            failures[name]=str(e); (out/'errors.json').write_text(json.dumps(failures,indent=2)); print(f'ERRO {name}: {e}',flush=True)
    if failures: raise SystemExit('Alguns modelos falharam; consulte errors.json')

if __name__=='__main__': main()
