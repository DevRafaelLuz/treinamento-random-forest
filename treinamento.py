from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import pickle

dados = pd.read_csv('bank.csv', sep=';')

dados_numericos = dados[['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']]
dados_categoricos = dados[['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']]
dados_classe = dados['y']

scaler = MinMaxScaler()
dados_numericos_normalizados = pd.DataFrame(
    scaler.fit_transform(dados_numericos),
    columns=dados_numericos.columns
)

dados_categoricos_normalizados = pd.get_dummies(dados_categoricos, prefix_sep='_', dtype=int)

dados_normalizados = dados_numericos_normalizados.join(dados_categoricos_normalizados, how='left')
dados_normalizados['y'] = dados_classe

pickle.dump({'data': dados_normalizados, 'scaler': scaler}, open('normalizador.pkl', 'wb'))

print(dados_normalizados.head(5))