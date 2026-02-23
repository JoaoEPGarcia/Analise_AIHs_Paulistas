# ==============================================================================
# importacoes gerais
# ==============================================================================
import pandas as pd  
import glob          
import plotly.express as px
import urllib.request
import json
import os 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm # NOVO: O melhor motor estatístico para séries temporais!

# =========================================================================
# parte 1: leitura e organização dos arquivos csv
# ==============================================================================
print(" iniciando o processamento dos arquivos csv")
caminho_pasta = '.'
todos_arquivos_csv = glob.glob(os.path.join(caminho_pasta, "*.csv"))

arquivos_csv = [arq for arq in todos_arquivos_csv if os.path.basename(arq).startswith(('Jan-', 'Mai-', 'Set-'))]

if len(arquivos_csv) == 0:
    print("Nenhum mini dataset encontrado, verifique seu diretorio.")
else:
    def ordem_cronologica(caminho_arquivo):
        nome = os.path.basename(caminho_arquivo).replace('.csv', '')
        ano = int(nome[-4:]) 
        periodo = nome[:-4]  
        pesos = {"Jan-Abr": 1, "Mai-Ago": 2, "Set-Dez": 3}
        return (ano, pesos.get(periodo, 99))

    arquivos_csv.sort(key=ordem_cronologica)
    lista_de_dados = []

    for arquivo in arquivos_csv:
        nome_arquivo = os.path.basename(arquivo)
        nome_periodo = nome_arquivo.replace('.csv', '')
        
        try:
            tabela = pd.read_csv(arquivo, sep=';', encoding='utf-8', skiprows=3, na_values=['-', ' - '])
        except UnicodeDecodeError:
            tabela = pd.read_csv(arquivo, sep=';', encoding='latin1', skiprows=3, na_values=['-', ' - '])
        
        nome_col_cidade = tabela.columns[0] 
        indices_total = tabela[tabela[nome_col_cidade] == 'Total'].index
        if len(indices_total) > 0:
            tabela = tabela.iloc[:indices_total[0]].copy()
            
        tabela = tabela.rename(columns={tabela.columns[0]: 'Município', tabela.columns[1]: nome_periodo})
        tabela = tabela.set_index('Município')
        lista_de_dados.append(tabela)

    dados_juntos = pd.concat(lista_de_dados, axis=1).reset_index()
    dados_juntos.to_csv('dataset_completo_cronologico.csv', index=False, encoding='utf-8', sep=';')
    print(" dados organizados ")

# =============================================================================
# parte 2: modelo estatistico da serie temporal ( metodo discutido no pdf)
# ==============================================================================
print(" Calculando a Série Temporal interrompida com sazonalidade")

df = pd.read_csv('dataset_completo_cronologico.csv', sep=';', encoding='utf-8')
totais_historicos = df.drop(columns=['Município']).sum()

dados_modelo = pd.DataFrame({'Periodo': totais_historicos.index, 'AIH_Real': totais_historicos.values})

# Engenharia de Variáveis (Tendência e Quebra Estrutural)
dados_modelo['const'] = 1.0 
dados_modelo['t'] = np.arange(1, len(dados_modelo) + 1)
dados_modelo['Ano'] = dados_modelo['Periodo'].str[-4:].astype(int)
dados_modelo['COVID'] = dados_modelo['Ano'].apply(lambda x: 1 if 2020 <= x <= 2022 else 0)
dados_modelo['PosCOVID'] = dados_modelo['Ano'].apply(lambda x: 1 if x >= 2023 else 0)

# Sazonalidade 
dados_modelo['Is_Mai_Ago'] = dados_modelo['Periodo'].apply(lambda x: 1 if 'Mai-Ago' in x else 0)
dados_modelo['Is_Set_Dez'] = dados_modelo['Periodo'].apply(lambda x: 1 if 'Set-Dez' in x else 0)

# Treinar o Modelo com o Statsmodels 
variaveis_x = ['const', 't', 'COVID', 'PosCOVID', 'Is_Mai_Ago', 'Is_Set_Dez']
X_treino = dados_modelo[variaveis_x]
y_treino = dados_modelo['AIH_Real']

modelo_stats = sm.OLS(y_treino, X_treino).fit()

# Gerar o Futuro
quadrimestres = ['Jan-Abr', 'Mai-Ago', 'Set-Dez']
ultimo_quad = dados_modelo['Periodo'].iloc[-1][:-4]
ano_atual = int(dados_modelo['Periodo'].iloc[-1][-4:])
indice_quad_atual = quadrimestres.index(ultimo_quad)

periodos_futuros = []
for _ in range(12):
    indice_quad_atual += 1
    if indice_quad_atual > 2:
        indice_quad_atual = 0
        ano_atual += 1
    periodos_futuros.append(f"{quadrimestres[indice_quad_atual]}{ano_atual}")

dados_futuros = pd.DataFrame({'Periodo': periodos_futuros})
dados_futuros['const'] = 1.0 # CORREÇÃO: Adicionamos a constante no futuro também!
dados_futuros['t'] = np.arange(dados_modelo['t'].max() + 1, dados_modelo['t'].max() + 13)
dados_futuros['Ano'] = dados_futuros['Periodo'].str[-4:].astype(int)
dados_futuros['COVID'] = 0 
dados_futuros['PosCOVID'] = 1
dados_futuros['Is_Mai_Ago'] = dados_futuros['Periodo'].apply(lambda x: 1 if 'Mai-Ago' in x else 0)
dados_futuros['Is_Set_Dez'] = dados_futuros['Periodo'].apply(lambda x: 1 if 'Set-Dez' in x else 0)

# Previsão e Intervalo de Confiança
X_futuro = dados_futuros[variaveis_x]
previsoes_obj = modelo_stats.get_prediction(X_futuro)
intervalos = previsoes_obj.summary_frame(alpha=0.05) # alpha=0.05 significa 95% de confiança

dados_futuros['AIH_Projetado'] = intervalos['mean']
dados_futuros['Limite_Inferior'] = intervalos['obs_ci_lower']
dados_futuros['Limite_Superior'] = intervalos['obs_ci_upper']

# ==============================================================================
# parte 3: grafico final + projecao
# =========================================================================
print(" desenhando o gráfico com margem de incerteza")

sns.set_theme(style="darkgrid", palette="deep")
plt.figure(figsize=(18, 8))

# 1. Histórico
plt.plot(dados_modelo['Periodo'], dados_modelo['AIH_Real'], marker='o', linewidth=3, color='#1f77b4', label='AIH Histórico')

# 2. Projeção 
linha_proj_x = [dados_modelo['Periodo'].iloc[-1]] + dados_futuros['Periodo'].tolist()
linha_proj_y = [dados_modelo['AIH_Real'].iloc[-1]] + dados_futuros['AIH_Projetado'].tolist()
plt.plot(linha_proj_x, linha_proj_y, marker='o', linestyle='--', linewidth=3, color='#ff7f0e', label='Projeção (Tendência + Sazonalidade)')

# 3. A Sombra do Intervalo de Confiança
limite_inf = [dados_modelo['AIH_Real'].iloc[-1]] + dados_futuros['Limite_Inferior'].tolist()
limite_sup = [dados_modelo['AIH_Real'].iloc[-1]] + dados_futuros['Limite_Superior'].tolist()
plt.fill_between(linha_proj_x, limite_inf, limite_sup, color='#ff7f0e', alpha=0.2, label='Intervalo de Confiança (95%)')

# Destaque Pandemia
plt.axvspan(dados_modelo[dados_modelo['Ano'] == 2020]['Periodo'].iloc[0], 
            dados_modelo[dados_modelo['Ano'] == 2022]['Periodo'].iloc[-1], 
            color='red', alpha=0.15, label='Pandemia (COVID-19)')

# Divisória do Futuro
plt.axvline(x=dados_modelo['Periodo'].iloc[-1], color='purple', linestyle=':', linewidth=2)
plt.text(dados_modelo['Periodo'].iloc[-1], plt.ylim()[1]*0.95, ' Projeção Futura', color='purple', fontsize=12)

plt.title('Projeção de AIHs (SP) com Sazonalidade e Intervalo de Confiança', fontsize=18, fontweight='bold', pad=20)
plt.xlabel('Quadrimestres e Anos', fontsize=14)
plt.ylabel('Número Total de Internações (AIH)', fontsize=14)
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.legend(loc='lower left', fontsize=12)
plt.tight_layout()
plt.savefig('grafico_serie_temporal.png', dpi=300, bbox_inches='tight')
print(" pronto! a abrir o gráfico.")
plt.show()

# ==============================================================================
# parte 4: dados adicionais e insights
# ==============================================================================


# 1. Carregar os dados
df = pd.read_csv('dataset_completo_cronologico.csv', sep=';', encoding='utf-8')
df['id_ibge'] = df['Município'].astype(str).str[:6]

# 2. Isolar as colunas
colunas_2019 = [col for col in df.columns if '2019' in col]
colunas_pandemia = [col for col in df.columns if '2020' in col or '2021' in col]
colunas_2023 = [col for col in df.columns if '2023' in col]

# 3. Calcular o volume de internações
df['pre_pandemia'] = df[colunas_2019].fillna(0).sum(axis=1)
df['durante_pandemia'] = df[colunas_pandemia].fillna(0).sum(axis=1) / 2 
df['pos_pandemia'] = df[colunas_2023].fillna(0).sum(axis=1)

print(" importando o mapa de fronteiras do Estado de SP...")
# 4. Carregar o GeoJSON
url_geojson = 'https://raw.githubusercontent.com/tbrugz/geodata-br/master/geojson/geojs-35-mun.json'
with urllib.request.urlopen(url_geojson) as response:
    sp_geojson = json.load(response)

for feature in sp_geojson['features']:
    feature['properties']['id_6_digitos'] = feature['properties']['id'][:6]

# 5. O Truque da Escala de Cores: Achar o valor máximo absoluto entre os 3 períodos
# Assim o vermelho escuro significa a mesma quantidade nos 3 mapas!
maximo_global = max(df['pre_pandemia'].max(), df['durante_pandemia'].max(), df['pos_pandemia'].max())

# Dicionário com as colunas e os títulos dos arquivos
etapas = {
    'pre_pandemia': '1_Mapa_Pre_Pandemia_2019',
    'durante_pandemia': '2_Mapa_Pandemia_2020_2021',
    'pos_pandemia': '3_Mapa_Pos_Pandemia_2023'
}

print(" plotando os 3 heatmaps")

# 6. Gerar e Salvar cada mapa individualmente
for coluna, nome_arquivo in etapas.items():
    fig = px.choropleth(
        df,
        geojson=sp_geojson,
        locations='id_ibge',
        featureidkey="properties.id_6_digitos",
        color=coluna,
        color_continuous_scale="YlOrRd",
        range_color=(0, maximo_global), 
        title=nome_arquivo.replace('_', ' ') 
    )
    
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(margin={"r":0,"t":50,"l":0,"b":0})
    
    caminho_imagem = f"{nome_arquivo}.png"
    fig.write_image(caminho_imagem, width=1920, height=1080)
    print(f" salvo com sucesso: {caminho_imagem}")