import pandas as pd
import numpy as np
import os

os.makedirs("dados", exist_ok=True)

# Reprodutibilidade dos resultados
rng = np.random.default_rng(42)

QUANTIDADE = 3000

# 1. Gerando as características dos estudantes

frequencia = rng.choice(
    ["Baixa", "Media", "Alta"],
    QUANTIDADE,
    p=[0.20, 0.30, 0.50]
)

horas_estudo = rng.choice(
    ["Baixa", "Media", "Alta"],
    QUANTIDADE,
    p=[0.30, 0.40, 0.30]
)

participacao = rng.choice(
    ["Baixa", "Alta"],
    QUANTIDADE,
    p=[0.35, 0.65]
)

notas_anteriores = rng.choice(
    ["Ruins", "Regulares", "Boas"],
    QUANTIDADE,
    p=[0.25, 0.40, 0.35]
)

dificuldade = rng.choice(
    ["Baixa", "Alta"],
    QUANTIDADE,
    p=[0.65, 0.35]
)

# 2. Convertendo categorias em valores numéricos

mapa = {
    "Baixa": 0,
    "Media": 0.5,
    "Alta": 1,
    "Ruins": 0,
    "Regulares": 0.5,
    "Boas": 1
}

f = np.array([mapa[x] for x in frequencia])
h = np.array([mapa[x] for x in horas_estudo])
p = np.array([mapa[x] for x in participacao])
n = np.array([mapa[x] for x in notas_anteriores])

d = np.array([
    1 if x == "Alta" else 0
    for x in dificuldade
])

# 3. Calculando um indicador sintético de desempenho

pontuacao = (
    0.25 * f +
    0.20 * h +
    0.15 * p +
    0.30 * n +
    0.10 * (1 - d) +
    rng.normal(0, 0.08, QUANTIDADE)
)

# 4. Classificando o desempenho intermediário

desempenho = []

for valor in pontuacao:
    if valor < 0.40:
        desempenho.append("Ruim")
    elif valor < 0.70:
        desempenho.append("Regular")
    else:
        desempenho.append("Bom")

# 5. Gerando o resultado acadêmico final

resultado = []

probabilidades = {
    "Ruim": [0.75, 0.20, 0.05],
    "Regular": [0.20, 0.55, 0.25],
    "Bom": [0.05, 0.20, 0.75]
}

estados = [
    "Reprovacao",
    "Recuperacao",
    "Aprovacao"
]

for perfil in desempenho:
    resultado.append(
        rng.choice(
            estados,
            p=probabilidades[perfil]
        )
    )

# 6. Construindo o DataFrame

dados = pd.DataFrame({
    "Frequencia": frequencia,
    "HorasEstudo": horas_estudo,
    "Participacao": participacao,
    "NotasAnteriores": notas_anteriores,
    "Dificuldade": dificuldade,
    "DesempenhoIntermediario": desempenho,
    "ResultadoFinal": resultado
})

# 7. Salvando os dados

dados.to_csv(
    "dados/estudantes.csv",
    index=False
)

print("Base de dados criada!")
print(dados.head())
print("\nDistribuição dos resultados:")
print(dados["ResultadoFinal"].value_counts(normalize=True))
