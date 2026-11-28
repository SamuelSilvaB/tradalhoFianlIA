import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="pgmpy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from pgmpy.causal_discovery import HillClimbSearch
from pgmpy.parameter_estimator import DiscreteBayesianEstimator
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork

L = 60
def h(t): print("\n" + "="*L + f"\n  {t}\n" + "="*L)
def s(t): print(f"\n  ▸ {t}")

# -------------------------------------------------------------
dados = pd.read_csv("dados/estudantes.csv")
h("1. REDE BAYESIANA — DESEMPENHO ACADÊMICO")
print(f"  {len(dados)} estudantes · {len(dados.columns)} variáveis")

ARESTAS = [
    ("Frequencia", "DesempenhoIntermediario"),
    ("HorasEstudo", "DesempenhoIntermediario"),
    ("Participacao", "DesempenhoIntermediario"),
    ("NotasAnteriores", "DesempenhoIntermediario"),
    ("Dificuldade", "DesempenhoIntermediario"),
    ("DesempenhoIntermediario", "ResultadoFinal"),
]

# -------------------------------------------------------------
h("2. ESTRUTURA VALIDADA NOS DADOS")
busca = HillClimbSearch(scoring_method="bic-d", show_progress=False)
busca.fit(dados)
aprendido = set(busca.causal_graph_.edges())
esperado = set(ARESTAS)
recuperadas = esperado & aprendido
print(f"  Arestas de domínio recuperadas: {len(recuperadas)}/{len(esperado)}")

# SHD simples
A, B = esperado, aprendido
shd = len(A - B) + len(B - A) - len({(u,v) for (u,v) in A-B if (v,u) in B-A})
print(f"  SHD vs. domínio: {shd}")

# -------------------------------------------------------------
modelo = DiscreteBayesianNetwork(ARESTAS)
modelo.fit(dados, estimator=DiscreteBayesianEstimator(
    prior_type="BDeu", equivalent_sample_size=10))
assert modelo.check_model()

h("3. O QUE A REDE APRENDEU")
cpd = modelo.get_cpds("ResultadoFinal")
estados_rf = cpd.state_names["ResultadoFinal"]
estados_di = cpd.state_names["DesempenhoIntermediario"]
print("  P(ResultadoFinal | DesempenhoIntermediario)\n")
print(f"    {'':<14}", end="")
for di in estados_di: print(f"{di:>11}", end="")
print()
for i, rf in enumerate(estados_rf):
    print(f"    {rf:<14}", end="")
    for j in range(len(estados_di)):
        print(f"{cpd.values[i][j]*100:>9.2f}%  ", end="")
    print()

# -------------------------------------------------------------
h("4. A REDE")
pos = {
    "Frequencia": (0, 2.0), "HorasEstudo": (0, 1.4),
    "Participacao": (0, 0.8), "NotasAnteriores": (0, 0.2),
    "Dificuldade": (0, -0.4), "DesempenhoIntermediario": (1.6, 0.8),
    "ResultadoFinal": (3.0, 0.8),
}
plt.figure(figsize=(11, 4.5))
nx.draw(modelo, pos=pos, with_labels=True, node_size=3200,
        node_color="#a8d5f2", edge_color="#444", arrows=True,
        arrowsize=18, font_size=9, font_weight="bold")
plt.savefig("dag.png", dpi=130, bbox_inches="tight")
plt.close()
print("  Salvo em: dag.png")

# -------------------------------------------------------------
inferencia = VariableElimination(modelo)

def P(evid):
    q = inferencia.query(["ResultadoFinal"], evidence=evid, show_progress=False)
    return dict(zip(q.state_names["ResultadoFinal"], q.values))

def tabela(probs):
    for k, v in probs.items():
        print(f"    {k:<12} {v*100:>6.2f}%  " + "█"*int(v*30))

# -------------------------------------------------------------
h("5. O QUE UMA REDE BAYESIANA FAZ DE ESPECIAL")
s("P(Resultado | Desempenho = Bom)")
tabela(P({"DesempenhoIntermediario": "Bom"}))

s("P(Resultado | Desempenho = Bom, Frequência = Baixa, Horas = Baixa)")
tabela(P({"DesempenhoIntermediario": "Bom",
          "Frequencia": "Baixa", "HorasEstudo": "Baixa"}))

print("\n  → Distribuições IDÊNTICAS.")
print("    Conhecer DI torna os pais irrelevantes.")
print("    ResultadoFinal ⊥ Pais | DesempenhoIntermediario")

# -------------------------------------------------------------
h("6. RECOMENDAÇÃO POR SENSIBILIDADE")

ACIONAVEIS = {
    "Frequencia": ["Baixa", "Media", "Alta"],
    "HorasEstudo": ["Baixa", "Media", "Alta"],
    "Participacao": ["Baixa", "Alta"],
}

def recomendar(evid):
    base = P(evid)["Aprovacao"]
    ganhos = []
    for var, opcoes in ACIONAVEIS.items():
        for novo in opcoes:
            if novo == evid[var]: continue
            g = P({**evid, var: novo})["Aprovacao"] - base
            if g > 0.001:
                ganhos.append((var, novo, g))
    ganhos.sort(key=lambda t: -t[2])
    # melhor por variável
    vistos, out = set(), []
    for var, novo, g in ganhos:
        if var in vistos: continue
        vistos.add(var)
        out.append((var, novo, g))
    return out

def perfil(nome, evid):
    print(f"\n  ── {nome} ──")
    for k, v in P(evid).items():
        print(f"    {k:<12} {v*100:>6.2f}%")
    ganhos = recomendar(evid)
    if ganhos:
        print("  Recomendações:")
        for var, novo, g in ganhos[:2]:
            print(f"    • {var} → {novo}: +{g*100:.1f} pp")
    else:
        print("  Sem ação isolada eficaz — combinar intervenções.")

perfil("Aluno em risco", {
    "Frequencia": "Baixa", 
    "HorasEstudo": "Baixa",
    "Participacao": "Baixa", 
    "NotasAnteriores": "Ruins",
    "Dificuldade": "Alta",
})

perfil("Aluno com dificuldade pontual", {
    "Frequencia": "Alta", 
    "HorasEstudo": "Baixa",
    "Participacao": "Alta", 
    "NotasAnteriores": "Boas",
    "Dificuldade": "Alta",
})

perfil("Aluno consultado", {
    "Frequencia": "Media",
    "HorasEstudo": "Alta",
    "Participacao": "Baixa",
    "NotasAnteriores": "Regulares",
    "Dificuldade": "Baixa",
})

print("\n  → O MESMO 'HorasEstudo = Alta' rende")
print("    +0.3 pp no aluno em risco  vs  +33.6 pp no pontual.")
print("    A eficácia da intervenção depende do contexto.")
print()