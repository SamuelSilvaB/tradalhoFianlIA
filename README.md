# Rede Bayesiana — Desempenho Acadêmico

Aplicação didática de Redes Bayesianas para prever o resultado final de estudantes (Aprovação, Recuperação ou Reprovação) a partir de hábitos e histórico acadêmico.

O projeto cobre o pipeline completo: estrutura causal (DAG), aprendizado de parâmetros (CPDs), validação empírica com HillClimb + BIC, inferência exata, demonstração de independência condicional e recomendações por análise de sensibilidade.

Trabalho da disciplina de Inteligência Artificial.

## Estrutura

    .
    ├── gerar_dados.py         # gera a base sintética (3000 alunos)
    ├── rede_bayesiana.py      # demo principal (6 blocos)
    ├── consultar_aluno.py     # (opcional) input interativo
    ├── dados/estudantes.csv   # base gerada
    └── dag.png                # visualização da rede

A rede modela cinco características observáveis (Frequencia, HorasEstudo, Participacao, NotasAnteriores, Dificuldade) que influenciam um desempenho intermediário latente (DesempenhoIntermediario), que por sua vez determina o ResultadoFinal.

## Requisitos

Python 3.10+ e as dependências:

    pip install -r requirements.txt

Conteúdo do `requirements.txt`:

    pandas>=2.0
    numpy>=1.24
    matplotlib>=3.7
    networkx>=3.0
    pgmpy>=1.0

## Como rodar

1. Gere a base de dados (reprodutível, seed 42):

       python3 gerar_dados.py

2. Rode a demo principal:

       python3 rede_bayesiana.py

O arquivo `dag.png` é gerado automaticamente.

## O que a demo mostra

**Bloco 1 — Contexto.** Tamanho da base (3000 alunos, 7 variáveis).

**Bloco 2 — Validação da estrutura.** HillClimb + BIC descobre uma estrutura nos dados e compara com a hipótese de domínio. O valor típico de SHD (Structural Hamming Distance) é 5, ilustrando equivalência de Markov (arestas invertidas) e ótimos locais (arestas extras).

**Bloco 3 — CPD central.** Tabela P(ResultadoFinal | DesempenhoIntermediario) estimada com prior BDeu (equivalent_sample_size=10) para evitar probabilidades zero.

**Bloco 4 — Visualização.** DAG renderizado em `dag.png`.

**Bloco 5 — Independência condicional.** Compara P(Resultado | DI=Bom) com P(Resultado | DI=Bom, Freq=Baixa, Horas=Baixa). As distribuições são idênticas, provando numericamente que ResultadoFinal é condicionalmente independente dos pais dado DI.

**Bloco 6 — Recomendação.** Para dois perfis contrastantes, roda análise de sensibilidade sobre as variáveis acionáveis (Frequencia, HorasEstudo, Participacao) e ordena pelo ganho em P(Aprovação). Como essas variáveis são nós-raiz do DAG, condicionar equivale a intervir: a recomendação é uma estimativa causal.

## Consultar um aluno específico

Edite o dicionário no final do `rede_bayesiana.py`:

    perfil("Aluno consultado", {
        "Frequencia": "Media",
        "HorasEstudo": "Alta",
        "Participacao": "Baixa",
        "NotasAnteriores": "Regulares",
        "Dificuldade": "Baixa",
    })

Categorias válidas:

| Variável | Valores |
|---|---|
| Frequencia | Baixa, Media, Alta |
| HorasEstudo | Baixa, Media, Alta |
| Participacao | Baixa, Alta |
| NotasAnteriores | Ruins, Regulares, Boas |
| Dificuldade | Baixa, Alta |

Atenção: `Participacao` e `Dificuldade` não têm estado `"Media"`. Valores fora da lista causam `KeyError`.

Alternativa interativa:

    python3 consultar_aluno.py

## Métricas

Validação hold-out 80/20:

| Métrica | Valor |
|---|---|
| Acurácia | ~0.62 |
| Baseline aleatória | ~0.33 |
| Baseline maioria | ~0.44 |
| Log-loss | ~0.87 |
