"""
Prova de Exame Final - Ciência de Dados
Borracharia Via Rápida

Script completo para:
1. Diagnóstico dos dados;
2. Limpeza e preparação;
3. Estatística descritiva e teste de hipótese;
4. Classificação, diagnóstico e ajuste do modelo.

Execute com:
    python prova_ciencia_dados.py

Dependências:
    pip install pandas numpy scipy scikit-learn
"""

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# ETAPA 1 - DADOS BRUTOS E DIAGNÓSTICO
# ============================================================


def carregar_dados():
    """Reconstrói a tabela bruta fornecida no enunciado."""
    dados = [
        [1001, "2026-03-04", "Troca de Pneu", "Pirelli", "480.90", 9, 15200, "Pix", "Concluido", 0],
        [1002, "2026-05-19", "Alinhamento e Balanceamento", "Michelin", "150.00", 7, 42500, "Cartao de Credito", "Concluido", 0],
        [1003, "2026-01-22", "Conserto de Furo", "Goodyear", "60.50", 5, 61800, "Dinheiro", "Concluido", 1],
        [1003, "2026-01-22", "Conserto de Furo", "Goodyear", "60.50", 5, 61800, "Dinheiro", "Concluido", 1],
        [1005, "2026-07-02", "troca de pneu", "Continental", "510.30", 3, 78900, "Pix", "Em andamento", 1],
        [1006, "2026-02-14", "Balanceamento", "Firestone", "90.00", np.nan, 33100, "Boleto", "Concluido", 0],
        [1007, "2026-06-30", "Troca de Pneu", "Pirelli", "495.70", 22, 5400, "Cartao de Credito", "Concluido", 0],
        [1008, "2026-04-11", "Conserto de Furo", "Michelin", "55.00", 4, 89200, "Pix", "Cancelado", 1],
        [1009, "2026-08-09", "ALINHAMENTO E BALANCEAMENTO", "Goodyear", "145.00", 8, 21700, "Dinheiro", "Concluido", 0],
        [1010, "2026-03-27", "Troca de Pneu", "Continental", "525.40", 2, 95300, "Cartao de Credito", "Em andamento", 1],
        [1011, "2026-07-18", "Conserto de Furo", "Firestone", "R$ 58,90", 6, 47600, "Pix", "Concluido", 0],
        [1012, "09/05/2026", "Troca de Pneu", "Pirelli", "490.00", 3, 71200, "Boleto", "Concluido", 1],
        [1013, "2026-02-02", "Balanceamento", "Michelin", "85.00", 9, 18900, "Pix", "Concluido", 0],
        [1014, "2026-06-05", "conserto de furo", "Goodyear", "62.30", 5, 58400, "Dinheiro", "Concluido", 1],
    ]

    colunas = [
        "id_servico",
        "data_servico",
        "tipo_servico",
        "marca_pneu",
        "valor_servico",
        "profundidade_sulco_mm",
        "km_rodado",
        "forma_pagamento",
        "status",
        "vai_precisar_troca_em_90_dias",
    ]

    return pd.DataFrame(dados, columns=colunas)


def diagnosticar_dados(df):
    """Imprime o diagnóstico solicitado na Etapa 1."""
    print("\n" + "=" * 70)
    print("ETAPA 1 - DIAGNÓSTICO")
    print("=" * 70)
    print(f"Quantidade de linhas brutas: {len(df)}")
    print(f"Quantidade de linhas duplicadas: {df.duplicated().sum()}")

    impossiveis = df[df["profundidade_sulco_mm"] > 12]
    print("\nRegistros com profundidade logicamente impossível:")
    print(impossiveis[["id_servico", "profundidade_sulco_mm"]].to_string(index=False))
    print(
        "\nJustificativa: a profundidade de sulco de um pneu de passeio "
        "não deve ser superior a aproximadamente 12 mm."
    )


# ============================================================
# ETAPA 2 - LIMPEZA E PREPARAÇÃO
# ============================================================


def converter_moeda(valor):
    """Converte valores brasileiros e decimais para float."""
    texto = str(valor).strip()
    texto = texto.replace("R$", "").replace(" ", "")

    # Valores como R$ 58,90.
    if "," in texto:
        texto = texto.replace(".", "")
        texto = texto.replace(",", ".")

    return float(texto)


def remover_duplicatas(df):
    return df.drop_duplicates().copy()


def padronizar_tipo_servico(df):
    df = df.copy()

    mapa = {
        "troca de pneu": "Troca de Pneu",
        "conserto de furo": "Conserto de Furo",
        "balanceamento": "Balanceamento",
        "alinhamento e balanceamento": "Alinhamento e Balanceamento",
    }

    df["tipo_servico"] = (
        df["tipo_servico"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(mapa)
    )

    return df


def converter_valores(df):
    df = df.copy()
    df["valor_servico"] = df["valor_servico"].apply(converter_moeda)
    return df


def padronizar_datas(df):
    df = df.copy()

    def converter_data(valor):
        texto = str(valor)
        if "/" in texto:
            return pd.to_datetime(texto, format="%d/%m/%Y")
        return pd.to_datetime(texto, format="%Y-%m-%d")

    df["data_servico"] = df["data_servico"].apply(converter_data)
    return df


def tratar_profundidade(df):
    df = df.copy()

    # Decisão adotada: corrigir 22 mm para o limite plausível de 12 mm.
    df.loc[df["profundidade_sulco_mm"] > 12, "profundidade_sulco_mm"] = 12

    # O valor ausente é preenchido pela mediana do tipo de serviço.
    mediana_por_tipo = (
        df.groupby("tipo_servico")["profundidade_sulco_mm"]
        .transform("median")
    )

    df["profundidade_sulco_mm"] = (
        df["profundidade_sulco_mm"]
        .fillna(mediana_por_tipo)
        .fillna(df["profundidade_sulco_mm"].median())
    )

    return df


def limpar_dados(df):
    df_limpo = remover_duplicatas(df)
    df_limpo = padronizar_tipo_servico(df_limpo)
    df_limpo = converter_valores(df_limpo)
    df_limpo = padronizar_datas(df_limpo)
    df_limpo = tratar_profundidade(df_limpo)
    return df_limpo


def mostrar_resultado_limpeza(df_limpo):
    print("\n" + "=" * 70)
    print("ETAPA 2 - LIMPEZA E PREPARAÇÃO")
    print("=" * 70)
    print(f"Quantidade de linhas após remover duplicatas: {len(df_limpo)}")
    print("\nValores ausentes após a limpeza:")
    print(df_limpo.isna().sum().to_string())
    print("\nTipos de serviço padronizados:")
    print(sorted(df_limpo["tipo_servico"].unique()))
    print("\nDados limpos:")
    print(df_limpo.to_string(index=False))


# ============================================================
# ETAPA 3 - ESTATÍSTICA DESCRITIVA E INFERÊNCIA
# ============================================================


def estatistica_e_teste(df_limpo):
    print("\n" + "=" * 70)
    print("ETAPA 3 - ESTATÍSTICA DESCRITIVA E INFERÊNCIA")
    print("=" * 70)

    valores = df_limpo["valor_servico"]

    media = valores.mean()
    mediana = valores.median()
    desvio_padrao = valores.std()

    print(f"Média do valor_servico: R$ {media:.2f}")
    print(f"Mediana do valor_servico: R$ {mediana:.2f}")
    print(f"Desvio-padrão do valor_servico: R$ {desvio_padrao:.2f}")

    grupo_troca = df_limpo.loc[
        df_limpo["tipo_servico"] == "Troca de Pneu",
        "valor_servico",
    ]

    grupo_outros = df_limpo.loc[
        df_limpo["tipo_servico"] != "Troca de Pneu",
        "valor_servico",
    ]

    teste = stats.ttest_ind(
        grupo_troca,
        grupo_outros,
        equal_var=False,
    )

    print("\nComparação dos grupos:")
    print(f"Quantidade de Troca de Pneu: {len(grupo_troca)}")
    print(f"Média de Troca de Pneu: R$ {grupo_troca.mean():.2f}")
    print(f"Quantidade dos demais serviços: {len(grupo_outros)}")
    print(f"Média dos demais serviços: R$ {grupo_outros.mean():.2f}")
    print(f"Estatística t: {teste.statistic:.4f}")
    print(f"Valor-p: {teste.pvalue:.12g}")

    alpha = 0.05
    if teste.pvalue < alpha:
        print(
            "Conclusão: rejeitamos H0. Há evidência de diferença "
            "estatisticamente significativa entre as médias."
        )
    else:
        print(
            "Conclusão: não rejeitamos H0. Não há evidência suficiente "
            "de diferença entre as médias."
        )


# ============================================================
# ETAPA 4 - MODELAGEM E AVALIAÇÃO
# ============================================================


def avaliar_modelo(nome, modelo, X_treino, X_teste, y_treino, y_teste):
    modelo.fit(X_treino, y_treino)

    previsoes_treino = modelo.predict(X_treino)
    previsoes_teste = modelo.predict(X_teste)

    acuracia_treino = accuracy_score(y_treino, previsoes_treino)
    acuracia_teste = accuracy_score(y_teste, previsoes_teste)
    precisao = precision_score(y_teste, previsoes_teste, zero_division=0)
    recall = recall_score(y_teste, previsoes_teste, zero_division=0)
    f1 = f1_score(y_teste, previsoes_teste, zero_division=0)
    matriz = confusion_matrix(y_teste, previsoes_teste)

    print("\n" + "-" * 70)
    print(nome)
    print("-" * 70)
    print(f"Acurácia no treino: {acuracia_treino:.3f}")
    print(f"Acurácia no teste: {acuracia_teste:.3f}")
    print(f"Precisão no teste: {precisao:.3f}")
    print(f"Recall no teste: {recall:.3f}")
    print(f"F1-score no teste: {f1:.3f}")
    print("Matriz de confusão:")
    print(matriz)

    return {
        "acuracia_treino": acuracia_treino,
        "acuracia_teste": acuracia_teste,
        "precisao": precisao,
        "recall": recall,
        "f1": f1,
        "matriz": matriz,
    }


def modelagem(df_limpo):
    print("\n" + "=" * 70)
    print("ETAPA 4 - MODELAGEM, DIAGNÓSTICO E AJUSTE")
    print("=" * 70)

    # O enunciado determina estas duas preditoras.
    X = df_limpo[["valor_servico", "km_rodado"]]
    y = df_limpo["vai_precisar_troca_em_90_dias"]

    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    print(f"Registros de treino: {len(X_treino)}")
    print(f"Registros de teste: {len(X_teste)}")

    modelo_inicial = DecisionTreeClassifier(random_state=42)
    resultado_inicial = avaliar_modelo(
        "MODELO INICIAL",
        modelo_inicial,
        X_treino,
        X_teste,
        y_treino,
        y_teste,
    )

    diferenca = (
        resultado_inicial["acuracia_treino"]
        - resultado_inicial["acuracia_teste"]
    )

    print("\nDiagnóstico:")
    if diferenca > 0.15:
        print("Há indício de overfitting.")
    elif (
        resultado_inicial["acuracia_treino"] < 0.70
        and resultado_inicial["acuracia_teste"] < 0.70
    ):
        print("Há indício de underfitting.")
    else:
        print("O modelo está razoavelmente bem ajustado nesta divisão.")

    print(
        "Observação: a base possui somente 13 registros, portanto as métricas "
        "devem ser interpretadas com cautela."
    )

    # Ajuste: limitar a complexidade da árvore.
    modelo_ajustado = DecisionTreeClassifier(
        max_depth=2,
        min_samples_leaf=2,
        random_state=42,
    )

    resultado_ajustado = avaliar_modelo(
        "MODELO AJUSTADO",
        modelo_ajustado,
        X_treino,
        X_teste,
        y_treino,
        y_teste,
    )

    diferenca_teste = (
        resultado_ajustado["acuracia_teste"]
        - resultado_inicial["acuracia_teste"]
    )

    print("\nComparação após o ajuste:")
    if diferenca_teste > 0:
        print("A acurácia de teste melhorou.")
    elif diferenca_teste < 0:
        print("A acurácia de teste piorou.")
    else:
        print("A acurácia de teste ficou praticamente igual.")

    print(
        "\nMétrica prioritária para o negócio: recall. "
        "Um falso negativo representa deixar de contactar um cliente que "
        "realmente poderá precisar de troca de pneu."
    )


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================


def main():
    df_bruto = carregar_dados()

    diagnosticar_dados(df_bruto)

    df_limpo = limpar_dados(df_bruto)
    mostrar_resultado_limpeza(df_limpo)

    # Também salva uma cópia da tabela limpa para conferência.
    df_limpo.to_csv("dados_limpos.csv", index=False)
    print("\nArquivo dados_limpos.csv salvo com sucesso.")

    estatistica_e_teste(df_limpo)
    modelagem(df_limpo)


if __name__ == "__main__":
    main()
