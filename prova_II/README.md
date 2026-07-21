## 1. Modelagem ACD (Activity Cycle Diagram)

A criação da modelagem foi estabelecida em dois caminhos paralelos, de acordo com a categoria da aeronave.

### Fluxo Operacional (Exemplo: Aeronaves do Tipo P)
1. **Horário Chegada P**: As aeronaves chegam ao espaço aéreo do aeroporto.
2. **Fila Pouso P**: Entram na fila de aproximação (órbita no ar), aguardando liberação da pista pelo controle de tráfego.
3. **Pouso P (40 min)**: Realização do procedimento de pouso.
4. **Fila Desemb P**: Aguardam liberação de uma plataforma de embarque/desembarque.
5. **Desembarque P (20 min)**: Desembarque de passageiros e bagagens.
6. **Fila Hangar P**: Aguardam liberação de um hangar para manutenção/preparo.
7. **Hangar P (Preparo - 35 min)**: Manutenção preventiva e preparação para a próxima perna de voo.
8. **Fila Embarque P**: Aguardam disponibilidade de plataforma para embarque.
9. **Embarque P (30 min)**: Embarque de novos passageiros.
10. **Fila Decolagem P**: Fila no solo aguardando autorização e pista de decolagem.
11. **Decolagem P (40 min)**: Corrida de decolagem e descolagem.
12. **Saída do Sistema P**: A aeronave deixa a zona do aeroporto rumo ao destino.

*Nota: O fluxo das aeronaves do tipo **G** é análogo, porém com tempos operacionais ajustados (Pouso: 60 min, Desembarque: 40 min, Hangar: 70 min, Embarque: 60 min, Decolagem: 60 min).*

### Recursos Escassos e Concorrência
Os recursos críticos do sistema são:
* **Pistas Pequenas (`pistas_p`)** e **Pistas Grandes (`pistas_g`)**: Recurso exclusivo de cada tipo de aeronave.
* **Hangares de Preparação (`hangares`)** e **Plataformas (`plataformas`)**: Recursos compartilhados onde aeronaves P e G concorrem diretamente.

---

## 2. Implementação Computacional

A simulação a eventos discretos foi desenvolvida em Python (`SimPy`). O código-fonte e o notebook interativo podem ser acessados em:
* **[prova_II/aeroporto.ipynb](https://github.com/luiz2801/simulacao_discreta/tree/main/prova_II/aeroporto.ipynb)**

---

## 🔍 3. Metodologia de Otimização: Grid Search & Greedy Approach

Para ir além da avaliação de cenários manuais, implementamos uma exploração automatizada do espaço de soluções (**Grid Search**):

1. **Geração de Combinações**: Utilizando produto cartesiano (`itertools.product`), foram testadas ampliações combinadas para todos os 4 recursos (`pistas_p`, `pistas_g`, `hangares`, `plataformas`).
2. **Restrição Orçamentária**: Definido um orçamento máximo de **USD $1.500.000**. Combinações que ultrapassavam esse limite foram descartadas antes da simulação (resultando em 31 cenários viáveis).
3. **Métrica de Custo-Benefício**: Calculou-se o retorno operacional ajustado pelo custo investido:
   $$\text{Custo-Benefício} = \frac{\text{Minutos de Fila Reduzidos}}{\frac{\text{Custo Adicional (USD)}}{1000}}$$
4. **Seleção de Cenários (Greedy)**: O algoritmo preservou os cenários manuais e incorporou os **TOP 10 melhores cenários** classificados pela maior taxa de Custo-Benefício.

---

## 4. Relatório Comparativo de Cenários

### Tabela 1: Resumo Executivo e Custo-Benefício

| Cenário | $P_P$ | $P_G$ | Han | Plat | Custo Add | Sim Time | Redução Sim | Espera Fila | Redução Fila | Custo-Ben (min/$1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mais_uma_pista_p / P3_G1_H3_Pl5** | 3 | 1 | 3 | 5 | $500k | 3270 min | 0.00% | 1410.32 min | 31.85% | **1.32** |
| **P3_G2_H3_Pl5** | 3 | 2 | 3 | 5 | $1,400k | 2060 min | 37.00% | 396.89 min | 80.82% | **1.19** |
| **mais_uma_pista_g / P2_G2_H3_Pl5** | 2 | 2 | 3 | 5 | $900k | 3020 min | 7.65% | 1054.95 min | 49.03% | **1.13** |
| **P3_G2_H4_Pl5** | 3 | 2 | 4 | 5 | $1,500k | 2060 min | 37.00% | 395.43 min | 80.89% | **1.12** |
| **P3_G1_H4_Pl5** | 3 | 1 | 4 | 5 | $600k | 3270 min | 0.00% | 1411.26 min | 31.81% | **1.10** |
| **P2_G2_H4_Pl5** | 2 | 2 | 4 | 5 | $1,000k | 3020 min | 7.65% | 1054.73 min | 49.04% | **1.01** |
| **P4_G1_H3_Pl5** | 4 | 1 | 3 | 5 | $1,000k | 3270 min | 0.00% | 1122.61 min | 45.76% | **0.95** |
| **P3_G1_H5_Pl5** | 3 | 1 | 5 | 5 | $700k | 3270 min | 0.00% | 1411.26 min | 31.81% | **0.94** |
| **P2_G2_H5_Pl5** | 2 | 2 | 5 | 5 | $1,100k | 3020 min | 7.65% | 1054.73 min | 49.04% | **0.92** |
| **P4_G1_H4_Pl5** | 4 | 1 | 4 | 5 | $1,100k | 3270 min | 0.00% | 1122.39 min | 45.77% | **0.86** |
| **cenario_base** | 2 | 1 | 3 | 5 | $0 | 3270 min | 0.00% | 2069.56 min | 0.00% | **0.00** |
| **mais_um_hangar** | 2 | 1 | 4 | 5 | $100k | 3270 min | 0.00% | 2070.38 min | -0.04% | **0.00** |
| **mais_uma_plataforma** | 2 | 1 | 3 | 6 | $350k | 3270 min | 0.00% | 2069.60 min | 0.00% | **0.00** |

---

### Tabela 2: Tempo Médio de Fila Detalhado por Etapa (em minutos)

| Cenário | Pouso P | Pouso G | Desemb | Hangar | Embarq | Decol P | Decol G |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mais_uma_pista_p / P3_G1_H3_Pl5** | 147.68 | 457.30 | 0.10 | 0.59 | 0.10 | 176.04 | 628.52 |
| **P3_G2_H3_Pl5** | 147.21 | 34.85 | 0.38 | 2.97 | 0.65 | 173.87 | 36.96 |
| **mais_uma_pista_g / P2_G2_H3_Pl5** | 424.16 | 34.11 | 0.00 | 1.06 | 0.10 | 558.67 | 36.85 |
| **P3_G2_H4_Pl5** | 147.68 | 35.11 | 0.35 | 0.02 | 0.26 | 175.85 | 36.15 |
| **P3_G1_H4_Pl5** | 147.88 | 457.30 | 0.10 | 0.00 | 0.15 | 175.84 | 630.00 |
| **P2_G2_H4_Pl5** | 424.83 | 35.11 | 0.00 | 0.00 | 0.17 | 558.07 | 36.56 |
| **P4_G1_H3_Pl5** | 17.63 | 457.30 | 0.37 | 1.64 | 0.13 | 17.29 | 628.26 |
| **P3_G1_H5_Pl5** | 147.88 | 457.30 | 0.10 | 0.00 | 0.15 | 175.84 | 630.00 |
| **P2_G2_H5_Pl5** | 424.83 | 35.11 | 0.00 | 0.00 | 0.17 | 558.07 | 36.56 |
| **P4_G1_H4_Pl5** | 17.39 | 457.30 | 0.39 | 0.00 | 0.38 | 17.41 | 629.52 |
| **cenario_base** | 424.83 | 457.30 | 0.00 | 0.29 | 0.10 | 558.16 | 628.89 |
| **mais_um_hangar** | 424.83 | 457.30 | 0.00 | 0.00 | 0.10 | 558.16 | 630.00 |
| **mais_uma_plataforma** | 424.83 | 457.30 | 0.00 | 0.29 | 0.00 | 558.29 | 628.89 |

---

## 5. Análise de Gargalos e Diagnóstico Econômico

### 1. Localização Crítica dos Gargalos
O detalhamento por etapa revela que os gargalos estão fortemente concentrados no **pouso e na decolagem** (disponibilidade de pistas):
* No **cenário base**, uma aeronave P espera em média ~425 min para pousar e ~558 min para decolar, enquanto uma aeronave G espera ~457 min para pousar e ~629 min para decolar.
* As esperas em **plataformas** (desembarque e embarque) e em **hangares** são praticamente irrisórias em todas as configurações (menos de 3 minutos no pior caso). Investimentos isolados em hangares ou plataformas não trazem ganho de desempenho relevante.

### 2. Eficiência Financeira (Custo-Benefício)
* **Maior ROI Operacional ($500k)**: O cenário `P3_G1_H3_Pl5` (`mais_uma_pista_p`) obtém o maior índice de Custo-Benefício (**1.32**). Com um investimento de USD $500.000, reduz o tempo acumulado de filas em **31.85%**.
* **Melhor Performance Global ($1,4M)**: O cenário `P3_G2_H3_Pl5` (adição de 1 pista P + 1 pista G) proporciona uma drástica redução de **80.82%** nas filas acumuladas e reduz o tempo total da simulação (*makespan*) em **37.00%** (de 3.270 min para 2.060 min), mantendo um Custo-Benefício excelente (**1.19**).

### 3. Recomendações Gerenciais
1. **Orçamento Reduzido (até $500k)**: Construir 1 pista pequena adicional (`mais_uma_pista_p`), aliviando as filas das aeronaves de menor porte com a melhor taxa de retorno por dólar investido.
2. **Orçamento Intermediário (até $900k)**: Construir 1 pista grande adicional (`mais_uma_pista_g`), reduzindo filas globais em 49.03% e a duração total da simulação em 7.65%.
3. **Orçamento Amplo ($1,4M)**: Construir 1 pista pequena E 1 pista grande (`P3_G2_H3_Pl5`). É a solução ideal que resolve gargalos de forma completa sem direcionar capital para hangares ou plataformas subutilizados.