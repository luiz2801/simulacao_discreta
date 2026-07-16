import json
import simpy
import random

class Navio:

    def __init__(self, nome: str, atracagem: int, descarga: int, saida: int):
        self.nome = nome
        self.atracagem = atracagem
        self.descarga = descarga
        self.saida = saida


class Porto:

    def __init__(self, env, capacidade_vagas, capacidade_guindastes):
        self.env = env
        self.vagas = simpy.Resource(env, capacity=capacidade_vagas)
        self.guindastes = simpy.Resource(env, capacity=capacidade_guindastes)

    def processo_porto(self, navio: Navio):
        # 1. O navio tenta requisitar uma vaga para atracar
        with self.vagas.request() as vaga:
            yield vaga
            # Demora 3 para atracar
            yield self.env.timeout(navio.atracagem)

            # 2. Ainda ocupando a vaga, ele requisita um guindaste para descarregar
            with self.guindastes.request() as guindaste:
                yield guindaste
                # Demora 6 para carga/descarga
                yield self.env.timeout(navio.descarga)
                # Ao final deste bloco 'with', o guindaste é liberado para o próximo

            # 3. O navio ainda ocupa a vaga enquanto demora 3 para sair
            yield self.env.timeout(navio.saida)
            # Ao final deste bloco 'with', a vaga é finalmente liberada


# --- FUNÇÃO DE TEMPO DE CHEGADA ---
def funcao_tempo_chegada(id_navio: int) -> int:
   """Define o intervalo de tempo (tempo entre chegadas) até o próximo navio."""
   padrao_intervalos = [2, 3, 3, 4, 6, 9, 12, 4]
   if id_navio == 0:
       return 0  # O primeiro navio chega imediatamente no tempo 0
   return padrao_intervalos[(id_navio - 1) % len(padrao_intervalos)]


# def funcao_tempo_chegada(id_navio: int) -> int:
#     """Define o intervalo de tempo até o próximo navio usando uma distribuição normal."""
#     if id_navio == 0:
#         return 0  # O primeiro navio chega imediatamente no tempo 0
    
#     # Parâmetros da distribuição normal
#     media = 5.0       # 'mu': centro da distribuição (tempo médio esperado)
#     desvio_padrao = 2.0  # 'sigma': o quanto os valores variam ao redor da média
    
#     # Gera o valor baseado na distribuição normal
#     tempo = random.gauss(media, desvio_padrao)
    
#     # Arredonda para o inteiro mais próximo e garante que não seja negativo (mínimo de 1)
#     return max(1, round(tempo))



# --- GERADOR DINÂMICO DE NAVIOS ---
def gerador_navios(env, porto, max_navios, atracagem, carga, saida):
    """Gera navios dinamicamente respeitando os intervalos de tempo."""
    for i in range(max_navios):
        intervalo = funcao_tempo_chegada(i)
        if intervalo > 0:
            yield env.timeout(intervalo)

        nome = f"Navio_{i+1}"
        navio = Navio(nome=nome, atracagem=atracagem, descarga=carga, saida=saida)

        # Dispara o processo do navio de forma assíncrona
        env.process(porto.processo_porto(navio))


# --- CONFIGURAÇÃO DA SIMULAÇÃO ---
max_navios = 50

# Definindo os cenários de teste
limite_recursos = 6
vagas = list(range(1, limite_recursos))
guindastes = list(range(1, limite_recursos))

# Tempos de cada etapa
atracagem = 3
carga = 6
saida = 3

resultados_json = {}

# --- EXECUÇÃO DOS CENÁRIOS ---
for vaga in vagas:
    resultados_json[str(vaga)] = {}
    for guin in guindastes:

        env = simpy.Environment()
        porto = Porto(
            env, capacidade_vagas=vaga, capacidade_guindastes=guin
        )

        # Inicializa o gerador do cenário atual, agora passando a variável 'saida'
        env.process(
            gerador_navios(env, porto, max_navios, atracagem, carga, saida)
        )

        # Executa até que todos os navios tenham chegado E terminado seus processos
        env.run()

        # Armazena o tempo total que este cenário levou para processar tudo
        resultados_json[str(vaga)][str(guin)] = env.now

# --- SALVAR EM ARQUIVO JSON ---
nome_arquivo = "resultados_simulacao.json"
with open(nome_arquivo, "w", encoding="utf-8") as f:
    json.dump(resultados_json, f, indent=4, ensure_ascii=False)

print(f"Simulação concluída! Resultados salvos em '{nome_arquivo}'.")