import simpy
class Carro:
    def __init__(self, env, nome, tempo_chegada, tempo_abastecimento):
        self.env=env
        self.nome=nome
        self.tempo_chegada=tempo_chegada
        self.tempo_abastecimento=tempo_abastecimento

class Posto:
    def __init__(self, env, bombas):
        self.env=env
        self.bombas=bombas

    def abastecer(self, carro):
        yield self.env.timeout(carro.tempo_chegada)
        print(carro.nome, " Chegou em ", self.env.now)
        with self.bombas.request() as bomba:
            yield bomba
            print(carro.nome, " iniciou abastecimento em ", self.env.now)
            yield self.env.timeout(carro.tempo_abastecimento)
            print(carro.nome, " saiu do abastecimento em ", self.env.now)

# 1. Configuração do Ambiente e Recursos
env = simpy.Environment()
bombas = simpy.Resource(env, capacity=4) 
p = Posto(env, bombas)

# 2. População com 30 carros (Nome, Tempo de Chegada, Tempo de Abastecimento)
carros = [
    Carro(env, "Lada", 1, 3),
    Carro(env, "Fusca", 1, 5),
    Carro(env, "Opala", 2, 4),
    Carro(env, "Gol", 2, 2),
    Carro(env, "Fiat Uno", 2, 3),
    Carro(env, "Chevette", 3, 4),
    Carro(env, "Monza", 3, 5),
    Carro(env, "Santana", 3, 3),
    Carro(env, "Escort", 4, 2),
    Carro(env, "Maverick", 4, 6),
    Carro(env, "Kombi", 4, 4),
    Carro(env, "Corcel", 5, 3),
    Carro(env, "Brasilia", 5, 2),
    Carro(env, "Passat", 5, 4),
    Carro(env, "Vectra", 5, 3),
    Carro(env, "Astra", 6, 4),
    Carro(env, "Corsa", 6, 2),
    Carro(env, "Palio", 6, 3),
    Carro(env, "Fiesta", 6, 3),
    Carro(env, "Clio", 7, 2),
    Carro(env, "Civic", 7, 4),
    Carro(env, "Corolla", 7, 3),
    Carro(env, "Golf", 7, 5),
    Carro(env, "Polo", 8, 3),
    Carro(env, "Fox", 8, 2),
    Carro(env, "Ka", 8, 3),
    Carro(env, "Siena", 8, 4),
    Carro(env, "Prisma", 8, 3),
    Carro(env, "Logus", 8, 2),
    Carro(env, "Pointer", 8, 4)
]
# 3. Criação dos processos no SimPy
for carro in carros:
    env.process(p.abastecer(carro))

# 4. Executa a simulação
env.run()