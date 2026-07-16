import simpy

class Aeroporto:
    def __init__(self, env, pistas_pequenas=2, pista_grande=1, plataformas=5, hangares=3):
        self.env = env
        self.pistas_pequenas = simpy.Resource(env, capacity=pistas_pequenas)
        self.pista_grande = simpy.Resource(env, capacity=pista_grande)
        self.plataformas = simpy.Resource(env, capacity=plataformas)
        self.hangares = simpy.Resource(env, capacity=hangares)
        
        # Dicionário para armazenar os tempos de espera em fila de cada etapa
        self.tempos_espera = {
            "pistas_p_pouso": [],
            "pistas_g_pouso": [],
            "plataformas_desembarque": [],
            "hangares": [],
            "plataformas_embarque": [],
            "pistas_p_decolagem": [],
            "pistas_g_decolagem": []
        }

    def processo_aeroporto(self, aeronave):
        """ Modela o ciclo de vida de uma aeronave dentro do sistema do aeroporto. """
        
        # 1. POUSO
        tempo_solicitacao = self.env.now
        if aeronave.tipo == 'P':
            with self.pistas_pequenas.request() as pista:
                yield pista
                tempo_fila = self.env.now - tempo_solicitacao
                self.tempos_espera["pistas_p_pouso"].append(tempo_fila)
                yield self.env.timeout(aeronave.tempo_pouso)
        else:
            with self.pista_grande.request() as pista:
                yield pista
                tempo_fila = self.env.now - tempo_solicitacao
                self.tempos_espera["pistas_g_pouso"].append(tempo_fila)
                yield self.env.timeout(aeronave.tempo_pouso)

        # 2. DESEMBARQUE
        tempo_solicitacao = self.env.now
        with self.plataformas.request() as plataforma:
            yield plataforma
            tempo_fila = self.env.now - tempo_solicitacao
            self.tempos_espera["plataformas_desembarque"].append(tempo_fila)
            yield self.env.timeout(aeronave.tempo_desembarque)

        # 3. PREPARAÇÃO NO HANGAR
        tempo_solicitacao = self.env.now
        with self.hangares.request() as hangar:
            yield hangar
            tempo_fila = self.env.now - tempo_solicitacao
            self.tempos_espera["hangares"].append(tempo_fila)
            yield self.env.timeout(aeronave.tempo_hangar)

        # 4. EMBARQUE
        tempo_solicitacao = self.env.now
        with self.plataformas.request() as plataforma:
            yield plataforma
            tempo_fila = self.env.now - tempo_solicitacao
            self.tempos_espera["plataformas_embarque"].append(tempo_fila)
            yield self.env.timeout(aeronave.tempo_embarque)

        # 5. DECOLAGEM
        tempo_solicitacao = self.env.now
        if aeronave.tipo == 'P':
            with self.pistas_pequenas.request() as pista:
                yield pista
                tempo_fila = self.env.now - tempo_solicitacao
                self.tempos_espera["pistas_p_decolagem"].append(tempo_fila)
                yield self.env.timeout(aeronave.tempo_decolagem)
        else:
            with self.pista_grande.request() as pista:
                yield pista
                tempo_fila = self.env.now - tempo_solicitacao
                self.tempos_espera["pistas_g_decolagem"].append(tempo_fila)
                yield self.env.timeout(aeronave.tempo_decolagem)