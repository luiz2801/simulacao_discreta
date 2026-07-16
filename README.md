# Simulação Discreta - UFPA 2026.2

Este repositório contém os materiais, exercícios e projetos práticos da disciplina de **Simulação Discreta**, cursada na Universidade Federal do Pará (UFPA) no semestre 2026.2.

## Estrutura do Repositório

A estrutura de diretórios está organizada da seguinte forma:

* **`aulas/`**: Códigos e anotações desenvolvidos durante as aulas da disciplina.
* **`listas/`**: Resoluções das listas de exercícios propostas ao longo do curso.
* **`material/`**: Materiais de referência, artigos e documentos de apoio utilizados na disciplina.
* **`prova_II/`**: Diretório contendo o projeto da Segunda Avaliação. Este projeto é focado na **simulação de um aeroporto**, incluindo:
  * Modelagem via Diagrama de Ciclo de Atividades (ACD) em Markdown/Mermaid (`modelagem_acd.md`).
  * Implementação da lógica de simulação em Python (`aeroporto.py`).
  * Análise de dados e visualização de gargalos via Jupyter Notebook (`aeroporto.ipynb`).
* **`src/`**: Código-fonte de bibliotecas auxiliares e utilitários desenvolvidos para apoiar as simulações, como geração de variáveis aleatórias (`distribuicoes.py`) e tratamento de dados (`manipulate.py`).

## Tecnologias e Ferramentas

Os projetos e simulações desenvolvidos aqui utilizam primariamente as seguintes tecnologias:

* **Python 3** (Linguagem base para implementação dos modelos de simulação)
* **Jupyter Notebook** (Para análise exploratória, visualização de resultados e documentação interativa)
* **Mermaid** (Para modelagem visual dos sistemas de simulação via ACD)

## Como Instalar e Executar

Este projeto utiliza o padrão `pyproject.toml` para o gerenciamento de dependências. Recomenda-se a criação e ativação de um ambiente virtual antes de instalar os pacotes.

```bash
# Criação e ativação do ambiente virtual (Linux/macOS)
python3 -m venv .venv
source .venv/bin/activate

# No Windows:
# python -m venv .venv
# .venv\Scripts\activate

# Instalação das dependências e do pacote local no modo editável
pip install -e .[dev]
```

A maioria das simulações e listas podem ser executadas rodando os scripts `.py` localizados em cada pasta ou abrindo os cadernos interativos (`.ipynb`) com o Jupyter (ou ambientes similares como VS Code).

---
*Repositório mantido para fins acadêmicos - UFPA 2026.2.*
