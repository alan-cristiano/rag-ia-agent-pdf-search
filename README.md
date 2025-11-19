# RAG Agent - Sistema Inteligente de Perguntas e Respostas sobre Documentos

Um agente de Retrieval-Augmented Generation (RAG) construído com LangGraph que permite consultas em linguagem natural de documentos PDF. Este projeto demonstra habilidades de engenharia de IA/ML ao combinar bancos de dados vetoriais, LLM e arquiteturas de agentes baseadas em grafos para criar um sistema inteligente de análise de documentos.

## 🎯 Problema

A análise tradicional de documentos requer leitura manual, busca e extração de informações—um processo demorado e propenso a erros. Ao lidar com documentos grandes como relatórios financeiros, artigos de pesquisa ou documentação técnica, os usuários precisam de:

-   **Acesso rápido** a informações específicas sem ler documentos inteiros
-   **Respostas precisas** baseadas no conteúdo real do documento
-   **Compreensão contextual** que conecta informações relacionadas em todo o documento
-   **Consultas interativas** que permitem perguntas de acompanhamento e exploração iterativa

## 💡 Solução

Este RAG Agent resolve esses desafios através de:

1. **Processamento Inteligente de Documentos**: Extrai e fragmenta automaticamente o conteúdo PDF para recuperação eficiente
2. **Busca Semântica**: Usa embeddings vetoriais para encontrar informações relevantes com base no significado, não apenas em palavras-chave
3. **Interface Conversacional**: Permite perguntas em linguagem natural com capacidade de acompanhamento
4. **Arquitetura de Agente com Estado**: Mantém o contexto da conversa e pode fazer múltiplas chamadas de ferramentas para reunir informações abrangentes
5. **Citação de Fontes**: Sempre cita as seções específicas do documento usadas nas respostas para transparência

## ✨ Funcionalidades

-   📄 **Processamento de Documentos PDF**: Carrega e processa automaticamente documentos PDF
-   🔍 **Busca Vetorial Semântica**: Usa ChromaDB para recuperação eficiente de documentos baseada em similaridade
-   🤖 **Agente LangGraph**: Implementa um agente com estado que pode fazer múltiplas chamadas de ferramentas
-   💬 **Q&A Interativo**: Interface conversacional para fazer perguntas sobre o conteúdo do documento
-   📊 **Respostas com Consciência de Contexto**: Mantém o contexto da conversa para perguntas de acompanhamento
-   🎯 **Recuperação Precisa**: Retorna os k fragmentos de documento mais relevantes (nessa aplicação: k=3)
-   🔗 **Atribuição de Fontes**: Cita seções específicas do documento nas respostas

## 🛠️ Stack Tecnológico

-   **Python 3.11+**: Linguagem de programação principal
-   **LangGraph**: Framework de orquestração de agentes baseado em grafos
-   **LangChain**: Framework de aplicações LLM
-   **Google Gemini 2.5 Flash**: Modelo de linguagem grande (LLM) para geração de texto
-   **ChromaDB**: Banco de dados vetorial para busca semântica
-   **PyMuPDF**: Processamento de documentos PDF
-   **UV**: Gerenciador de pacotes Python

## 🏗️ Arquitetura

O sistema segue uma arquitetura RAG (Retrieval-Augmented Generation):

```
┌─────────────┐
│   Doc PDF   │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│  Text Splitter  │ (Tamanho do fragmento: 300, Sobreposição: 30)
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  Embeddings     │ (Modelo de Embedding Gemini)
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│   ChromaDB      │ (Armazenamento Vetorial)
└──────┬──────────┘
       │
       ▼
┌─────────────────────────────────┐
│      LangGraph Agent            │
│  ┌──────────┐    ┌──────────┐   │
│  │   LLM    │◄──►│ Retriever│   │
│  │  Node    │    │   Tool   │   │
│  └──────────┘    └──────────┘   │
└─────────────────────────────────┘
       │
       ▼
┌─────────────┐
│   Resposta  │
└─────────────┘
```

### Fluxo de Trabalho do Agente

1. **Consulta do Usuário**: O usuário faz uma pergunta em linguagem natural
2. **Processamento LLM**: O modelo Gemini analisa a consulta e determina se a recuperação (retriever) é necessária
3. **Recuperação de Documentos**: Se necessário, a ferramenta de recuperação busca no ChromaDB por fragmentos relevantes
4. **Geração de Resposta**: O LLM sintetiza as informações recuperadas em uma resposta coerente
5. **Refinamento Iterativo**: O agente pode fazer múltiplas chamadas de recuperação, se necessário, antes de responder

## 📦 Instalação

### Pré-requisitos

-   Python 3.11 ou superior
-   Gerenciador de pacotes [UV](https://github.com/astral-sh/uv) (recomendado) ou pip
-   Chave de API do Google para Gemini

### Passos de Configuração

1. **Clone o repositório**

    ```bash
    git clone <repository-url>
    cd rag-ia-agent
    ```

2. **Instale as dependências**

    Usando UV (recomendado):

    ```bash
    uv sync
    ```

    Ou usando pip:

    ```bash
    pip install -r requirements.txt
    ```

3. **Configure as variáveis de ambiente**

    Crie um arquivo `.env` no diretório raiz:

    ```env
    GOOGLE_API_KEY=sua_chave_api_google_aqui
    ```

4. **Adicione seu documento PDF**

    Coloque seu arquivo PDF no diretório raiz do projeto e atualize a variável `pdf_path` em `main.py`.
    **Para testes é recomendada a utilização de arquivos pequenos para limitar o consumo de tokens de seu serviço de IA**

5. **Configure o caminho do banco de dados vetorial ChromaDB**

    Atualize a variável `persist_directory` em `main.py` para o caminho da pasta `chroma_db` já existente na raiz do projeto.

6. **Configure o Prompt do Sistema**

    Atualize a variável `system_prompt` em `main.py` de acordo com a funcionalidade de seu agente RAG. Utilize o prompt atual apenas como referência - esse agente de exemplo avaliava informações relacionadas ao resultado do mercado de ações.

## 🚀 Uso

1. **Inicialize o agente**

    ```bash
    uv run python main.py
    # ou
    python main.py
    ```

2. **Interaja com o agente via terminal**

    O agente iniciará uma sessão interativa. Faça perguntas sobre seu documento:

    ```
    === RAG AGENT===

    What is your question: Quais foram as principais tendências de mercado em 2024?

    === ANSWER ===
    [Resposta do agente com citações]

    What is your question:
    ```

3. **Saia da sessão**

    Digite `exit` ou `quit` para encerrar a sessão.

## 🔧 Configuração

Você pode personalizar o comportamento do agente modificando estes parâmetros em `main.py`:

-   **Tamanho do Fragmento**: `chunk_size=300` - Tamanho dos fragmentos de texto para embedding
-   **Sobreposição de Fragmentos**: `chunk_overlap=30` - Sobreposição entre fragmentos para preservação de contexto
-   **Contagem de Recuperação**: `search_kwargs={"k": 3}` - Número de fragmentos de documento a recuperar
-   **Modelo LLM**: `model="gemini-2.5-flash"` - Variante do modelo Google Gemini
-   **Temperatura**: `temperature="0.0"` - Controla a aleatoriedade da resposta (0.0 = determinístico)

## 📚 Como Funciona

### Pipeline de Processamento de Documentos

1. **Carregamento de PDF**: Usa PyMuPDF para extrair texto e metadados das páginas PDF
2. **Divisão de Texto**: Divide recursivamente documentos em fragmentos menores com sobreposição para preservar contexto
3. **Geração de Embeddings**: Converte fragmentos de texto em embeddings vetoriais usando o modelo de embedding do Google
4. **Armazenamento Vetorial**: Armazena embeddings no ChromaDB com persistência para consultas futuras

### Processamento de Consultas

1. **Compreensão da Consulta**: O LLM analisa a pergunta do usuário
2. **Decisão de Ferramenta**: Determina se a recuperação de documentos é necessária
3. **Busca Semântica**: Se necessário, converte a consulta em embedding e encontra fragmentos de documento similares
4. **Montagem de Contexto**: Combina fragmentos recuperados com a consulta original
5. **Geração de Resposta**: O LLM gera uma resposta abrangente citando documentos fonte

### Gerenciamento de Estado do Agente

O agente LangGraph mantém o estado da conversa, permitindo:

-   Perguntas de acompanhamento que referenciam contexto anterior
-   Raciocínio em múltiplas etapas (ex.: "Qual foi a tendência? Agora compare com o ano passado")
-   Refinamento iterativo de respostas

## 🎓 Principais Resultados de Aprendizado

Este projeto demonstra:

-   **Arquitetura RAG**: Implementação de padrões de retrieval-augmented generation
-   **Bancos de Dados Vetoriais**: Uso prático do ChromaDB para busca semântica
-   **Orquestração de Agentes**: Construção de agentes com estado usando LangGraph
-   **Integração LLM**: Trabalhando com a API do Google Gemini
-   **Processamento de Documentos**: Estratégias de parsing de PDF e fragmentação de texto
-   **Melhores Práticas Python**: Estrutura de código limpa e tratamento de erros

## 📝 Licença

Este projeto faz parte de um portfólio pessoal e está disponível para fins de demonstração.

---

**Nota 1**: Este projeto requer uma chave de API válida do Google. Certifique-se de manter seu arquivo `.env` seguro e nunca faça commit dele no controle de versão.

**Nota 2**: As chamadas de API para interação do agente podem gerar custos juntos ao provedor de IA. Avalie essas condições antes de inicializar a aplicação.
