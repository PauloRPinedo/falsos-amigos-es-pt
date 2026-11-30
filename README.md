# Parecidas, mas não iguais

**Minerando falsos amigos português–espanhol com recuperação cross-lingual e classificação.**

Projeto final de *Aplicações de Aprendizado de Máquina e Mineração de Dados* — ICMC-USP.

*Esquisito* é estranho em português; *exquisito* é delicioso em espanhol. Este projeto detecta
automaticamente pares assim (**falsos amigos**) e os distingue de **cognatos verdadeiros**
(*aberto / abierto*), comparando o significado das palavras num espaço de embeddings multilíngue.

**Pergunta de pesquisa:** embeddings multilíngues de frase (LaBSE) detectam falsos amigos melhor que
embeddings estáticos alinhados (MUSE)?

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PauloRPinedo/falsos-amigos-es-pt/blob/main/notebooks/projeto_final.ipynb)

## Entregáveis

| # | Entregável | Arquivo |
|---|---|---|
| 1 | **Notebook** executado, com resultados visíveis | [`notebooks/projeto_final.ipynb`](notebooks/projeto_final.ipynb) |
| 2 | **Base de dados** para reprodução | [`data/projeto/`](data/projeto/) (1,8 MB; descrição no [README](data/projeto/README.md)) |
| 3 | **Relatório curto** (PDF, 3 páginas, com fluxogramas) | [`docs/relatorio_curto.pdf`](docs/relatorio_curto.pdf) · fonte em `docs/relatorio_curto/` |
| 4 | Apresentação (até 5 min) | em preparação |

Material complementar: relatório detalhado em formato de artigo ([`docs/relatorio.pdf`](docs/relatorio.pdf)),
versão estendida em Markdown ([`docs/relatorio.md`](docs/relatorio.md)) e os notebooks de cada fase (01–07).

## Resultados principais

| Pergunta | Resultado |
|---|---|
| LaBSE detecta falsos amigos melhor que MUSE? | **Não.** MUSE 82,9% × LaBSE 69,0–71,2% de acurácia (5 folds, 584 pares; McNemar p < 0,0001) |
| Combinar representações ajuda? | Todas + grafia 84,3%, sem diferença significativa para o MUSE (p = 0,30) |
| Mineração na Wikipedia | 11.605 candidatos; precisão no topo de 94% (grafia diferente) e 44% (grafia idêntica) |

## Reproduzir em 1 minuto (qualquer laptop)

Requisitos: Python ≥ 3.10. Não precisa de GPU nem de baixar dados grandes.

```bash
git clone https://github.com/PauloRPinedo/falsos-amigos-es-pt.git
cd falsos-amigos-es-pt
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/projeto_final.ipynb   # ou abra no Jupyter
```

O notebook lê `data/projeto/`, refaz a validação cruzada, os testes de McNemar, as figuras e a
precisão da validação manual, e termina conferindo com `assert` que os números são os do relatório.
Também roda no Google Colab pelo botão acima (o notebook clona o repositório sozinho).

## Reprodução completa (do zero, ~1 h em CPU)

Recalcula embeddings, corpus e features a partir dos dados brutos (~1,5 GB de download, ~7 GB de disco).

```bash
pip install -r requirements-completo.txt --extra-index-url https://download.pytorch.org/whl/cpu
python src/reproduzir_tudo.py          # baixa os dados, executa os notebooks 01–07 e atualiza data/projeto/
```

Ou mude `MODO = "completo"` na primeira célula de `projeto_final.ipynb`. Para rodar um notebook de fase
isolado: `cd notebooks && jupytext --to ipynb --execute 04_classificacao.py`.

Demonstração interativa (depois de executar `02_baseline`):

```bash
python src/demo.py exquisito/esquisito      # pares próprios, formato es/pt
python src/demo.py -i                       # modo interativo
```

## Estrutura

```
src/          download_data.py (dados) · ffcore.py (biblioteca) · reproduzir_tudo.py (modo completo) · demo.py
notebooks/    projeto_final (principal) · 01_eda · 02_baseline · 03_recuperacao · 04_classificacao · 05_mineracao · 06_validacao · 07_figuras (.py fonte, .ipynb executado)
data/         projeto/ (base de dados versionada) · raw/ e processed/ (baixados/recalculados, fora do git)
results/      tables/ · figures/ · validacao_manual.csv
docs/         documentação (abaixo)
```

## Documentação

| Documento | Conteúdo |
|---|---|
| [`docs/REVIEW.md`](docs/REVIEW.md) | Resumo, para que serve, por quê, estado e avaliação crítica |
| [`docs/DESIGN.md`](docs/DESIGN.md) | Arquitetura, fluxo de dados, API de `ffcore.py`, protocolo experimental |
| [`docs/projeto.md`](docs/projeto.md) | Plano completo: dados, metodologia, avaliação, fases |
| [`docs/fase1_resultados.md`](docs/fase1_resultados.md) | Resultados detalhados da Fase 1 |
| [`docs/relatorio_curto.pdf`](docs/relatorio_curto.pdf) | **Relatório curto (entregável)**: IEEE, 3 páginas, com fluxogramas; fonte em `docs/relatorio_curto/` (`latexmk -pdf relatorio_curto.tex`) |
| [`docs/relatorio.pdf`](docs/relatorio.pdf) | Relatório detalhado em formato de artigo (IEEE, 4 páginas; fonte em `docs/paper/`) |
| [`docs/relatorio.md`](docs/relatorio.md) | Versão estendida do relatório em Markdown (introdução, trabalhos relacionados, método, resultados, discussão) |
| [`docs/fase2_resultados.md`](docs/fase2_resultados.md) | Resultados da Fase 2 (classificação, mineração, validação) |
| `docs/Parecidas, mas não iguais.pdf` | Slides da proposta |

## Dados e referências principais

- Lista anotada: Sepúlveda Torres & Aluísio (2011), via [pln-fing-udelar/false-friends](https://github.com/pln-fing-udelar/false-friends) (Apache 2.0).
- Baseline: Castro, Bonanata & Rosá (2018), *A High Coverage Method for Automatic False Friends Detection for Spanish and Portuguese*.
- Embeddings: MUSE (Conneau et al., 2018) e LaBSE (Feng et al., 2022). Frases: Tatoeba (OPUS) e Wikipedia 2021 (Leipzig Corpora Collection, CC BY).

Lista completa em [`docs/projeto.md`](docs/projeto.md#9-referências).
