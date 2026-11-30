# Review do projeto — *Parecidas, mas não iguais*

Resumo crítico do projeto: o que é, para que serve, por que foi feito assim, como funciona, o que já
foi obtido e o que falta. Detalhes técnicos em [`DESIGN.md`](DESIGN.md); plano completo em
[`projeto.md`](projeto.md); números da Fase 1 em [`fase1_resultados.md`](fase1_resultados.md) e da Fase 2 em
[`fase2_resultados.md`](fase2_resultados.md); relatório final em [`relatorio.md`](relatorio.md).

Projeto final — Aplicações de Aprendizado de Máquina e Mineração de Dados — ICMC-USP.

---

## 1. Em uma frase

Um sistema que, dado um par de palavras português–espanhol de grafia parecida, decide se é um
**cognato verdadeiro** (*aberto / abierto*) ou um **falso amigo** (*esquisito / exquisito*), usando a
distância de **significado** entre as palavras num espaço de embeddings multilíngue, e que depois
**minera** falsos amigos novos em texto.

## 2. Para que serve

| Quem | Uso |
|---|---|
| Estudantes de PT ou ES (por exemplo, hispanofalantes no Brasil) | Listas de falsos amigos para estudo; alertas em ferramentas de escrita |
| Lexicógrafos e professores | Ampliar dicionários de falsos amigos com candidatos minerados automaticamente |
| Tradução automática | Avaliar se um tradutor cai em falsos amigos; pós-edição |
| Pesquisa em PLN | Comparar representações: embeddings estáticos alinhados vs. embeddings de frase |

## 3. Por que este problema e esta abordagem

**Por que o problema importa.** PT e ES compartilham boa parte do léxico, e Sepúlveda & Aluísio (2011)
estimam que cerca de 20% dos cognatos são falsos amigos. Como as palavras se parecem, quem aprende a
outra língua (e muitos sistemas) confia na forma e erra o significado.

**Por que não basta comparar a grafia.** A análise exploratória mostrou que a grafia aponta para o
lado *errado*: os falsos amigos da lista têm grafia **mais** parecida que os cognatos (52% com grafia idêntica,
contra 36%). Um classificador só com distância de edição acerta 58%, quase o mesmo que chutar a classe majoritária (52,7%).

**Por que embeddings.** Se duas palavras de grafia parecida significam a mesma coisa, seus vetores num espaço
alinhado entre línguas devem estar próximos; se são falsos amigos, devem estar longe. Os dados
confirmam: o cosseno MUSE médio é 0,72 nos cognatos e 0,46 nos falsos amigos.

**Por que comparar MUSE e LaBSE.** O MUSE (fastText alinhado; Conneau et al., 2018) representa cada palavra
com um vetor fixo. O LaBSE (Feng et al., 2022) foi treinado com pares de tradução e é o estado da arte
em recuperação de frases. A pergunta do projeto é se essa supervisão bilíngue ajuda a distinguir os significados.

| Embedding | Dimensões | Unidade representada | Onde é usado |
|---|---|---|---|
| **MUSE** (`wiki.multi.{es,pt}.vec`) | **300** | Palavra (frase = média dos vetores das palavras) | Baseline, EDA e recuperação (notebooks 01–03) |
| **LaBSE** (`sentence-transformers/LaBSE`) | **768** | Frase ou palavra inteira, codificada por um Transformer (BERT-base) | Recuperação (notebook 03); classificação na Fase 2 |

O espanhol e o português compartilham o mesmo espaço em cada modelo, então a comparação é direta pelo
cosseno. As dimensões dos dois modelos não são comparáveis entre si: um vetor MUSE não se compara a um vetor LaBSE.

**Por que reimplementar Castro et al. (2018).** É o trabalho de referência para ES–PT, com código e dados
públicos. Ter o método dele como baseline torna o resultado comparável e defensável.

## 4. Como funciona (visão de alto nível)

```
lista anotada ─┐
               ├─► embeddings ES e PT ─► features por par ─► classificador ─► cognato / falso amigo
vocabulário  ──┘    (MUSE ou LaBSE)      (distância, ranking,    (SVM / LogReg)
                                          vizinhos, grafia)
```

1. **Recuperação:** cada palavra é levada a um espaço vetorial comum às duas línguas, onde se buscam vizinhos.
2. **Medição:** para cada par calculam-se features de significado (cosseno, posição no ranking de vizinhos,
   distância aos vizinhos) e de grafia (Levenshtein normalizado).
3. **Classificação:** um SVM ou uma regressão logística aprende a fronteira entre as duas classes.
4. **Mineração (Fase 2):** o mesmo classificador é aplicado a pares de grafia parecida extraídos da
   Wikipedia, e os candidatos são agrupados e revisados manualmente.

A arquitetura do código está em [`DESIGN.md`](DESIGN.md).

## 5. Estado atual

| Fase | Situação |
|---|---|
| 1.1 Ambiente e dados | ✅ Script de download reprodutível; 1,8 GB de dados |
| 1.2 Análise exploratória | ✅ Notebook com gráficos; problemas de qualidade encontrados na lista |
| 1.3 Baseline de Castro et al. | ✅ 83,3% ± 2,7 de acurácia (validação cruzada de 5 folds) |
| 1.4 Recuperação MUSE × LaBSE | ✅ Tabelas de P@1 e P@5 para palavras e frases |
| 2.1 Classificação com LaBSE e BoW + PPMI | ✅ LaBSE não supera o MUSE (71,2% × 82,9%, p < 0,0001) |
| 2.2 Mineração na Wikipedia | ✅ 11.605 candidatos ranqueados e agrupados |
| 2.3 Validação manual | ✅ Precisão estrita 44% (grafia idêntica) e 94% (grafia diferente); análise de erros feita |
| 2.4 Relatório e apresentação | ✅ [`relatorio.md`](relatorio.md) e 14 slides |
| Entrega final (SCC0233) | Notebook único reprodutível (`notebooks/projeto_final.ipynb`, < 1 min, confere os números com `assert`) ✅ · base de dados (`data/projeto/`) ✅ · relatório curto com fluxogramas (`relatorio_curto.pdf`) ✅ · apresentação de 5 min: reduzir os 14 slides ⏳ |

### Volume de dados analisados até agora

**Pares anotados (núcleo do projeto)**

| O quê | Quantidade |
|---|---:|
| Pares na lista de Sepúlveda | 962 |
| Pares cognato / falso amigo (sem "só tradução") | 718 |
| Pares únicos (sem os 5 duplicados) | 713 |
| **Pares classificados pelo baseline** (as duas palavras no MUSE) | **636** (106 erros) |

**Palavras**

| O quê | Quantidade |
|---|---:|
| Vocabulário MUSE carregado | 200.000 ES + 200.000 PT |
| Palavras PT codificadas com o LaBSE | 50.000 |
| Consultas de tradução de palavras ES→PT | 1.500 (667 com grafia diferente), buscadas entre 50.000 candidatas PT |

**Frases**

| O quê | Quantidade |
|---|---:|
| Pares de frases Tatoeba ES–PT baixados | 70.487 |
| **Pares de frases avaliados** (amostra) | **2.000**, nas duas direções |

**Dados baixados, mas ainda não analisados diretamente**

| Recurso | Pares | Uso até agora |
|---|---:|---|
| Dicionários MUSE | 107.363 (es→pt) / 107.351 (pt→es) | Origem das 1.500 consultas de avaliação |
| Léxico `translations.txt` | 60.226 | Só para aprender a transformação T |

**Wikipedia (Fase 2)**

| O quê | Quantidade |
|---|---:|
| Frases (Leipzig 2021) | 1.000.000 ES + 1.000.000 PT |
| Tokens | 20,4 milhões ES + 18,3 milhões PT |
| Frases codificadas com o LaBSE (contexto) | 8.707 ES + 8.712 PT |
| Palavras ES codificadas com o LaBSE | 50.000 |
| Pares avaliados na comparação da Fase 2.1 (subconjunto comum) | 584 |
| Pares de grafia parecida minerados → candidatos finais | 41.527 → 11.605 |

### Resultados principais da Fase 1

| Experimento | Resultado |
|---|---|
| Classe majoritária | 52,7% de acurácia |
| Só grafia | 58,0% |
| **Baseline Castro (MUSE, T = I) + SVM** | **83,3% ± 2,7** (F1 macro 0,833); 85,0% no split oficial |
| Castro com transformação linear aprendida | 79,7% |
| Tradução de palavras, P@1 (MUSE / LaBSE) | 0,811 / 0,773 (grafia diferente: 0,732 / 0,490) |
| Tradução de frases Tatoeba, P@1 (MUSE / LaBSE) | 0,77–0,81 / **0,991** |

### Resultados principais da Fase 2

| Experimento (584 pares, 5 folds, SVM) | Acurácia |
|---|---|
| Só grafia | 58,6% |
| BoW + PPMI | 68,2% |
| LaBSE palavra isolada | 69,0% |
| LaBSE com contexto (média de 16 frases) | 71,2% |
| **MUSE (baseline)** | **82,9%** |
| Todas as representações + grafia | 84,3% (p = 0,30 contra o MUSE: diferença não significativa) |

**Resposta à pergunta de pesquisa: não.** O LaBSE comprime os pares de grafia parecida perto de cosseno 1
(0,96 nos cognatos contra 0,88 nos falsos amigos), e a média de frases capta o tema, não o sentido da palavra.
O BoW + PPMI perde em acurácia, mas explica as decisões: *oficina* ES aparece com "correios, patentes,
postal", e PT com "mecânica, costura, têxtil".

## 6. Avaliação crítica

### Pontos fortes
- **Pergunta clara e testável**, com baseline publicado e protocolo idêntico ao do artigo (validação cruzada de 5 folds).
- **Reprodutível:** dados baixados por script, versões fixadas, semente fixa, notebooks executados com
  as saídas salvas e tabelas exportadas em CSV e Markdown.
- **Cuidado com vazamento:** os pares da lista anotada foram retirados do léxico usado para aprender a transformação.
- **Descoberta útil logo cedo:** o LaBSE é excelente em frases, mas fraco em palavras isoladas de grafia diferente,
  o que redirecionou a Fase 2 antes de se gastar tempo na variante errada.

### Limitações e riscos
- **Comparação imperfeita com o artigo:** cobertura de 89,2% aqui, contra 97,9% lá. O 83,3% não pode ser lido
  como "superamos Castro".
- **Dataset pequeno e ruidoso:** 713 pares únicos, com erros de digitação e rótulos discutíveis
  (*fortalecimiento / fortalecimiento*, *guitarra / guitarra* como falso amigo). O intervalo de ±2,7 pontos já é
  da ordem das diferenças entre modelos.
- **Binarização:** falsos amigos parciais (um sentido em comum e outro diferente) são forçados a uma das classes.
- **A hipótese corre risco:** com a palavra isolada, o LaBSE se apoia na forma e não no significado. Depende de a
  variante com contexto funcionar.
- **Só CPU:** codificar o vocabulário com o LaBSE leva cerca de 12 minutos. A mineração na Wikipedia precisa
  limitar o tamanho do vocabulário.

### Recomendações para a Fase 2 — situação
1. ✅ LaBSE com contexto avaliado como experimento principal, com um controle de vocabulário.
2. ✅ Todos os modelos foram avaliados no mesmo subconjunto (584 pares), e o LaBSE também na cobertura total (713).
3. ⏳ Revisar os rótulos suspeitos e reportar os resultados com a lista original e com a lista corrigida.
   A análise de erros (2.3) dá evidência: os 57 falsos amigos que o MUSE chama de cognatos são quase
   todos parciais (*guitarra*, *copa*, *reforma*), com contextos BoW tão parecidos quanto os de cognatos.
   Há também cognatos trocados, como *tienda / tenda*. A relação está em `data/processed/fase2_erros_muse.csv`.
4. ✅ Teste de McNemar exato contra o baseline.

### Pendências e riscos da Fase 2
- **Mineração com ruído conhecido:** no grupo de grafia diferente, o topo traz vizinhos ortográficos sem
  relação de origem (*vacuna / lacuna*) e flexões que não se correspondem (*estuvo / estudo*). O filtro de
  maiúsculas tirou 4.634 nomes próprios, mas sobram alguns. **Validado:** na grafia diferente, a
  precisão é alta (94%), mas a taxa de base também é. Na grafia idêntica, a precisão é 44% (60% contando os
  parciais), e os erros vêm de locuções (*sin embargo*, *pese a*) e de diferenças de domínio entre as
  Wikipedias (*partidas*, *parada*). Retirar os pares que já estão no dicionário MUSE sobe a precisão
  total de 69% para 78%.
- **Validação com um só anotador:** a amostra tem 100 pares e não tem concordância entre anotadores.
- **Probabilidade saturada:** centenas de candidatos têm P ≈ 1,0. O ranking dentro do topo é, na prática,
  a ordem do cosseno MUSE.
- **LaBSE de token não testado:** só se testou a média de frases. Os vetores contextuais da própria
  palavra (camadas internas) ficam como trabalho futuro.

## 7. Conclusão

O projeto está bem fundamentado: o problema é real, a abordagem tem base na literatura e o baseline
já está reproduzido com resultados sólidos. A Fase 1 entregou o que prometia e, de quebra, uma evidência que
melhora o desenho da Fase 2. O maior risco não é técnico, mas científico: o LaBSE pode não superar o
MUSE para palavras. Mesmo nesse caso, um resultado negativo bem medido responde à pergunta de pesquisa.

**Atualização (Fase 2):** o risco se confirmou, e está medido. O LaBSE fica 11 a 14 pontos abaixo do
MUSE (p < 0,0001), e somá-lo ao MUSE não traz ganho significativo. A mineração produziu 11.605 candidatos
ranqueados. Na validação manual, a precisão estrita foi de 44% na grafia idêntica e de 94% na grafia
diferente. Isso dá cerca de 110 e 235 falsos amigos novos nos 250 primeiros de cada grupo. A análise de
erros mostra que boa parte dos "erros" do baseline são falsos amigos parciais da própria lista. O
relatório final está em [`relatorio.md`](relatorio.md).
