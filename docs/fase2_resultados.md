# Fase 2 — Resultados (2.1, 2.2 e 2.3)

Relatório das etapas 2.1 (classificação com LaBSE e BoW + PPMI), 2.2 (mineração de candidatos novos) e
2.3 (validação manual e análise de erros) de [`projeto.md`](projeto.md).

## Como reproduzir

```bash
.venv/bin/python src/download_data.py   # agora também baixa a amostra da Wikipedia (~490 MB compactados)
cd notebooks
../.venv/bin/jupytext --to ipynb --execute 04_classificacao.py   # ~30 min na 1ª vez (LaBSE em CPU)
../.venv/bin/jupytext --to ipynb --execute 05_mineracao.py       # ~7 min
../.venv/bin/jupytext --to ipynb --execute 06_validacao.py       # ~1 min (precisa dos rótulos manuais)
```

## Dados novos

| Recurso | Origem | Tamanho |
|---|---|---|
| Amostra da Wikipedia ES 2021 | Leipzig Corpora Collection (`spa_wikipedia_2021_1M`, CC BY) | 1 milhão de frases, 20,4 milhões de tokens, 413 mil palavras distintas |
| Amostra da Wikipedia PT 2021 | Leipzig Corpora Collection (`por_wikipedia_2021_1M`, CC BY) | 1 milhão de frases, 18,3 milhões de tokens, 370 mil palavras distintas |

Tokenização: só letras, em minúsculas (`ffcore.tokenize`). O corpus tokenizado fica em cache em
`data/processed/wiki.{es,pt}.*`.

## 2.1 Classificação (`notebooks/04_classificacao.ipynb`)

### Representações

| Representação | Vetor | Dimensões |
|---|---|---:|
| BoW + PPMI | Coocorrência ±5 na Wikipedia → PPMI (α = 0,75). Os contextos ES são levados à tradução PT pelo dicionário MUSE (sem os pares da lista) | 13.352 palavras de contexto PT |
| MUSE (baseline) | fastText alinhado | 300 |
| LaBSE palavra | A palavra isolada no LaBSE | 768 |
| LaBSE contexto | Média do LaBSE de até 16 frases da Wikipedia com a palavra (8.707 frases ES, 8.712 PT) | 768 |

Todas usam as mesmas 3 features de Castro et al. (2018).

### Subconjunto comum

Para comparar de forma justa, todos os modelos são avaliados nos mesmos **584 pares** (280 cognatos e
304 falsos amigos): as duas palavras estão no MUSE e aparecem ao menos 5 vezes na amostra da Wikipedia
de cada língua.

### Cosseno médio ES–PT por classe

| Representação | Cognato | Falso amigo | Diferença |
|---|---:|---:|---:|
| BoW + PPMI | 0,220 | 0,106 | 0,114 |
| MUSE | 0,722 | 0,465 | **0,257** |
| LaBSE palavra | 0,956 | 0,883 | 0,073 |
| LaBSE contexto | 0,872 | 0,817 | 0,055 |

O LaBSE comprime tudo perto de 1. Duas palavras de grafia parecida ficam quase sempre muito próximas,
sejam cognatos ou falsos amigos.

### Validação cruzada de 5 folds (584 pares)

| Features | SVM | Regressão logística |
|---|---:|---:|
| Só grafia | 58,6% | 57,4% |
| BoW + PPMI | 68,2% | 68,2% |
| LaBSE palavra | 69,0% | 68,3% |
| LaBSE palavra (vocab. da lista, controle) | 71,4% | 69,9% |
| LaBSE contexto | 71,2% | 71,8% |
| **MUSE (baseline)** | **82,9% ± 1,4** | **83,4% ± 1,4** |
| MUSE + LaBSE contexto | 82,0% | 82,7% |
| MUSE + BoW + PPMI | 82,9% | 83,6% |
| Todas + grafia | 84,3% ± 2,5 | 84,6% ± 1,5 |

Teste de McNemar exato contra o baseline MUSE (SVM, predições fora do fold):

| Alternativa | Acurácia | p-valor |
|---|---:|---:|
| BoW + PPMI | 68,2% | < 0,0001 (pior) |
| LaBSE palavra | 69,0% | < 0,0001 (pior) |
| LaBSE contexto | 71,2% | < 0,0001 (pior) |
| MUSE + LaBSE contexto | 82,0% | 0,18 |
| Todas + grafia | 84,3% | 0,30 |

Outros resultados:
- **Split oficial** (476 de treino e 108 de teste): MUSE 84,3% (SVM) / 87,0% (LogReg); LaBSE contexto
  74,1% / 75,0%; todas + grafia 87,0% / 84,3%.
- **LaBSE na cobertura total** (713 pares, sem depender do MUSE nem do corpus): 68,2% (SVM).

### Resposta à pergunta de pesquisa

**Não.** Para palavras, o LaBSE não detecta falsos amigos melhor que o MUSE, nem com a palavra isolada
nem com a palavra em contexto: ele fica 11 a 14 pontos abaixo, com p < 0,0001. Somar o LaBSE ao MUSE
também não ajuda de forma significativa. É o resultado negativo que o REVIEW apontava como risco. Agora
ele está medido, com um controle:

- O **controle com vocabulário pequeno** (71,4%) chega ao nível do LaBSE com contexto (71,2%). Então o
  ganho do contexto sobre a palavra isolada vem quase todo do tamanho do vocabulário de comparação, não
  do contexto.
- **Por quê:** o LaBSE foi treinado para alinhar *frases* traduzidas. A média de frases que contêm uma
  palavra capta o *tema* das frases (biografia, geografia, esporte), que é parecido nas duas Wikipedias,
  e não o sentido específico da palavra.

### O BoW + PPMI explica as decisões

O BoW perde em acurácia, mas é o único modelo interpretável: as dimensões são palavras. Palavras de
contexto com maior PPMI (o lado ES já traduzido para PT):

| Par | Rótulo | cos BoW | Contextos ES | Contextos PT |
|---|---|---:|---|---|
| exquisito / esquisito | falso amigo | 0,05 | delicado, sutil, poético, sabor | feio, peculiar, crazy |
| polvo / polvo | falso amigo | 0,03 | nuvem, leite, cacau, solúvel | tentáculos, cozido, tubarões |
| oficina / oficina | falso amigo | 0,13 | correios, patentes, postal, estatística | mecânica, costura, têxtil, forno |
| cena / cena | falso amigo | 0,16 | gala, almoço, natal, elegante | filmar, créditos, indie |
| ciudad / cidade | (fora da lista) | 0,68 | centro, povoada, velha | centro, vizinha, muralhas, bairros |

Essas listas são o material da análise de erros (2.3). Os 210 pares em que os modelos discordam estão em
`data/processed/fase2_discordancias.csv`, com os contextos de cada lado.

## 2.2 Mineração (`notebooks/05_mineracao.ipynb`)

| Etapa | Pares |
|---|---:|
| Vocabulário: 30 mil palavras mais frequentes por língua (≥ 4 letras, no MUSE) | — |
| Pares com similaridade de edição ≥ 0,8, fora da lista anotada | 41.527 |
| Um candidato por palavra ES e por palavra PT | 16.239 |
| Sem nomes próprios (> 50% das ocorrências com maiúscula no meio da frase) | **11.605** |

**Classificador:** MUSE + grafia com regressão logística, treinado com os 636 pares anotados. Foi o mais
forte entre os modelos baratos: as variantes LaBSE e BoW não superaram o MUSE, e "todas + grafia" não é
significativamente melhor e custaria encodar o LaBSE para dezenas de milhares de palavras.

### Grupos

| Faixa de P(falso amigo) | Grafia idêntica | Grafia diferente | % já no dicionário (idêntica / diferente) |
|---|---:|---:|---:|
| ≥ 0,9 (muito provável) | 184 | 639 | 26% / 2% |
| 0,7–0,9 | 350 | 260 | 55% / 25% |
| 0,5–0,7 | 633 | 287 | 68% / 47% |
| < 0,5 (cognato provável) | 6.199 | 3.053 | 82% / 80% |

Quanto maior a probabilidade, menor a fração de pares que o dicionário MUSE já dá como tradução. Essa
fração cai de 82% para 26% nos idênticos, o que é coerente com o ranking.

**Topo do grupo de grafia idêntica:** *reto*, *relevo*, *neta*, *pelos*, *término*, *rodada*, *borda*,
*arrojado*, *sola*, *malas*, *fundo*, *fechada*. Há falsos amigos claros, como *reto* (ES "desafio" /
PT "reto") e *neta* (ES "líquida" / PT "neta"). Outros devem ser parciais: *pelos* é o plural de *pelo*
("cabelo") nas duas línguas, mas em PT também é a contração "por + os". A validação manual decide.

**Topo do grupo de grafia diferente** (falsos amigos ortográficos, sem relação de origem): *vacuna /
lacuna*, *herida / gerida*, *limpiar / limiar*, *prensa / pensa*, *rango / frango*, *feria / ferida*,
*cuento / cento*. Também aparecem flexões que não se correspondem (*recorren / recorreu*,
*estuvo / estudo*), uma fonte de erro a registrar na validação.

Arquivos: `results/tables/mineracao_candidatos.csv` (os 11.605 candidatos ranqueados),
`mineracao_grupos.md` e `mineracao_top20_{identicos,diferentes}.md`.

## 2.3 Validação manual e análise de erros (`notebooks/06_validacao.ipynb`)

### Precisão da mineração

Amostra cega de 100 pares (50 por grupo, sorteados entre os 250 mais prováveis de cada um), rotulada à
mão com os critérios: `falso amigo` (nenhum sentido principal em comum), `parcial` (um sentido em comum
e outro diferente), `cognato` e `erro` (nome próprio, palavra estrangeira, tokenização).
**Precisão estrita** conta só `falso amigo`; **ampla** soma `parcial`. Intervalos de Wilson a 95%.

| Grupo | Falso amigo | Parcial | Cognato | Erro | Precisão estrita | Precisão ampla |
|---|---:|---:|---:|---:|---:|---:|
| Grafia idêntica | 22 | 8 | 19 | 1 | **44%** (31–58%) | **60%** (46–72%) |
| Grafia diferente | 47 | 2 | 1 | 0 | **94%** (84–98%) | **98%** (90–100%) |
| Total | 69 | 10 | 20 | 1 | 69% (59–77%) | 79% (70–86%) |

Extrapolando para os 250 primeiros de cada grupo: cerca de **110 falsos amigos novos de grafia idêntica**
(IC 78–144) e **235 de grafia diferente** (IC 209–245), todos fora da lista anotada.

| Subgrupo | n | Precisão estrita | Precisão ampla |
|---|---:|---:|---:|
| Idêntica, metade de cima de P(falso amigo) | 25 | 68% | 76% |
| Idêntica, metade de baixo | 25 | 20% | 44% |
| Diferente, metade de cima | 25 | 88% | 96% |
| Diferente, metade de baixo | 25 | 100% | 100% |
| Par já no dicionário MUSE | 21 | 33% | 48% |
| Par fora do dicionário | 79 | 78% | 87% |

Leitura:
- **Grafia idêntica:** o ranking funciona. A metade de cima tem mais que o triplo da precisão da
  metade de baixo (68% × 20%). É o grupo mais interessante: falsos amigos "clássicos" como *reto*, *chapa*,
  *sino*, *rodada*, *arrojado*, *criado*, *tópico*, *acreditar*, *precisar*.
- **Grafia diferente:** a precisão é alta, mas o mérito é pequeno. Dois vizinhos de edição sem origem
  comum (*vacunas / lacunas*, *pegamento / pagamento*, *agosto / gosto*) quase sempre têm sentidos
  diferentes, e a precisão não cai na metade de baixo. São falsos amigos ortográficos, úteis para uma
  lista didática, mas a taxa de base desse grupo já é alta.
- **Dicionário como filtro:** os pares que o dicionário MUSE já traduz um pelo outro têm só 33% de
  precisão. Retirá-los é um pós-filtro barato que sobe a precisão total de 69% para 78%.

### Por que a mineração erra (os 20 cognatos no topo)

| Rótulo | n | cos MUSE (mediana) | Grafia | Frequência mínima | % no dicionário |
|---|---:|---:|---:|---:|---:|
| Falso amigo | 69 | 0,20 | 0,86 | 45 | 10% |
| Parcial | 10 | 0,44 | 1,00 | 72 | 30% |
| Cognato | 20 | 0,46 | 1,00 | 77 | 55% |

Os cognatos do topo têm cosseno MUSE intermediário (0,4–0,5), e quase todos têm grafia idêntica.
Três causas, visíveis nos contextos do BoW:
1. **Locuções gramaticais.** O uso dominante da palavra numa língua é uma locução, e o vetor da palavra
   herda esse uso. *embargo* aparece 19.264 vezes em ES contra 54 em PT, quase sempre em *sin embargo*
   ("porém"). Os contextos ES são "sem, rejeitou, nunca". O mesmo vale para *pese* (*pese a*), *detrás*
   (*detrás de*), *cabe* e *vale* (*cabe destacar*, *vale mencionar*).
2. **Diferença de domínio na Wikipedia.** O sentido em comum existe, mas cada Wikipedia usa a palavra
   num tema. *partidas* aparece com xadrez e jogos online em ES (multiplayer, fischer) e com futebol em
   PT (gols, ida). *parada* aparece com transporte em ES (táxis, comboios) e com paradas de sucesso em
   PT (billboard, singles). *mando* aparece com militares em ES (coronel, regimento) e com o mando de
   campo do futebol em PT.
3. **Palavras raras ou de corpus pequeno** (*serrana*, *bata*, *largamente*), em que o vetor MUSE é
   ruidoso.

Um rótulo parece trocado: *desecho / desfecho* está como `cognato`, mas ES "resíduo" e PT "desenlace"
não têm sentido em comum. Os contextos do BoW confirmam (reciclagem, sólidos × trágico, sangrento).
Corrigido, a precisão estrita da grafia diferente iria a 96%. A tabela acima mantém o rótulo original.

### Erros do classificador na lista anotada

Predições fora do fold do baseline MUSE (SVM, os mesmos folds do notebook 04) nos 584 pares:
**100 erros** (82,9%), sendo 57 falsos amigos classificados como cognatos e 43 o contrário. A
lista completa, com os contextos BoW, está em `data/processed/fase2_erros_muse.csv`.

| Resultado | Pares | cos MUSE | cos BoW (mediana) | Frequência mínima |
|---|---:|---:|---:|---:|
| Acerto | 484 | 0,63 | — | 67 |
| Falso amigo → cognato | 57 | 0,69 | 0,16 | 164 |
| Cognato → falso amigo | 43 | 0,57 | 0,09 | 49 |

Mediana do cosseno BoW por classe real: cognatos acertados 0,19; falsos amigos acertados 0,07.

**Falsos amigos tomados por cognatos: são quase todos parciais.** Os contextos BoW dessas palavras são
tão parecidos quanto os de cognatos (0,16 × 0,19). O sentido compartilhado domina o uso na Wikipedia:
- *guitarra*: tocar, bateria, teclados nos dois lados. O PT distingue guitarra de violão, mas o sentido
  "guitarra elétrica" é comum.
- *copa*: libertadores, uefa, fifa nos dois lados.
- *reforma*: constitucional, protestante, administrativa nos dois lados.
- *gabinete*: ministros, ministerial nos dois lados.
- Também *jugar / jogar*, *oferta*, *reparar*, *tío / tio*, *población / população*.

Isso confirma, com os dados, a recomendação do REVIEW. A lista de Castro et al. inclui como
"falso amigo" muitos pares parciais, cujo sentido principal é o mesmo. Nenhuma representação
distribucional os separa, porque o contexto típico de fato coincide.

**Cognatos tomados por falsos amigos: o vetor capta um uso particular ou é ruidoso.**
- **Nomes próprios e prêmios:** *bello / belo* (PT: Belo Horizonte, metropolitana, minas) e
  *indicado* (PT: indicado ao Oscar, Grammy, Emmy).
- **Polissemia com um sentido dominante diferente:** *bajo / baixo* (ES: sob tutela, sob supervisão;
  PT: o instrumento baixo, nível, preço).
- **Adjetivos eruditos raros**, com poucos contextos e cosseno BoW quase nulo (*inefable*, *indomable*,
  *incontable*, *inepto*, *impune*, *ídem*).
- **Rótulo suspeito:** *tienda / tenda* (ES "loja" / PT "barraca") está como cognato, mas é um falso
  amigo conhecido. Os contextos BoW (antiguidades, store ×
  garçonete, dormia) apontam a mesma coisa.

**A frequência não explica os erros.** A acurácia por quartil de frequência é 81%, 89%, 78% e 84%,
sem tendência. Os erros vêm do tipo de palavra (parcial, polissêmica, locução), não da raridade.

**Viés da lista:** 169 dos 280 cognatos do subconjunto (60%) começam com *i* (*impune*, *incógnito*,
*indeleble*, ...). Isso indica uma coleta em ordem alfabética. A taxa de erro nesses pares (15%) é
igual à dos demais (16%), então o viés não favorece o modelo. Mas a lista não representa o léxico.
