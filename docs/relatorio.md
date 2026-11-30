# Parecidas, mas não iguais

**Minerando falsos amigos português–espanhol com recuperação cross-lingual e classificação**

Relatório final — Aplicações de Aprendizado de Máquina e Mineração de Dados — ICMC-USP

---

## Resumo

Falsos amigos são pares de palavras de grafia parecida e significado diferente, como *exquisito*
("delicioso") e *esquisito* ("estranho"). Este trabalho investiga se embeddings multilíngues de frase
(LaBSE) detectam falsos amigos espanhol–português melhor que embeddings estáticos alinhados (MUSE).
Reimplementamos o método de Castro et al. (2018) sobre vetores MUSE: o baseline chega a 83% de
acurácia. Depois comparamos, nos mesmos 584 pares e com as mesmas features, quatro representações:
grafia, contagem de contexto (BoW + PPMI), LaBSE da palavra isolada e LaBSE da palavra em contexto
(média de frases da Wikipedia). **A resposta é negativa.** O LaBSE fica entre 69% e 71%, 12 a 14 pontos
abaixo do MUSE (McNemar, p < 0,0001), e somá-lo ao MUSE não traz ganho significativo. O motivo é que o
LaBSE comprime quase todos os pares de grafia parecida perto de cosseno 1. Por fim, aplicamos o
classificador MUSE a 41 mil pares de grafia parecida minerados na Wikipedia. A validação manual de 100
candidatos deu precisão de 44% (60% com os parciais) entre os de grafia idêntica e de 94% entre os de
grafia diferente. Isso equivale a cerca de 110 e 235 falsos amigos novos nos 250 primeiros de cada
grupo. A análise de erros mostra que boa parte dos erros do baseline são falsos amigos *parciais* da
própria lista anotada, que nenhuma representação distribucional consegue separar.

## 1. Introdução

Português e espanhol compartilham boa parte do léxico. Sepúlveda Torres & Aluísio (2011) estimam que
cerca de 20% dos cognatos ES–PT são falsos amigos:

| Palavra | em ES | em PT |
|---|---|---|
| exquisito / esquisito | delicioso | estranho |
| embarazada / embaraçada | grávida | constrangida |
| polvo / polvo | pó | animal marinho |
| oficina / oficina | escritório | ateliê, mecânica |
| apellido / apelido | sobrenome | alcunha |

Esses pares enganam estudantes, tradutores e sistemas de tradução automática. Listas de falsos amigos
servem para ensino, dicionários e ferramentas de escrita, mas são feitas à mão e cobrem poucas
centenas de pares.

O problema é de **mineração de texto não estruturado**. A grafia de um par não diz se ele é falso
amigo: o sinal está no *uso* das palavras em texto, e é isso que os embeddings capturam. O projeto
combina três tarefas:
1. **Recuperação cross-lingual:** levar palavras das duas línguas a um espaço vetorial comum.
2. **Classificação:** separar cognatos de falsos amigos a partir de features de significado e de grafia.
3. **Mineração e agrupamento:** encontrar falsos amigos novos em corpora da Wikipedia.

**Pergunta de pesquisa:** embeddings multilíngues de frase (LaBSE), treinados com pares de tradução,
detectam falsos amigos melhor que embeddings estáticos alinhados (MUSE)?

**Hipótese inicial:** sim, porque a supervisão bilíngue do LaBSE deveria capturar melhor a distância
semântica entre palavras de grafia parecida.

## 2. Trabalhos relacionados

- **Sepúlveda Torres & Aluísio (2011)** criaram a lista anotada ES–PT usada aqui e classificaram os pares
  com medidas ortográficas e aprendizado de máquina.
- **Castro, Bonanata & Rosá (2018)** propuseram um método de alta cobertura baseado em embeddings:
  word2vec treinado na Wikipedia de cada língua, uma transformação linear entre os espaços (Mikolov et
  al., 2013) e três features por par (distância de cosseno, posição no ranking de vizinhos e distância
  aos vizinhos). Com SVM, obtiveram 77,28% de acurácia com 97,91% de cobertura. É o nosso baseline.
- **Mitkov et al. (2007)** extraíram cognatos e falsos amigos de corpora comparáveis com medidas
  distribucionais, ideia retomada na nossa variante BoW.
- **Representações.** Seguimos três gerações:
  - **Contagem de contexto com PMI** (Church & Hanks, 1990), traduzida entre línguas por dicionário
    (Fung, 1998; Rapp, 1999).
  - **Embeddings estáticos:** fastText (Bojanowski et al., 2017) alinhados entre línguas pelo MUSE
    (Conneau et al., 2018). Segundo Levy & Goldberg (2014), esses vetores equivalem a fatorar a matriz PMI.
  - **Embeddings multilíngues de frase:** LASER (Artetxe & Schwenk, 2019) e LaBSE (Feng et al.,
    2022), o estado da arte em recuperação de frases traduzidas.

A contribuição deste trabalho é comparar as três gerações no mesmo protocolo para falsos amigos ES–PT,
testar o LaBSE com contexto e minerar candidatos novos com validação manual.

## 3. Dados

| Recurso | Uso | Tamanho |
|---|---|---|
| Lista anotada (Sepúlveda & Aluísio, 2011), repositório `pln-fing-udelar/false-friends` | Treino e avaliação | 718 pares binários: 338 cognatos e 380 falsos amigos (713 únicos) |
| Vetores fastText alinhados MUSE `wiki.multi.{es,pt}` | Baseline | 200 mil palavras × 300 dimensões por língua |
| Dicionário bilíngue MUSE ES–PT | Tradução das dimensões BoW; filtro da mineração | ~107 mil pares |
| Tatoeba ES–PT (OPUS; Tiedemann, 2012) | Avaliação da recuperação de frases | 70.487 pares de frases |
| Wikipedia ES e PT 2021, Leipzig Corpora Collection (Goldhahn et al., 2012) | Contextos, BoW, mineração | 1 milhão de frases por língua (20,4 e 18,3 milhões de tokens) |
| LaBSE (`sentence-transformers/LaBSE`) | Representação proposta | 768 dimensões |

Achados da análise exploratória:
- **A grafia aponta para o lado errado.** Os falsos amigos da lista têm grafia *mais* parecida que os
  cognatos: similaridade de edição média de 0,89 contra 0,83, e 52% têm grafia idêntica, contra 36%
  dos cognatos.
- **O significado separa as classes.** O cosseno MUSE médio é 0,72 nos cognatos e 0,46 nos falsos amigos.
- **Há ruído nos rótulos.** Vários "falsos amigos" são parciais (*guitarra*, *jugar / jogar*), há
  cognatos discutíveis (*tienda / tenda*) e erros de digitação (*fortalecimiento / fortalecimiento*).

## 4. Método

```
lista anotada ──► representação ES e PT ──► 3 features de Castro ──► SVM / LogReg ──► cognato × falso amigo
                  grafia · BoW+PPMI ·         (+ grafia)                    │
                  MUSE · LaBSE                                              ▼
Wikipedia ES/PT ──► pares de grafia ≥ 0,8 ──► classificador MUSE ──► ranking por grupo ──► validação manual
```

### 4.1 Representações

| Representação | Como é construída | Dimensões |
|---|---|---:|
| **Grafia** | Similaridade de Levenshtein normalizada (`rapidfuzz`) | 1 |
| **BoW + PPMI** | Coocorrência numa janela de ±5 palavras, sem cruzar frases, na Wikipedia. Pesos PPMI com suavização α = 0,75. Cada palavra de contexto ES é levada à sua tradução PT mais frequente pelo dicionário MUSE, do qual saem antes os pares com palavras da lista (sem vazamento). | 13.352 |
| **MUSE** | fastText alinhado, usado como está (T = identidade) | 300 |
| **LaBSE palavra** | A palavra isolada codificada pelo LaBSE | 768 |
| **LaBSE contexto** | Média dos embeddings LaBSE de até 16 frases da Wikipedia que contêm a palavra | 768 |

### 4.2 Features e classificadores

Para cada representação calculamos as 3 features de Castro et al. (2018), definidas em relação a um
vocabulário PT:
- a distância de cosseno entre a palavra ES e a PT;
- a posição da palavra PT no ranking de vizinhos da ES;
- a soma das distâncias da palavra ES aos seus 5 vizinhos mais próximos.

Os classificadores são StandardScaler + SVM (RBF) ou regressão logística.

**Protocolo.**
- **Subconjunto comum:** 584 pares (280 cognatos e 304 falsos amigos) cujas duas palavras estão no MUSE
  e aparecem ao menos 5 vezes na amostra da Wikipedia de cada língua. Todas as representações são
  avaliadas nesses mesmos pares.
- **Validação:** cruzada estratificada de 5 folds (semente 42), mais o split oficial de treino e teste.
- **Comparação com o baseline:** teste de McNemar exato sobre as predições fora do fold.
- **Controle:** o LaBSE palavra com o vocabulário restrito às palavras da lista, para separar o efeito
  do contexto do efeito do tamanho do vocabulário de comparação.

### 4.3 Mineração

1. **Vocabulário:** as 30 mil palavras mais frequentes de cada Wikipedia com ao menos 4 letras e
   presentes no MUSE.
2. **Pares de grafia parecida:** similaridade de edição ≥ 0,8 (`rapidfuzz.cdist`), excluídos os pares
   da lista anotada. Resultam 41.527 pares.
3. **Classificação:** features MUSE + grafia com regressão logística, treinada nos 636 pares anotados
   cobertos pelo MUSE. Esse é o modelo mais forte entre os baratos de aplicar.
4. **Agrupamento:**
   - um candidato por palavra ES e por palavra PT (16.239 pares);
   - retirada de nomes próprios pela proporção de maiúsculas no meio da frase (−4.634);
   - separação em grafia idêntica × diferente e em faixas de probabilidade.

   Restam **11.605 candidatos**.
5. **Validação manual:** uma amostra cega de 100 pares (50 por grupo, sorteados entre os 250 mais
   prováveis de cada um), apresentada sem a probabilidade, com os contextos BoW e uma frase de cada
   língua. Rótulos possíveis:
   - `falso amigo`: nenhum sentido principal em comum;
   - `parcial`: um sentido em comum e outro diferente;
   - `cognato`;
   - `erro`.

## 5. Resultados

### 5.1 Baseline e recuperação (Fase 1)

| Experimento | Resultado |
|---|---|
| Castro (MUSE) + SVM, 5 folds, 636 pares | **83,3% ± 2,7** de acurácia (o artigo original: 77,28%, com outra cobertura e word2vec) |
| Só grafia | 58,0% (a classe majoritária dá 52,7%) |
| Transformação linear aprendida em vez da identidade | 79,7%: o alinhamento do MUSE é melhor que o mapeamento aprendido |
| Tradução de palavras ES→PT, P@1 | MUSE 81,1% × LaBSE 77,3%. Com grafia diferente: **73,2% × 49,0%** |
| Tradução de frases do Tatoeba, P@1 | MUSE 77–81% × **LaBSE 99,1%** |

O LaBSE é excelente para frases, mas para uma palavra isolada se apoia na forma (subpalavras
compartilhadas). Esse resultado da Fase 1 já indicava o risco para a hipótese, e por isso a variante
com contexto passou a ser a principal da Fase 2.

### 5.2 Classificação: grafia × BoW × MUSE × LaBSE

![Acurácia por representação](../results/figures/fase2_acuracia.png)

| Features (584 pares, 5 folds) | SVM | Regressão logística | McNemar contra o MUSE (SVM) |
|---|---:|---:|---|
| Só grafia | 58,6% | 57,4% | — |
| BoW + PPMI | 68,2% | 68,2% | p < 0,0001 (pior) |
| LaBSE palavra | 69,0% | 68,3% | p < 0,0001 (pior) |
| LaBSE palavra, vocabulário da lista (controle) | 71,4% | 69,9% | — |
| LaBSE contexto | 71,2% | 71,8% | p < 0,0001 (pior) |
| **MUSE (baseline)** | **82,9% ± 1,4** | **83,4% ± 1,4** | — |
| MUSE + LaBSE contexto | 82,0% | 82,7% | p = 0,18 |
| MUSE + BoW + PPMI | 82,9% | 83,6% | — |
| Todas + grafia | 84,3% ± 2,5 | 84,6% ± 1,5 | p = 0,30 |

- **Split oficial** (476 de treino e 108 de teste): MUSE 84,3% / 87,0%; LaBSE contexto 74,1% / 75,0%;
  todas + grafia 87,0% / 84,3%.
- **LaBSE nos 713 pares**, sem a restrição de cobertura do MUSE: 68,2%.

**Por que o LaBSE perde.** O cosseno médio ES–PT mostra que o LaBSE comprime tudo perto de 1:

![Cosseno médio por classe](../results/figures/fase2_cosseno.png)

| Representação | Cognato | Falso amigo | Diferença |
|---|---:|---:|---:|
| BoW + PPMI | 0,220 | 0,106 | 0,114 |
| MUSE | 0,722 | 0,465 | **0,257** |
| LaBSE palavra | 0,956 | 0,883 | 0,073 |
| LaBSE contexto | 0,872 | 0,817 | 0,055 |

- **Palavra isolada:** o LaBSE foi treinado para aproximar frases traduzidas, e numa palavra solta as
  subpalavras compartilhadas dominam. *polvo* e *polvo* ficam quase idênticos.
- **Palavra em contexto:** a média de frases capta o *tema* das frases (biografia, geografia, esporte),
  parecido nas duas Wikipedias, e não o sentido da palavra.
- **O controle confirma:** o LaBSE palavra com vocabulário pequeno (71,4%) chega ao nível do LaBSE com
  contexto (71,2%). O ganho aparente do contexto vem do vocabulário de comparação.

**O BoW + PPMI perde em acurácia, mas explica as decisões.** As palavras de contexto mais fortes (o
lado ES já traduzido para PT) mostram por que um par é falso amigo:

| Par | Contextos ES | Contextos PT |
|---|---|---|
| exquisito / esquisito | delicado, sutil, poético, sabor | feio, peculiar |
| polvo / polvo | nuvem, leite, cacau, solúvel | tentáculos, cozido, tubarões |
| oficina / oficina | correios, patentes, postal | mecânica, costura, têxtil |
| cena / cena | gala, almoço, natal | filmar, créditos, indie |

### 5.3 Mineração

| Etapa | Pares |
|---|---:|
| Pares com grafia ≥ 0,8 entre as 30 mil palavras mais frequentes, fora da lista | 41.527 |
| Um candidato por palavra | 16.239 |
| Sem nomes próprios | **11.605** |

| P(falso amigo) | Grafia idêntica | Grafia diferente | % já no dicionário MUSE |
|---|---:|---:|---:|
| ≥ 0,9 | 184 | 639 | 26% / 2% |
| 0,7–0,9 | 350 | 260 | 55% / 25% |
| 0,5–0,7 | 633 | 287 | 68% / 47% |
| < 0,5 | 6.199 | 3.053 | 82% / 80% |

A fração de pares que o dicionário já dá como tradução cai de 82% para 26% conforme a probabilidade
sobe. É uma verificação externa de que o ranking faz sentido.

### 5.4 Validação manual

![Rótulos da amostra validada](../results/figures/validacao_rotulos.png)

| Grupo (50 pares cada) | Precisão estrita (IC 95%) | Precisão ampla, com parciais (IC 95%) | Falsos amigos estimados no top 250 |
|---|---:|---:|---:|
| Grafia idêntica | **44%** (31–58%) | **60%** (46–72%) | ~110 (78–144) |
| Grafia diferente | **94%** (84–98%) | **98%** (90–100%) | ~235 (209–245) |
| Total | 69% (59–77%) | 79% (70–86%) | — |

- **Grafia idêntica:** o ranking discrimina. A metade com maior probabilidade tem 68% de precisão; a
  outra metade, 20%.
  - Candidatos confirmados: *reto* (ES "desafio"), *chapa*, *sino* (ES "senão"), *rodada*, *arrojado*,
    *criado*, *tópico*, *acreditar* (ES "credenciar"), *precisar* (ES "especificar"), *fundo*, *posta*,
    *penas*, *galera*.
- **Grafia diferente:** a precisão é alta, mas a taxa de base também é. Dois vizinhos ortográficos sem
  origem comum quase sempre têm sentidos diferentes, e a metade de baixo do ranking acerta tanto quanto
  a de cima. Exemplos: *vacunas / lacunas*, *pegamento / pagamento*, *rango / frango*, *grasas / graças*.
- **Pós-filtro simples:** retirar os pares que o dicionário MUSE já traduz um pelo outro sobe a precisão
  total de 69% para 78%. Esses pares têm só 33% de precisão.

### 5.5 Análise de erros

**Erros da mineração.** Os 20 cognatos que o classificador pôs no topo têm cosseno MUSE intermediário
(mediana de 0,46, contra 0,20 nos falsos amigos confirmados). Os contextos BoW mostram três causas:
1. **Locuções.** O uso dominante da palavra é gramatical. *embargo* aparece 19.264 vezes em ES, quase
   sempre em *sin embargo* ("porém"), e só 54 vezes em PT. O mesmo vale para *pese (a)*, *detrás (de)*,
   *cabe* e *vale*.
2. **Domínio diferente em cada Wikipedia.**
   - *partidas*: xadrez e jogos em ES; futebol em PT.
   - *parada*: transporte em ES; paradas de sucesso em PT.
   - *mando*: militar em ES; mando de campo em PT.
3. **Palavras raras**, com vetores ruidosos (*serrana*, *bata*).

**Erros do baseline na lista anotada.** O MUSE comete 100 erros em 584 pares:

| Resultado | Pares | cos MUSE | cos BoW (mediana) |
|---|---:|---:|---:|
| Falso amigo tomado por cognato | 57 | 0,69 | 0,16 |
| Cognato tomado por falso amigo | 43 | 0,57 | 0,09 |
| Para comparação: cognatos e falsos amigos acertados | 237 / 247 | — | 0,19 / 0,07 |

- **Falsos amigos tomados por cognatos são quase todos parciais.** Os contextos BoW deles (0,16) são
  tão parecidos quanto os dos cognatos (0,19): o sentido compartilhado domina o uso. Exemplos:
  - *guitarra*: tocar, bateria, teclados nos dois lados;
  - *copa*: libertadores, uefa, fifa;
  - *reforma*: constitucional, protestante;
  - *gabinete*: ministros, ministerial;
  - também *oferta* e *jugar / jogar*.

  Nenhuma representação distribucional separa esses pares, porque o contexto típico de fato coincide.
  Isso indica um teto imposto pelos próprios rótulos.
- **Cognatos tomados por falsos amigos:**
  - **Nomes próprios:** *belo* (Belo Horizonte) e *indicado* (indicado ao Oscar).
  - **Polissemia:** *bajo / baixo*, que em PT é também o instrumento.
  - **Adjetivos eruditos raros**, com contextos quase vazios (*inefable*, *indomable*, *impune*).
  - **Rótulo provavelmente errado:** *tienda / tenda* (ES "loja" / PT "barraca") está como cognato.
- **A frequência não explica os erros.** A acurácia por quartil de frequência é 81%, 89%, 78% e 84%.
- **Viés da lista:** 60% dos cognatos do subconjunto começam com *i*, o que sugere uma coleta em ordem
  alfabética. Não afeta a taxa de erro (15% × 16%), mas limita a representatividade da lista.

## 6. Discussão

**Resposta à pergunta de pesquisa: não.** Para detectar falsos amigos no nível da palavra, embeddings
estáticos alinhados (MUSE) são claramente melhores que embeddings multilíngues de frase (LaBSE), com a
palavra isolada ou em contexto. A supervisão bilíngue do LaBSE otimiza a *equivalência de frases
traduzidas*, e não a distância entre sentidos de palavras. O espaço resultante é anisotrópico: quase
tudo que tem forma parecida fica próximo. A informação que falta ao LaBSE já está nos vetores MUSE,
e somá-lo não traz ganho significativo (p = 0,18).

**O que limita o desempenho.** A análise de erros sugere que o teto de ~84% vem mais dos rótulos que
das representações. Mais da metade dos erros do baseline são falsos amigos parciais, cujo uso dominante
é igual nas duas línguas. Um trabalho futuro deveria tratar o problema em três classes (cognato,
parcial, falso amigo) ou no nível do sentido, e não da palavra.

**Mineração.** O método encontra falsos amigos novos com precisão útil quando é avaliado por grupo:
cerca de 110 de grafia idêntica entre os 250 mais prováveis, e muitos não estão em listas clássicas.
O grupo de grafia diferente tem precisão alta, mas é a parte menos informativa. Três ajustes simples
melhorariam a lista:
1. retirar os pares que o dicionário já traduz entre si;
2. detectar locuções (*sin embargo*) antes de calcular os vetores;
3. usar corpora de domínio mais geral que a Wikipedia.

**Desvios em relação à proposta.**
- **Agrupamento:** o k-means / HDBSCAN previsto foi substituído por grupos definidos pela grafia e por
  faixas de probabilidade. Com 3 a 4 features por par, os agrupamentos não supervisionados só
  reproduziriam essas faixas, e os grupos explícitos são mais interpretáveis para a validação.
- **FAISS:** não foi necessário. A busca exata com numpy em 50 mil palavras e o `rapidfuzz.cdist` na
  mineração rodam em minutos em CPU.
- **Features:** a frequência foi usada na análise de erros, e não como feature.

**Limitações.**
- **Validação:** um só anotador, sem medida de concordância, e 50 pares por grupo, o que dá intervalos
  de ±12 pontos.
- **Corpus:** a amostra da Wikipedia tem 1 milhão de frases por língua. Palavras raras têm poucos
  contextos.
- **LaBSE:** testamos a média de frases, mas não os vetores contextuais do próprio token (camadas
  internas do Transformer). Essa variante poderia isolar o sentido da palavra melhor que a média.
- **Lista anotada:** tem rótulos ruidosos e um viés alfabético. Não reportamos os resultados com uma
  lista corrigida.

## 7. Conclusão

Reproduzimos o baseline de Castro et al. (2018) com vetores MUSE (83% de acurácia) e mostramos, com
testes de significância e um controle, que o LaBSE não o supera para detectar falsos amigos
ES–PT (69–71%), nem com a palavra isolada nem em contexto. A contagem de contexto com PPMI perde
em acurácia, mas é a única representação que explica as decisões, e foi o instrumento da análise de
erros. Ela mostrou que boa parte dos erros restantes são falsos amigos parciais. Aplicado à Wikipedia,
o classificador produziu 11.605 candidatos ranqueados. A validação manual estima cerca de 110 falsos
amigos novos de grafia idêntica e 235 de grafia diferente entre os 250 primeiros de cada grupo.

O resultado negativo é útil: para relações de sentido entre palavras de línguas próximas, um modelo
"maior e mais moderno" não substitui embeddings de palavra bem alinhados.

## Referências

- Artetxe, M. & Schwenk, H. (2019). Massively Multilingual Sentence Embeddings for Zero-Shot
  Cross-Lingual Transfer and Beyond. *TACL*, 7, pp. 597–610.
- Bojanowski, P., Grave, E., Joulin, A. & Mikolov, T. (2017). Enriching Word Vectors with Subword
  Information. *TACL*, 5, pp. 135–146.
- Castro, S., Bonanata, J. & Rosá, A. (2018). A High Coverage Method for Automatic False Friends
  Detection for Spanish and Portuguese. *VarDial 2018*, pp. 29–36.
- Church, K. W. & Hanks, P. (1990). Word Association Norms, Mutual Information, and Lexicography.
  *Computational Linguistics*, 16(1), pp. 22–29.
- Conneau, A., Lample, G., Ranzato, M., Denoyer, L. & Jégou, H. (2018). Word Translation Without
  Parallel Data. *ICLR*.
- Feng, F., Yang, Y., Cer, D., Arivazhagan, N. & Wang, W. (2022). Language-agnostic BERT Sentence
  Embedding. *ACL*, pp. 878–891.
- Fung, P. (1998). A Statistical View on Bilingual Lexicon Extraction: From Parallel Corpora to
  Non-parallel Corpora. In *Machine Translation and the Information Soup (AMTA 1998)*, LNCS 1529, pp. 1–17. Springer.
- Goldhahn, D., Eckart, T. & Quasthoff, U. (2012). Building Large Monolingual Dictionaries at the
  Leipzig Corpora Collection: From 100 to 200 Languages. *LREC*, pp. 759–765.
- Levy, O. & Goldberg, Y. (2014). Neural Word Embedding as Implicit Matrix Factorization. *Advances in Neural Information Processing Systems 27 (NIPS 2014)*, pp. 2177–2185.
- Mikolov, T., Le, Q. V. & Sutskever, I. (2013). Exploiting Similarities among Languages for Machine
  Translation. *arXiv:1309.4168*.
- Mitkov, R., Pekar, V., Blagoev, D. & Mulloni, A. (2007). Methods for Extracting and Classifying Pairs
  of Cognates and False Friends. *Machine Translation*, 21(1), pp. 29–53.
- Rapp, R. (1999). Automatic Identification of Word Translations from Unrelated English and German
  Corpora. *ACL*, pp. 519–526.
- Sepúlveda Torres, L. & Aluísio, S. (2011). Using Machine Learning Methods to Avoid the Pitfall of
  Cognates and False Friends in Spanish-Portuguese Word Pairs. *STIL*.
- Tiedemann, J. (2012). Parallel Data, Tools and Interfaces in OPUS. *LREC*, pp. 2214–2218.

## Apêndice — Reprodução

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python src/download_data.py
cd notebooks
for nb in 01_eda 02_baseline 03_recuperacao 04_classificacao 05_mineracao 06_validacao 07_figuras; do
  ../.venv/bin/jupytext --to ipynb --execute $nb.py
done
```

| Notebook | Conteúdo | Tempo (CPU) |
|---|---|---|
| 01–03 | Análise exploratória, baseline e recuperação (Fase 1) | ~15 min |
| 04 | Classificação: grafia × BoW × MUSE × LaBSE | ~30 min (1ª vez) |
| 05 | Mineração na Wikipedia e amostra de validação | ~7 min |
| 06 | Precisão da validação manual e análise de erros | ~1 min |
| 07 | Figuras do relatório | segundos |

Código compartilhado: `src/ffcore.py`. Resultados por fase: [`fase1_resultados.md`](fase1_resultados.md)
e [`fase2_resultados.md`](fase2_resultados.md). Rótulos manuais: `results/validacao_manual.csv`.
Candidatos minerados: `results/tables/mineracao_candidatos.csv`.
