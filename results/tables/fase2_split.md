| features                        | classificador       |   acurácia |   F1 cognato |   F1 falso amigo |   F1 macro |
|:--------------------------------|:--------------------|-----------:|-------------:|-----------------:|-----------:|
| Só grafia                       | SVM (RBF)           |      0.546 |        0.505 |            0.581 |      0.543 |
| Só grafia                       | Regressão logística |      0.546 |        0.505 |            0.581 |      0.543 |
| BoW + PPMI                      | SVM (RBF)           |      0.713 |        0.687 |            0.735 |      0.711 |
| BoW + PPMI                      | Regressão logística |      0.667 |        0.633 |            0.695 |      0.664 |
| MUSE (baseline)                 | SVM (RBF)           |      0.843 |        0.850 |            0.835 |      0.842 |
| MUSE (baseline)                 | Regressão logística |      0.870 |        0.875 |            0.865 |      0.870 |
| LaBSE palavra                   | SVM (RBF)           |      0.704 |        0.698 |            0.709 |      0.704 |
| LaBSE palavra                   | Regressão logística |      0.704 |        0.698 |            0.709 |      0.704 |
| LaBSE palavra (vocab. da lista) | SVM (RBF)           |      0.657 |        0.575 |            0.713 |      0.644 |
| LaBSE palavra (vocab. da lista) | Regressão logística |      0.667 |        0.625 |            0.700 |      0.662 |
| LaBSE contexto                  | SVM (RBF)           |      0.741 |        0.767 |            0.708 |      0.738 |
| LaBSE contexto                  | Regressão logística |      0.750 |        0.787 |            0.697 |      0.742 |
| MUSE + LaBSE contexto           | SVM (RBF)           |      0.824 |        0.829 |            0.819 |      0.824 |
| MUSE + LaBSE contexto           | Regressão logística |      0.815 |        0.828 |            0.800 |      0.814 |
| MUSE + BoW + PPMI               | SVM (RBF)           |      0.824 |        0.832 |            0.816 |      0.824 |
| MUSE + BoW + PPMI               | Regressão logística |      0.852 |        0.860 |            0.843 |      0.851 |
| Todas + grafia                  | SVM (RBF)           |      0.870 |        0.875 |            0.865 |      0.870 |
| Todas + grafia                  | Regressão logística |      0.843 |        0.850 |            0.835 |      0.842 |
