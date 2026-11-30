| features                        | classificador       |   n |   acurácia |   acurácia ±95% |   F1 cognato |   F1 falso amigo |   F1 macro |
|:--------------------------------|:--------------------|----:|-----------:|----------------:|-------------:|-----------------:|-----------:|
| Só grafia                       | SVM (RBF)           | 584 |      0.586 |           0.026 |        0.568 |            0.590 |      0.579 |
| Só grafia                       | Regressão logística | 584 |      0.574 |           0.028 |        0.493 |            0.632 |      0.562 |
| BoW + PPMI                      | SVM (RBF)           | 584 |      0.682 |           0.021 |        0.660 |            0.700 |      0.680 |
| BoW + PPMI                      | Regressão logística | 584 |      0.682 |           0.013 |        0.649 |            0.709 |      0.679 |
| MUSE (baseline)                 | SVM (RBF)           | 584 |      0.829 |           0.014 |        0.825 |            0.832 |      0.829 |
| MUSE (baseline)                 | Regressão logística | 584 |      0.834 |           0.014 |        0.834 |            0.834 |      0.834 |
| LaBSE palavra                   | SVM (RBF)           | 584 |      0.690 |           0.055 |        0.692 |            0.684 |      0.688 |
| LaBSE palavra                   | Regressão logística | 584 |      0.683 |           0.053 |        0.682 |            0.682 |      0.682 |
| LaBSE palavra (vocab. da lista) | SVM (RBF)           | 584 |      0.714 |           0.005 |        0.649 |            0.758 |      0.704 |
| LaBSE palavra (vocab. da lista) | Regressão logística | 584 |      0.699 |           0.018 |        0.675 |            0.717 |      0.696 |
| LaBSE contexto                  | SVM (RBF)           | 584 |      0.712 |           0.026 |        0.723 |            0.700 |      0.712 |
| LaBSE contexto                  | Regressão logística | 584 |      0.718 |           0.025 |        0.737 |            0.694 |      0.715 |
| MUSE + LaBSE contexto           | SVM (RBF)           | 584 |      0.820 |           0.019 |        0.816 |            0.824 |      0.820 |
| MUSE + LaBSE contexto           | Regressão logística | 584 |      0.827 |           0.013 |        0.828 |            0.826 |      0.827 |
| MUSE + BoW + PPMI               | SVM (RBF)           | 584 |      0.829 |           0.016 |        0.826 |            0.832 |      0.829 |
| MUSE + BoW + PPMI               | Regressão logística | 584 |      0.836 |           0.021 |        0.836 |            0.835 |      0.836 |
| Todas + grafia                  | SVM (RBF)           | 584 |      0.843 |           0.025 |        0.841 |            0.844 |      0.842 |
| Todas + grafia                  | Regressão logística | 584 |      0.846 |           0.015 |        0.844 |            0.848 |      0.846 |
