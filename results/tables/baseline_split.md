| features                           | classificador       |   acurácia |   F1 cognato |   F1 falso amigo |   F1 macro |
|:-----------------------------------|:--------------------|-----------:|-------------:|-----------------:|-----------:|
| Castro (MUSE, T = I)               | SVM (RBF)           |      0.850 |        0.855 |            0.845 |      0.850 |
| Castro (MUSE, T = I)               | Regressão logística |      0.850 |        0.857 |            0.842 |      0.850 |
| Castro (MUSE, T lstsq)             | SVM (RBF)           |      0.775 |        0.791 |            0.757 |      0.774 |
| Castro (MUSE, T lstsq)             | Regressão logística |      0.800 |        0.810 |            0.789 |      0.799 |
| Só grafia (similaridade de edição) | SVM (RBF)           |      0.567 |        0.509 |            0.612 |      0.561 |
| Só grafia (similaridade de edição) | Regressão logística |      0.567 |        0.509 |            0.612 |      0.561 |
| Castro (MUSE, T = I) + grafia      | SVM (RBF)           |      0.858 |        0.864 |            0.852 |      0.858 |
| Castro (MUSE, T = I) + grafia      | Regressão logística |      0.850 |        0.857 |            0.842 |      0.850 |
