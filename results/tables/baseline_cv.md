| features                           | classificador       |   cobertura |   acurácia |   acurácia ±95% |   F1 cognato |   F1 falso amigo |   F1 macro |
|:-----------------------------------|:--------------------|------------:|-----------:|----------------:|-------------:|-----------------:|-----------:|
| Classe majoritária                 | —                   |       0.892 |      0.527 |         nan     |        0.000 |            0.690 |      0.345 |
| Castro (MUSE, T = I)               | SVM (RBF)           |       0.892 |      0.833 |           0.027 |        0.829 |            0.837 |      0.833 |
| Castro (MUSE, T = I)               | Regressão logística |       0.892 |      0.835 |           0.021 |        0.833 |            0.837 |      0.835 |
| Castro (MUSE, T lstsq)             | SVM (RBF)           |       0.892 |      0.797 |           0.022 |        0.791 |            0.801 |      0.796 |
| Castro (MUSE, T lstsq)             | Regressão logística |       0.892 |      0.804 |           0.025 |        0.802 |            0.804 |      0.803 |
| Só grafia (similaridade de edição) | SVM (RBF)           |       0.892 |      0.580 |           0.016 |        0.475 |            0.639 |      0.557 |
| Só grafia (similaridade de edição) | Regressão logística |       0.892 |      0.579 |           0.025 |        0.488 |            0.641 |      0.565 |
| Castro (MUSE, T = I) + grafia      | SVM (RBF)           |       0.892 |      0.838 |           0.022 |        0.835 |            0.840 |      0.838 |
| Castro (MUSE, T = I) + grafia      | Regressão logística |       0.892 |      0.840 |           0.013 |        0.838 |            0.841 |      0.839 |
