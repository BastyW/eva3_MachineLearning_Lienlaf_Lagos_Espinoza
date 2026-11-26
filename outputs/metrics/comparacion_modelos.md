|                           | CNN propia (desde cero)   | MobileNetV2 + fine-tuning                  |
|:--------------------------|:--------------------------|:-------------------------------------------|
| resolucion                | 128x128                   | 224x224                                    |
| parametros                | 1211014                   | 2272550                                    |
| tamano_mb                 | 4.9                       | 9.3                                        |
| epoca_seleccionada        | 29                        | 17                                         |
| val_f1_macro              | 0.987                     | 0.9943                                     |
| test_accuracy             | 0.985                     | 0.9957                                     |
| test_precision_macro      | 0.9809                    | 0.9933                                     |
| test_recall_macro         | 0.9783                    | 0.9927                                     |
| test_f1_macro             | 0.9793                    | 0.993                                      |
| test_f1_weighted          | 0.985                     | 0.9957                                     |
| recall_minimo_clase       | 0.88                      | 0.9221                                     |
| clase_recall_minimo       | Tomato___Early_blight     | Corn___Cercospora_leaf_spot Gray_leaf_spot |
| errores                   | 122                       | 35                                         |
| sana_vs_enferma_recall    | 0.999                     | 0.9988                                     |
| sana_vs_enferma_precision | 0.9993                    | 1.0                                        |
| gpu_img_por_s             | 1377                      | 258                                        |
| cpu_ms_por_img            | 8.73                      | 15.0                                       |