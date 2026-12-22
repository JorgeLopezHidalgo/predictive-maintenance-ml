# Glosario de estudio

Guía personal de términos de machine learning usados en este proyecto.

## Conceptos y métricas

| Término | Qué significa |
|---|---|
| **ML** (Machine Learning) | Programas que aprenden patrones a partir de ejemplos, en vez de seguir reglas escritas a mano |
| **EDA** (Exploratory Data Analysis) | Explorar los datos antes de modelar: calidad, balance, relaciones |
| **CSV** | Archivo de tabla en texto plano, con valores separados por comas |
| **UCI** | Repositorio público de datasets de la Universidad de California, Irvine |
| **Feature** | Una columna de entrada que el modelo usa para decidir |
| **Target** (objetivo) | Lo que queremos predecir; aquí, `failure` |
| **X / y** | Convención: `X` = las features, `y` = el target |
| **Train / Test** | Datos para que el modelo aprenda / datos nuevos para calificarlo |
| **TP, FP, FN, TN** | Verdadero positivo (falla detectada), falso positivo (falsa alarma), falso negativo (falla que se escapó), verdadero negativo (sana bien clasificada) |
| **Accuracy** | Porcentaje total de aciertos |
| **Precision** | De las alertas que dio el modelo, cuántas eran fallas reales |
| **Recall** | De las fallas reales, cuántas detectó el modelo |
| **F1** | Un solo número que combina precision y recall |
| **TWF, HDF, PWF, OSF, RNF** | Tipos de falla: desgaste de herramienta (*Tool Wear*), disipación de calor (*Heat Dissipation*), potencia (*Power*), sobreesfuerzo (*OverStrain*) y aleatoria (*Random*) |
| **NaN** | *Not a Number*: valor faltante |
| **CV** (Cross-Validation) | Evaluar varias veces con distintas particiones para reducir el ruido (notebook 03) |
| **CI** (Continuous Integration) | Correr pruebas automáticamente cada vez que subes código a GitHub |
| **API** | Forma en que un programa le pide cosas a otro; en un proyecto de producción, el modelo recibiría datos y respondería una predicción |
| **KNN, SVM, PCA** | Del libro: vecinos más cercanos (*K-Nearest Neighbors*), máquinas de vectores de soporte (*Support Vector Machines*) y análisis de componentes principales (*Principal Component Analysis*) |
| **K, Nm, W, rpm** | Unidades: kelvin, newton-metro, watt, revoluciones por minuto |

## Modelado

| Término | Significado |
|---|---|
| **Pipeline** | Preparación + modelo encadenados, que se entrenan y se aplican juntos |
| **One-hot encoding** | Convertir una categoría en columnas 0/1 |
| **Estandarizar** | Restar la media y dividir por la desviación para igualar escalas |
| **Estratificar** | Partir datos conservando la proporción de cada clase |
| **Semilla** (`random_state`) | Número que vuelve repetible un proceso aleatorio |
| **Hiperparámetro** | Ajuste que eliges antes de entrenar |
| **Subajuste** (*underfitting*) | Modelo demasiado simple: le va mal tanto en entrenamiento como en validación |
| **Sobreajuste** (*overfitting*) | Memorizar el entrenamiento y fallar con datos nuevos |
| **Línea base** (*baseline*) | Modelo trivial contra el que se compara |
| **Fuga de datos** (*leakage*) | Información que delata la respuesta y no existiría al momento de predecir |
| **Importancia de variables** | Cuánto usó el modelo cada columna |
| **Falsa alarma / falla perdida** | FP / FN |
