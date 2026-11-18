# TP II — Plan del modelo a.i: Random Forest con promedio de embeddings de mBERT

Punto a.i de la consigna: **algoritmo clásico, no secuencial, usando embeddings**: cada palabra se representa con el
promedio de los embeddings estáticos de mBERT (`bert-base-multilingual-cased`) de sus subtokens, 768 números. Es el
espejo de a.ii (`docs/plan_RF_aii.md`), que usa 11 atributos a mano sobre **las mismas filas**, así que la comparación
aísla una sola cosa: *qué tan lejos llega la forma de la palabra frente a su embedding*.

**Implementado** en `notebooks/modelo-a-i.ipynb` (la versión original: entrenamiento, evaluación, errores y curva de
aprendizaje) y en `scripts/rf.py --modelo a.i` (el mismo modelo, con el formato de las RNN, con búsqueda de
hiperparámetros y compartido con a.ii). Resultados: `docs/resultados_RF_ai.md`. Búsqueda de hiperparámetros, común
con a.ii: `docs/barrido_RF.md`.

## 1. Qué se compara y contra qué

| Modelo | Entrada | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- | --- |
| **a.i (este plan)** | **promedio de embeddings mBERT (768)** | **0,638** | **0,358** | **0,612** | **0,536** |
| a.ii | 11 atributos a mano | 0,629 | 0,305 | 0,396 | 0,444 |
| c BiRNN `B9_capas3` | secuencia de embeddings | 0,851 | 0,769 | 0,847 | 0,822 |

Sin búsqueda de hiperparámetros; con la búsqueda, a.i 0,544 y a.ii 0,445. Las tres se miden igual: F1 macro a nivel
palabra (2 / 4 / 4 clases) sobre el **conjunto común de val** (las 203.287 palabras de
`data/processed/rf/val_palabras.parquet`), con `src/tp2/metricas.py`. **El test no se toca**: esa pasada se hace una
sola vez, al final y para los cuatro modelos a la vez, cuando el grupo lo coordine.

## 2. Datos

- **Filas**: `data/processed/rf/{split}_palabras.parquet`, de `scripts/armar_rf.py`. Train: 500 mil palabras
  balanceadas por su clase más rara (si no, `cap 2` sería el 0,13 % y el modelo nunca la aprendería). Val y test: 1
  de cada 50 palabras al azar, con la distribución natural. Se entrena en un mundo balanceado y se mide en el real.
- **Etiquetas**: `{split}_y.npy` (`ini`, `fin`, `cap`), mismas filas y mismo orden.
- **Entrada**: `{split}_X_emb.npy`, de `(N, 768)` en `float32`.

## 3. La entrada

Si una palabra se parte en k subtokens WordPiece, su vector es el promedio de las k filas de la **tabla de embeddings
de entrada** de mBERT (`data/processed/mbert_word_embeddings.npy`, 119.547 × 768, de `scripts/extraer_embeddings.py`):

```
x = (1/k) · Σ emb[token_i]
```

Son embeddings **estáticos**: la misma palabra da siempre el mismo vector, en cualquier contexto. No pasan por las
capas de atención de mBERT, que es lo que pide la consigna.

| Aspecto | Valor |
| --- | --- |
| Dimensión | 768 |
| Fuente | tabla de embeddings de entrada de mBERT (congelada, sin capas de atención) |
| Agregación | promedio aritmético de los subtokens |
| Generado por | `scripts/armar_rf.py` |

## 4. Restricciones (lo que el modelo no puede hacer)

- **No ve vecinos ni contexto**: cada palabra se clasifica sola, y su vector es el mismo en cualquier oración.
- **No ve el orden de los subtokens**: el promedio lo borra.
- **No usa metadatos que en el test no existen**: `corpus`, `grupo`, `id` de ventana.

Consecuencia para el póster: **`fin` tiene un techo bajo**, porque depende de lo que viene después de la palabra.
Lo que el embedding sí aporta es **identidad léxica**: distingue `madrid` de `mañana` y puede memorizar que `youtube`
o `nasa` llevan mayúscula, que es justo lo que once atributos de forma no pueden.

## 5. Modelo

Tres `RandomForestClassifier` independientes, uno por tarea, igual que a.ii. Predicción = `argmax`, sin corregir
priors (convención de `metricas.py`).

- **Base** (corrida `embeddings`, la del notebook): `n_estimators=100`, `max_depth=20`, `min_samples_split=5`,
  `random_state=2026`, `n_jobs=-1`. Elegida a ojo. Es también la base de a.ii.
- **Con búsqueda de hiperparámetros** (corrida `embeddings_hp`): el protocolo común de `src/tp2/barrido_rf.py`, el
  mismo que a.ii: 21 candidatos (la base + 20 sorteados de `max_depth`, `min_samples_leaf`, `max_features` y
  `class_weight`), etapa 1 con 100 mil palabras, etapa 2 con las 500 mil para los 3 mejores de cada tarea más la
  base, elección por F1 en val. Detalle en `docs/barrido_RF.md`. Es lo más caro del modelo: ~1 h 15 min en CPU,
  porque con 768 columnas cada bosque con todo train tarda 1 a 10 minutos según `max_features`.

## 6. Corridas

| # | Corrida | Qué responde | Cómo |
| --- | --- | --- | --- |
| — | notebook | el modelo original, con curva de aprendizaje y errores | `notebooks/modelo-a-i.ipynb` |
| `embeddings` | base | **← a.i**; reproduce el notebook con `metricas.py` y guarda confusión y F1 por corpus | `scripts/rf.py --modelo a.i --nombre embeddings` |
| `embeddings_hp` | búsqueda de hiperparámetros | **← a.i ajustado**, el par de a.ii `A2hp` | `scripts/rf.py --modelo a.i --nombre embeddings_hp --barrido` |
| — | **Test** | **no se corre**: queda para una pasada única de todo el grupo, al final | |

Las dos corridas del script las corre `scripts/correr_rf.py --modelo a.i`. Cada una registra una fila en
`resultados/modelos.csv` (`RF a.i embeddings`, `RF a.i embeddings_hp`) y guarda reporte, F1 por clase, confusión y
F1 por corpus en `resultados/rf_ai/<corrida>/`; la de búsqueda guarda además `barrido.csv`.

## 7. Evaluación y análisis

Todo con `src/tp2/metricas.py`. Para el póster:

- **Comparación clase por clase con a.ii**: dónde gana cada representación (`docs/resultados_RF_ai.md`).
- **Curva de aprendizaje** (10 mil → 500 mil palabras, del notebook): a diferencia de a.ii, `cap` sigue creciendo.
- **Análisis de errores** (del notebook): qué palabras confunde.
- **Importancia de atributos: no se hace.** Con 768 dimensiones anónimas no hay nada que leer, y la importancia por
  permutación costaría ~70 veces lo de a.ii. `rf.py --analisis` la saltea en a.i.

## 8. Archivos

| Archivo | Qué es |
| --- | --- |
| `notebooks/modelo-a-i.ipynb` | la versión original: entrenamiento, evaluación, confusión, errores y curva de aprendizaje |
| `scripts/rf.py` | el modelo (a.i y a.ii): entrena, evalúa, guarda artefactos, registra; `--barrido`, `--analisis` |
| `scripts/correr_rf.py` | corre en cadena las corridas de a.i y a.ii |
| `src/tp2/barrido_rf.py` | **única fuente** del protocolo de búsqueda de hiperparámetros, común a a.i y a.ii |
| `docs/plan_RF_ai.md` | este plan |
| `docs/resultados_RF_ai.md` | tabla de corridas y conclusiones |
| `docs/barrido_RF.md` | protocolo y resultados de la búsqueda de hiperparámetros de a.i y a.ii |
| `resultados/rf_ai/<corrida>/` | reporte, F1 por clase, confusión, F1 por corpus, `barrido.csv` |

## 9. Lo que falta para el entregable final

- **CSV de predicciones** para el test de la cátedra: `src/tp2/csv_catedra.py` ya da, por palabra, las filas de sus
  tokens, que es lo que a.i necesita para promediar los embeddings. Falta conectarlo con el modelo.
- **Pasada de test coordinada con el grupo**, una sola vez y para los cuatro modelos.

## 10. Decisiones abiertas

1. **¿Qué fila va al póster: `embeddings` o `embeddings_hp`?** Lo coherente es reportar el par ajustado de los dos
   modelos clásicos (a.i 0,544 · a.ii 0,445) o el par sin ajustar (0,536 · 0,444), nunca mezclados. Lo define el
   grupo.
2. **¿Cuándo se evalúa en test?** Una pasada única para los cuatro modelos, al final.
