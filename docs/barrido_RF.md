# TP II — Búsqueda de hiperparámetros de los modelos clásicos (a.i y a.ii)

Código: `src/tp2/barrido_rf.py` (el protocolo, **única fuente**) y `scripts/rf.py --barrido` (lo aplica a cada modelo).
Todas las corridas: `scripts/correr_rf.py`. Artefactos: `resultados/rf_ai/embeddings_hp/`,
`resultados/rf_aii/A1hp_forma/` y `resultados/rf_aii/A2hp_forma_tokens/`, cada uno con su `barrido.csv` (el F1 en val
de cada candidato, en cada tarea y en cada etapa).

## 1. Por qué el mismo protocolo para los dos

a.i y a.ii comparan una sola cosa: **la representación de la palabra** (promedio de embeddings contra 11 atributos a
mano), sobre las mismas filas, con el mismo clasificador y las mismas métricas. Si se ajustara uno solo, o los dos
con búsquedas distintas, parte de la diferencia pasaría a ser "cuál está mejor ajustado". Por eso los dos se barren
con **los mismos 21 candidatos, el mismo presupuesto y el mismo criterio de elección**.

## 2. El protocolo

| Qué | Cómo |
| --- | --- |
| Candidatos | la configuración base (`max_depth=20`, `min_samples_split=5`, `sqrt`, sin pesos de clase) + 20 sorteados con semilla fija (`ParameterSampler`, semilla 2026); los mismos para los dos modelos y las tres tareas |
| Espacio | `max_depth` ∈ {10, 20, 30, sin límite} · `min_samples_leaf` ∈ {1, 2, 5, 10, 20} · `max_features` ∈ {bajo, medio, alto} · `class_weight` ∈ {ninguno, `balanced`} |
| `max_features` | relativo a las columnas, porque 768 y 11 no son comparables: el nivel medio es `sqrt` en los dos (el de la base) y bajo y alto son ~1/3 y ~3 veces eso. a.i: `log2`, `sqrt`, `0.1` (9, 27 y 76 columnas por corte); a.ii: `1`, `sqrt`, `0.8` (1, 3 y 8) |
| `n_estimators` | **no se barre**: más árboles no sobreajustan, solo bajan la varianza. Queda en 100, como en la base |
| Etapa 1 | los 21 candidatos, entrenados con las primeras 100 mil palabras de train (train está mezclado: cualquier prefijo es representativo) |
| Etapa 2 | los 3 mejores de cada tarea **más la base**, reentrenados con las 500 mil palabras; gana el de mejor F1 |
| Criterio | F1 macro de la tarea (`metricas.f1_tarea`, clases fijas) sobre el conjunto común de val (203.287 palabras, distribución natural) |
| Resultado | un ganador **por tarea**: los tres Random Forest son independientes, así que cada uno se ajusta por su cuenta |

Dos decisiones que hay que poder defender:

- **Se elige con val y no con validación cruzada sobre train.** Train está balanceado por la clase más rara (en
  train `¿` es el 13,5 %; en val, el 1,4 %), así que un CV sobre train elegiría para otra distribución distinta de la
  que se evalúa. Es lo mismo que hicieron las RNN con la tasa de aprendizaje. El precio es que el F1 de val del
  ganador queda **un poco optimista**; el número sin sesgo es el de test, que se corre una sola vez, al final.
- **La etapa 2 es necesaria.** La primera versión elegía con la etapa 1 y reentrenaba al ganador: en a.ii, el mejor
  candidato de `cap` con 100 mil palabras (0,423) cayó a 0,381 con las 500 mil, por debajo de la base (0,396), y el
  "modelo ajustado" quedó peor que el original. Con la base siempre en la final, la búsqueda no puede empeorar el
  modelo, y la decisión se toma con el tamaño de train real.

## 3. Resultados

F1 en val (conjunto común). "Base" es la configuración sin barrer.

| Modelo | Corrida | ini | fin | cap | promedio | diferencia |
| --- | --- | --- | --- | --- | --- | --- |
| a.i | `embeddings` (base) | 0,6379 | 0,3581 | 0,6115 | 0,5358 | |
| a.i | `embeddings_hp` | 0,6429 | 0,3586 | 0,6294 | **0,5436** | **+0,0078** |
| a.ii | `A1_forma` (base) | 0,6230 | 0,2900 | 0,3600 | 0,4243 | |
| a.ii | `A1hp_forma` | 0,6234 | 0,2908 | 0,3611 | 0,4251 | +0,0008 |
| a.ii | `A2_forma_tokens` (base) | 0,6288 | 0,3053 | 0,3964 | 0,4435 | |
| a.ii | `A2hp_forma_tokens` | 0,6333 | 0,3053 | 0,3964 | 0,4450 | +0,0015 |

### Ganadores por tarea

| Tarea | a.i | a.ii (A2hp) |
| --- | --- | --- |
| `ini` | `max_depth=10`, `min_samples_leaf=10`, `sqrt` (0,6379 → 0,6429) | **el mismo**: `max_depth=10`, `min_samples_leaf=10`, `sqrt` (0,6288 → 0,6333) |
| `fin` | `max_depth=30`, `min_samples_leaf=20`, `log2` (0,3581 → 0,3586) | la base |
| `cap` | `max_depth=30`, `min_samples_leaf=20`, `log2` (0,6115 → 0,6294) | la base |

Finalistas de la etapa 2 en a.i (F1 con todo train): la base y los candidatos 2, 8, 9 y 16. El candidato 8
(`max_features=0.1`, 76 columnas por corte) es el más caro (hasta 600 s por tarea) y no ganó en ninguna.

En `cap`, la mejora de a.i se concentra en las clases raras: `cap 2` 0,561 → 0,618 y `cap 3` 0,591 → 0,602
(`resultados/rf_ai/*/f1_por_clase.csv`). `cap 2` tiene 264 palabras en val, así que parte de esa suba es ruido de la
elección.

## 4. Conclusiones

1. **La búsqueda mueve poco a los dos modelos**: +0,008 en a.i y +0,0015 en a.ii. Ninguno de los dos estaba mal
   configurado; la base, elegida a ojo, ya estaba cerca del mejor punto del espacio. Parte de esas mejoras es el
   optimismo de elegir con val.
2. **La diferencia entre a.i y a.ii no es un artefacto del ajuste**: sin barrer, a.i le gana a a.ii por 0,092; con
   los dos barridos, por 0,099. La conclusión del póster (la identidad léxica del embedding vale más que la forma de
   la palabra) se sostiene igual, y un poco más fuerte, porque a.i aprovecha mejor la búsqueda.
3. **a.i saca más de la búsqueda que a.ii, y casi todo en `cap`**: con 768 columnas, hojas más grandes
   (`min_samples_leaf=20`) y menos columnas por corte (`log2`) regularizan un modelo que con la base sobreajusta.
   Con 11 atributos no hay nada que regularizar: el techo es la representación, igual que dice la curva de
   aprendizaje.
4. **En `ini` los dos eligen el mismo árbol** (profundidad 10, hojas de 10): para `¿` alcanza con reglas simples
   (la tilde de los interrogativos), y árboles más chicos generalizan mejor.
5. **`class_weight="balanced"` es lo peor del espacio en los dos modelos**: con train ya balanceado por la clase más
   rara, pesar más las clases raras hace que se predigan de más en val (`ini` ~0,42 contra ~0,64 en a.i; ~0,38
   contra ~0,63 en a.ii).
6. **La segunda etapa evitó un error en a.ii** (ver la sección 2): con una sola etapa, el `cap` "ajustado" habría
   quedado por debajo de la base.

**Qué reportar**: el par sin ajustar (a.i 0,536 · a.ii 0,444) o el par ajustado (a.i 0,544 · a.ii 0,445), **nunca
mezclados**. Lo decide el grupo. Si se usa el par ajustado, hay que aclarar que el F1 de val es algo optimista y
que el número que cuenta es el de test.

Costo: el barrido de a.ii lleva ~2 minutos por corrida; el de a.i, ~1 h 15 min en CPU (etapa 1 ~40 min, etapa 2
~35 min, con `n_jobs=-1` en 10 núcleos).
