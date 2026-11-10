# TP II — Plan de la RNN unidireccional (modelo b)

Pocas corridas, todas con train completo (`instancias-v2`, 33,4 M tokens). Estimado: ~2 h de GPU (RTX 5060 Ti) en total.

## Arquitectura base: un encoder y 3 cabezas

```mermaid
flowchart TB
    X["<b>token_ids</b><br/>(B, T)"]

    subgraph ENC["Encoder compartido"]
        EMB["<b>Embedding mBERT</b><br/>768 · congelado<br/>(B, T, 768)"]
        LSTM["<b>LSTM unidireccional</b><br/>1 capa · h = 256 / 512<br/>(B, T, h)"]
        DROP["<b>Dropout 0,2</b>"]
        EMB --> LSTM --> DROP
    end

    subgraph CAB["Cabezas (una por tarea)"]
        INI["<b>ini</b> · Linear h→2<br/>nada · ¿"]
        FIN["<b>fin</b> · Linear h→4<br/>nada · , · . · ?"]
        CAP["<b>cap</b> · Linear h→4<br/>0 · 1 · 2 · 3"]
    end

    subgraph PER["Pérdida (solo al entrenar)"]
        LINI["CE ini<br/>1er token de la palabra"]
        LFIN["CE fin<br/>último token de la palabra"]
        LCAP["CE cap<br/>todos los tokens"]
        SUMA["<b>λ_ini·CE_ini + λ_fin·CE_fin + λ_cap·CE_cap</b>"]
        LINI --> SUMA
        LFIN --> SUMA
        LCAP --> SUMA
    end

    X --> EMB
    DROP --> INI & FIN & CAP
    INI --> LINI
    FIN --> LFIN
    CAP --> LCAP

    classDef congelado fill:#eeeeee,stroke:#888888,color:#333333
    classDef entrenable fill:#e6e1fa,stroke:#6250d6,color:#1a1a1a
    classDef ini fill:#dce9f8,stroke:#2a78d6,color:#1a1a1a
    classDef fin fill:#fbe3d7,stroke:#eb6834,color:#1a1a1a
    classDef cap fill:#d8f2e8,stroke:#1baf7a,color:#1a1a1a
    class X,EMB congelado
    class LSTM,DROP entrenable
    class INI,LINI ini
    class FIN,LFIN fin
    class CAP,LCAP cap
```

Gris: sin entrenar. Violeta: encoder entrenable (~1,05 M parámetros con h = 256; ~2,6 M con h = 512). Las cabezas
suman menos de 3 mil.

Shift **k = 2** sobre el ejemplo de la consigna:

| Paso | 1 | 2 | 3 | 4 | 5 | … | T + 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lee | `cu` | `##ánd` | `##o` | `va` | `##mos` | … | `[PAD]` |
| Emite las etiquetas de | — | — | `cu` | `##ánd` | `##o` | … | último token |

- Embeddings: `data/processed/mbert_word_embeddings.npy`, sin entrenar (`freeze=True`, `padding_idx=0`).
- Pérdida: `λ_ini·CE_ini + λ_fin·CE_fin + λ_cap·CE_cap`, con máscaras: `ini` en el primer token de cada palabra,
  `fin` en el último, `cap` en todos los tokens reales; el padding queda afuera. Las máscaras salen de `palabra_idx`.
- **Shift k**: la red emite las etiquetas del token *t* después de leer el token *t+k* (las etiquetas y las máscaras
  se corren k posiciones; se agregan k `[PAD]` al final de cada ventana para predecir también los últimos tokens).
  k = 0 es la RNN unidireccional pura.
- **Pesos de clase α**: `w_c ∝ (1 / frecuencia_c)^α`, con la frecuencia de train sobre las posiciones de la máscara,
  normalizados a media 1. α = 0 es sin pesos.

## Hiperparámetros fijos

| Hiperparámetro | Valor |
| --- | --- |
| Celda | LSTM, 1 capa, unidireccional |
| Dropout | 0,2 a la salida de la LSTM; nada en la entrada |
| Optimizador | AdamW, lr inicial 3e-3 (elegido en la corrida 0), weight decay 1e-4 |
| Learning rate | se divide por 2 si el F1 de val no mejora en 1 época (`ReduceLROnPlateau`) |
| Batch | 256 ventanas, agrupadas por largo para reducir el padding |
| Gradiente | recorte de norma a 1,0 |
| λ por tarea | (1, 1, 1) |
| Semilla | 2026 |

## Corridas

| # | Corrida | h | k | α | λ | Pregunta |
| --- | --- | --- | --- | --- | --- | --- |
| 0a–d | Learning rate | 256 | 0 | 0 | (1, 1, 1) | lr ∈ {3e-4, 1e-3, 3e-3, 1e-2}, 3 épocas cada uno: ¿cuál conviene? → **3e-3** |
| 1 | Base | 256 | 0 | 0 | (1, 1, 1) | referencia → 0,623 |
| 2a–c | Shift | 256 | 2 · 3 · 5 | 0 | (1, 1, 1) | ¿cuánto ayuda ver lo que sigue? → **k = 3** (0,777; k = 5 empata) |
| 3 | Pesos de clase | 256 | 3 | 0,5 | (1, 1, 1) | ¿hacen falta para las clases raras? → **no**, α = 0 (0,745 con α = 0,5) |
| 3b | Dropout (shift) | 256 | 3 | 0 | (1, 1, 1) | dropout ∈ {0, 0,4} (0,2 ya está): ¿corre el sobreajuste? → **no**, dropout 0 (0,778) |
| 3c | Dropout (base) | 256 | 0 | 0 | (1, 1, 1) | dropout ∈ {0, 0,4} (0,2 = corrida 1): lo mismo en la base → dropout 0 (0,630) |
| 4a | Capacidad (base) | 512 | 0 | 0 | (1, 1, 1) | ¿le falta capacidad a la base? (dropout: el mejor de 3c) → poco: 0,638 (se cortó en la época 8) |
| 4b | Capacidad (shift) | 512 | 3 | 0 | (1, 1, 1) | ¿le falta capacidad con shift? (dropout: el mejor de 3b) → poco: 0,783 (**modelo final**) |

- Dos líneas en paralelo: la **base** (k = 0: corridas 1, 3c, 4a), para conocer bien la RNN unidireccional pura, y la
  **mejor con shift** (k = 3: corridas 2, 3b, 4b), que es el candidato a modelo final.
- "Mejor" = mayor F1 promedio en val. El modelo final de la RNN es el mejor de la línea con shift.
- Las corridas de una sola tarea (¿conviene compartir pesos?) pasan a la BiRNN.
- Antes de todo: prueba del pipeline con el 5 % de train y 1 época.
- Corrida 0 (~15 min): sin early stopping ni `ReduceLROnPlateau`; se mira el F1 promedio en val de cada época. Se
  elige el lr con mejor F1 en la época 3 y queda fijo para el resto. Si dos quedan muy parejos, se siguen ambos hasta
  el early stopping. Si la corrida 4 (h = 512) se ve inestable, se repite la prueba con ese tamaño.
- La corrida 1 puede seguir desde el modelo de la corrida 0 con el lr elegido (misma configuración) en vez de empezar
  de cero.
- Corridas 3b y 3c (~10 min cada par): completas, con early stopping (el efecto del dropout aparece cuando empieza el
  sobreajuste, época ~9 en la base; 3 épocas no alcanzan). Se compara el F1 de la mejor época, en qué época llega y la
  brecha entre la pérdida de train y la de val. El dropout elegido en cada línea queda fijo para su corrida 4.
- Las corridas se hacen de a una: en paralelo cada época tarda el doble (no se gana tiempo).

## Early stopping

- Hasta **15 épocas**. Al final de cada una se evalúa en val y se guarda el modelo si mejora.
- Métrica: **F1 promedio** de las tres tareas (`metricas.f1_tareas`). En las corridas de una sola tarea, el F1 de
  esa tarea.
- **Paciencia 3**: se corta si no mejora en 3 épocas seguidas; queda el mejor modelo guardado.
- En el multitarea se anota también la época con mejor F1 de cada tarea (pueden no coincidir).
- Checkpoints en `data/modelos/{corrida}/` (no van al repo).

## Registro por época

Sin servicios externos: un CSV por corrida en `resultados/rnn/{corrida}/historial.csv` (va al repo, para las curvas
del póster), con una fila por época:

| Columna | Sobre | Cómo |
| --- | --- | --- |
| `epoca`, `lr`, `segundos` | — | — |
| `train_perdida`, `train_perdida_{ini,fin,cap}` | train | promedio durante la época (gratis; con dropout activo) |
| `trainm_perdida`, `trainm_f1_{ini,fin,cap,promedio}` | muestra fija de train | al final de la época, en modo evaluación |
| `val_perdida`, `val_perdida_{ini,fin,cap}` | val completo | al final de la época |
| `val_f1_{ini,fin,cap,promedio}` | conjunto común de val (`en_muestra_rf`) | al final de la época |
| `mejor` | — | 1 si se guardó el checkpoint |

- **Muestra fija de train**: 1 de cada 50 ventanas (~12,6 mil, ~500 mil palabras), con la misma semilla en todas
  las corridas. Se evalúa
  igual que val, para comparar train y val con la misma métrica sin recorrer train entero (~1/3 del costo de una
  época).
- **Sobreajuste**: se ve cuando la pérdida de train sigue bajando y la de val sube, o cuando el F1 de la muestra de
  train sigue subiendo y el de val se estanca. Ojo: train está estratificado (más preguntas que val), así que los
  valores absolutos no son comparables; lo que importa es la tendencia.
- También en `resultados/rnn/{corrida}/`: `config.json` (todos los hiperparámetros) y, del mejor modelo, F1 por clase,
  matrices de confusión y F1 por corpus en val (`metricas.reporte`, `matrices_confusion`, `por_grupo`).
- Al terminar, `metricas.registrar` agrega la fila del modelo a `resultados/modelos.csv`.

## Evaluación

- Según `scripts/metricas.py`: predicción = argmax por token; a palabras con `palabras_desde_tokens` (`ini` y `cap`
  del primer token, `fin` del último); F1 macro por tarea (2/4/4 clases) y promedio.
- Conjunto: las palabras de `data/processed/rf/val_palabras.parquet` (`en_muestra_rf`), comunes a todos los modelos.
  Requiere correr antes `uv run python scripts/armar_rf.py`.
- Cada corrida se registra con `metricas.registrar` en `resultados/modelos.csv`. Test no se mira hasta el final.

## Fuera de este plan (solo si sobra tiempo)

GRU, más capas, proyección 768→256, cabezas MLP, λ distintos, dropout de token entero, varias
semillas, diccionario de formas para cap 2.
