# TP II — Plan de la RNN bidireccional (modelo c)

Sigue a `docs/plan_RNN_uni.md` (unidireccional; resultados en `docs/resultados_RNN_uni.md`): mismo pipeline (`scripts/rnn.py`),
mismos datos (`instancias-v2`), misma evaluación y mismo registro por época. Las corridas son incrementales: cada una
parte de la mejor configuración hasta ese momento.

## Arquitectura

```mermaid
flowchart TB
    X["<b>token_ids</b><br/>(B, T)"]

    subgraph ENC["Encoder compartido"]
        EMB["<b>Embedding mBERT</b><br/>768 · congelado"]
        PROY["<b>Proyección</b> (opcional)<br/>Linear 768→256 + LayerNorm"]
        BI["<b>BiLSTM</b><br/>L capas · h por dirección<br/>(B, T, 2h)"]
        DROP["<b>Dropout</b>"]
        EMB --> PROY --> BI --> DROP
    end

    subgraph CAB["Cabezas: lineales o MLP (2h→h, ReLU, dropout, h→C)"]
        INI["<b>ini</b> · 2 clases"]
        FIN["<b>fin</b> · 4 clases"]
        CAP["<b>cap</b> · 4 clases"]
    end

    X --> EMB
    DROP --> INI & FIN & CAP

    classDef congelado fill:#eeeeee,stroke:#888888,color:#333333
    classDef entrenable fill:#e6e1fa,stroke:#6250d6,color:#1a1a1a
    classDef ini fill:#dce9f8,stroke:#2a78d6,color:#1a1a1a
    classDef fin fill:#fbe3d7,stroke:#eb6834,color:#1a1a1a
    classDef cap fill:#d8f2e8,stroke:#1baf7a,color:#1a1a1a
    class X,EMB congelado
    class PROY,BI,DROP entrenable
    class INI ini
    class FIN fin
    class CAP cap
```

- **Sin shift (k = 0)**: la dirección hacia atrás ya ve todo lo que sigue.
- Pérdida y máscaras: iguales a la unidireccional (`ini` en el primer token, `fin` en el último, `cap` en todos).
- Con dropout > 0 y más de una capa, el dropout va también entre capas.

## Hiperparámetros fijos (de la unidireccional)

| Hiperparámetro | Valor |
| --- | --- |
| Optimizador | AdamW, lr 3e-3 (se revisa en B0), weight decay 1e-4 (se prueba 1e-2 en B6b) |
| Learning rate | `ReduceLROnPlateau` (÷2 si el F1 de val no mejora en 1 época) |
| Pesos de clase | α = 0 (α = 0,5 empeoró en la unidireccional) |
| Dropout | 0 (se prueba 0,2 en B6) |
| Batch | 256 ventanas, agrupadas por largo |
| Gradiente | recorte de norma a 1,0 |
| λ por tarea | (1, 1, 1) |
| Early stopping | hasta 15 épocas, paciencia 3, por F1 promedio en val |
| Semilla | 2026 |

## Corridas

| # | Corrida | Capas × h | Proyección | Cabezas | Dropout | Pregunta |
| --- | --- | --- | --- | --- | --- | --- |
| B0a–d | lr | 1 × 256 | — | lineales | 0 | lr ∈ {3e-4, 1e-3, 3e-3, 1e-2}, 3 épocas cada uno: ¿sigue sirviendo 3e-3 con el doble de parámetros? |
| B1 | Base Bi | 1 × 256 | — | lineales | 0 | referencia; comparar con la unidireccional k = 3 (0,777) |
| B2a–b | Capas | **2** × 256 (y **3** si 2 mejora) | — | lineales | 0 | ¿suma profundidad? |
| B3 | Proyección | mejor de B2 | **768→256** + LayerNorm | lineales | 0 | ¿adaptar los embeddings ayuda? (y baja el costo) |
| B4 | Cabezas MLP | mejor | mejor | **MLP** | 0 | ¿le sirve a cada tarea una capa propia? |
| B5 | Capacidad | mejor, h = **512** | mejor | mejor | 0 | ¿falta capacidad? (antes del dropout: puede rendir más pero sobreajustar antes) |
| B6 | Dropout | mejor | mejor | mejor | **0,2** | ¿corre el punto de sobreajuste? |
| B6b | Weight decay | mejor | mejor | mejor | mejor | weight decay **1e-2** (en vez de 1e-4): ¿regulariza mejor que el dropout, o lo complementa? |
| B6c | h = 512 + dropout | **512** | mejor | mejor | **0,2** | solo si B5 no quedó: ¿h = 512 gana con regularización? |
| B8a | Weight decay 3e-2 | B6b | — | lineales | 0,2 | ¿más weight decay? (B6b quedó con brecha train/val grande) |
| B8b | Weight decay 1e-1 | B6b | — | lineales | 0,2 | solo si B8a mejora |
| B8c | Dropout 0,3 | mejor | — | lineales | **0,3** | ¿más dropout? |
| B9 | 3 capas regularizadas | **3** × 256 | — | lineales | mejor | B2b perdió sin dropout (sin dropout entre capas) |
| B7a–c | Una sola tarea | mejor | mejor | mejor | mejor | λ = (1,0,0) · (0,1,0) · (0,0,1): ¿conviene compartir pesos? |

- "Mejor" = mayor F1 promedio en val (conjunto común, `rnn.indices_muestra_rf`).
- B0 sin early stopping ni `ReduceLROnPlateau`; se elige el lr con mejor F1 en la época 3.
- B2–B6: cada cambio se queda solo si mejora el F1 promedio de la mejor hasta ese momento; si no, se descarta y la
  corrida siguiente parte de la configuración anterior. B2b (3 capas) solo corre si B2a (2 capas) mejora.
- B6 completa con early stopping (el efecto del dropout aparece cuando empieza el sobreajuste). Se compara el F1 de la
  mejor época, en qué época llega y la brecha entre la pérdida de train y la de val.
- **B7 va al final, una sola vez**, con la configuración final: después de B0–B6c y de cualquier corrida que se agregue
  en el medio. Son tres entrenamientos independientes (un encoder cada uno); cada uno hace early stopping por el F1 de
  su tarea.

## Costo estimado

A ojo, a partir de la unidireccional (~22 s por época con LSTM 1 × 256 en la RTX 5060 Ti); sin benchmark.

| Encoder | Por época | Corrida completa |
| --- | --- | --- |
| BiLSTM 1 × 256 | ~45 s | ~10 min |
| BiLSTM 2 × 256 | ~90 s | ~20 min |
| BiLSTM 3 × 256 | ~135 s | ~30 min |
| Con proyección | baja el costo de la primera capa | |

B0: ~10 min (4 lr × 3 épocas). B1–B4: ~1,5 h. B5 (h = 512): ~30–40 min. B6–B6c: ~1 h. B7: ~3 veces la configuración final. Las corridas van de a una (en paralelo no se
gana tiempo: cada época pasa a tardar el doble).

## Implementación y ejecución

En el worktree `.claude/worktrees/birnn` (rama `tp2-birnn`; `data/processed` y `.venv` son enlaces al repo principal).

- `scripts/rnn.py`: `--bidireccional` (con `pack_padded_sequence`: la dirección hacia atrás no lee el padding; las
  cabezas reciben 2h), `--proyeccion D` (`Linear(768, D)` + `LayerNorm`; 0 = sin proyección) y
  `--cabezas {lineal,mlp}`. Verificado: la salida de una ventana no cambia si va sola o en un batch con padding.
- `experimentos/correr_birnn.py`: corre B0–B6c en cadena, sin intervención, eligiendo la mejor configuración en cada paso:

  ```bash
  nohup uv run python experimentos/correr_birnn.py > resultados/rnn/birnn_log.txt 2>&1 &
  ```

  - Retoma: una corrida terminada no se repite si su `config.json` coincide con la pedida (si cambió un paso anterior,
    p. ej. el lr elegido, se vuelve a correr); si la cadena se corta, se vuelve a lanzar igual.
  - Antes de cada corrida espera a que no haya otro `scripts/rnn.py` usando la GPU.
  - Estado (F1 de cada corrida, qué cambio quedó, mejor configuración): `resultados/rnn/birnn_estado.json`.
  - `--prueba`: 2 % de train, 1 época, todas las corridas, prefijo `prueba_`.
- `experimentos/correr_birnn_reg.py`: segunda cadena (B8–B9), parte de B6b con la misma lógica; log en
  `resultados/rnn/birnn_reg_log.txt`, estado en `resultados/rnn/birnn_reg_estado.json`.
- B7 no está en la cadena: se corre a mano al final.
