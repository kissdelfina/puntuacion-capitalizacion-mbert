# TP II — Resultados de la RNN bidireccional

Plan: `docs/plan_biRNN.md`. Código: `scripts/rnn.py`, `experimentos/correr_birnn.py` (cadena B0–B6c) y
`scripts/graficar_rnn.py`. Datos: `instancias-v2`. Evaluación: F1 macro a nivel palabra sobre el conjunto común de val
(203 mil palabras). Historial: `resultados/rnn/B*/` y `resultados/rnn/birnn_log.txt`.

Salvo B0, estas corridas usaron `ReduceLROnPlateau` (el lr baja a la mitad si val no mejora), que se sacó de `scripts/rnn.py` el 18/11.
Para reproducirlas hay que usar el código del commit `8046a17`.

## Resumen

Cada corrida parte de la mejor hasta ese momento; el cambio se queda solo si sube el F1 promedio.

| # | Cambio | Mejor época | ini | fin | cap | promedio | ¿Queda? | s / época |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| — | Unidireccional final (k = 3, h = 512) | 6 | 0,822 | 0,717 | 0,810 | 0,783 | | 59 |
| B1 | Base: BiLSTM 1 × 256, lr 1e-2 | 6 | 0,821 | 0,701 | 0,812 | 0,778 | | 39 |
| B2a | 2 capas | 6 | 0,835 | 0,738 | 0,835 | 0,803 | ✅ | 59 |
| B2b | 3 capas | 12 | 0,828 | 0,725 | 0,832 | 0,795 | ❌ | 79 |
| B3 | Proyección 768→256 | 15 | 0,830 | 0,729 | 0,826 | 0,795 | ❌ | 50 |
| B4 | Cabezas MLP | 12 | 0,824 | 0,710 | 0,818 | 0,784 | ❌ | 65 |
| B5 | h = 512 | 13 | 0,828 | 0,720 | 0,820 | 0,789 | ❌ | 151 |
| B6 | Dropout 0,2 | 12 | 0,838 | 0,744 | 0,839 | 0,807 | ✅ | 62 |
| **B6b** | **Weight decay 1e-2** | **15** | **0,844** | **0,753** | **0,849** | **0,815** | ✅ | 61 |
| B6c | h = 512 (con dropout 0,2 y wd 1e-2) | 14 | 0,840 | 0,749 | 0,839 | 0,809 | ❌ | 159 |
| B8a | Weight decay 3e-2 | 15 | 0,845 | 0,759 | 0,849 | 0,818 | ✅ | 62 |
| B8b | Weight decay 1e-1 | 13 | 0,838 | 0,746 | 0,835 | 0,807 | ❌ | 62 |
| B8c | Dropout 0,3 | 11 | 0,839 | 0,751 | 0,843 | 0,811 | ❌ | 63 |
| **B9** | **3 capas (con wd 3e-2)** | **15** | **0,851** | **0,769** | **0,847** | **0,822** | ✅ | 84 |

**Mejor modelo de la RNN bidireccional (`B9_capas3`): BiLSTM 3 × 256, cabezas lineales, dropout 0,2, weight decay
3e-2, lr 1e-2 → F1 promedio 0,822** (+0,039 sobre la unidireccional). B0–B6c: ~3 h de GPU; B8–B9: 67 min.

## B0 — learning rate

BiLSTM 1 × 256, 3 épocas, sin early stopping ni plateau.

| lr | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- |
| 3e-4 | 0,777 | 0,617 | 0,720 | 0,705 |
| 1e-3 | 0,807 | 0,670 | 0,785 | 0,754 |
| 3e-3 | 0,818 | 0,693 | 0,799 | 0,770 |
| **1e-2** | **0,817** | **0,693** | **0,813** | **0,774** |

![F1 en val por época según lr](figuras/b0_f1.png)

- **Elegido: lr 1e-2**, por cap; en ini y fin empata con 3e-3. Es el borde del rango probado.

## B1–B2 — base y capas

![F1 en val por época según capas](figuras/b1_f1.png)

![Pérdida de train y val por época según capas](figuras/b1_perdida.png)

- La Bi de 1 capa sin shift (0,778) ya iguala a la unidireccional con shift.
- **2 capas: +0,025**, la mayor mejora de la cadena. 3 capas pierde (0,795) y tarda 1,3 veces más.
- Con 2 capas el sobreajuste empieza temprano: la pérdida de val es mínima en la época 4 y el early stopping corta en
  la 9.

## B3–B5 — proyección, cabezas MLP y h = 512

![F1 en val por época, B3–B5](figuras/b3_f1.png)

- Ninguno mejora a 2 capas. Los tres arrancan más abajo y aprenden más lento.
- B3 con hasta 30 épocas (`B3_proy256_30ep`): repite las primeras 15 y después no mejora (0,791 y 0,792 en las épocas
  16–17). Se cortó en la 18 por el error de la GPU (ver B6), así que no llegó a terminar el early stopping.
- h = 512 cuesta 2,6 veces más por época y no suma.

## B6 — regularización

![F1 en val por época, B6–B6c](figuras/b6_f1.png)

![Pérdida de train y val por época, B6–B6c](figuras/b6_perdida.png)

- **Dropout 0,2 (+0,005) y weight decay 1e-2 (+0,008) suman.** Corren el sobreajuste: la pérdida de val llega a su
  mínimo en la época 9 (antes, en la 4) y el entrenamiento sigue hasta la 15.
- B6b con hasta 30 épocas (`B6b_wd1e-2_30ep`): repite exactamente las primeras 15 y el early stopping corta en la 18,
  sin mejorar (0,814 · 0,813 · 0,813). **La mejor época sigue siendo la 15 (0,815): B6b ya había convergido.**
- h = 512 con regularización (B6c) tampoco gana: 0,809, a 2,6 veces el costo.
- B6c se cortó la primera vez en la época 8 por un error de la GPU (`CUDA_ERROR_LAUNCH_TIMEOUT`; en el kernel, Xid 8:
  el watchdog del driver da la GPU por trabada); se volvió a correr entera. El mismo error cortó `B3_proy256_30ep`.

## B8–B9 — más regularización y 3 capas

Segunda cadena (`experimentos/correr_birnn_reg.py`), desde B6b: B6b quedaba con una brecha grande entre train y val (F1 de
fin 0,814 / 0,753; de cap 0,937 / 0,849).

![F1 en val por época, B8–B9](figuras/b8_f1.png)

![Pérdida de train y val por época, B8–B9](figuras/b8_perdida.png)

- **Weight decay 3e-2: +0,002** (dentro del ruido), pero achica la brecha (fin 0,798 / 0,759) y la pérdida de val ya
  no sube al final. 1e-1 se pasa (0,807) y dropout 0,3 también (0,811).
- **3 capas con regularización: +0,005** (0,822). Sin dropout ni weight decay perdían (B2b); con regularización la
  profundidad sí suma, sobre todo en fin (+0,010: `,` 0,635, `?` 0,666).
- B9 llegaba a su mejor F1 en la última época (15). Con hasta 30 épocas (`B9_capas3_30ep`, cortada en la 11 por la GPU
  y seguida desde la 10 en `B9_capas3_30ep_cont`) se estanca: mejor 0,822 en la época 19, early stopping en la 22, y
  la pérdida de val es mínima en la 16–17. **Ya había convergido; queda B9 (15 épocas).**

## Mejor modelo por clase y por corpus

F1 por clase, comparado con la unidireccional final:

| Modelo | `¿` | `,` | `.` | `?` | cap 1 | cap 2 | cap 3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Uni k = 3, h = 512 | 0,648 | 0,550 | 0,751 | 0,598 | 0,838 | 0,592 | 0,841 |
| B1 base Bi | 0,646 | 0,514 | 0,747 | 0,577 | 0,832 | 0,606 | 0,841 |
| B6b | 0,692 | 0,607 | 0,787 | 0,644 | 0,863 | **0,686** | **0,874** |
| **B9** | **0,706** | **0,635** | **0,800** | **0,666** | **0,872** | 0,667 | 0,872 |

F1 promedio por corpus:

| Corpus | Palabras | Uni | B6b | **B9** |
| --- | --- | --- | --- | --- |
| Europarl | 20 mil | 0,833 | 0,884 | **0,894** |
| NewsCommentary | 11 mil | 0,823 | 0,878 | **0,882** |
| TED | 8 mil | 0,815 | 0,842 | **0,850** |
| all_wikis | 37 mil | 0,740 | 0,752 | **0,813** |
| ln | 31 mil | 0,759 | **0,816** | 0,810 |
| GlobalVoices | 19 mil | 0,756 | 0,806 | **0,808** |
| OpenSubtitles | 78 mil | 0,756 | 0,789 | **0,793** |

- Contra la unidireccional mejoran todas las clases raras; las que más, `,` (+0,09) y cap 2 (+0,08).
- all_wikis era el corpus más flojo con B6b (ini 0,750); con B9 su ini pasa a 0,900. Tiene pocos `¿`, así que su F1
  de ini es muy ruidoso.

## Pendiente

- Umbrales por clase sobre los logits (precisión > recall en todas las clases raras).
- B7 (una sola tarea, λ = (1,0,0) · (0,1,0) · (0,0,1)) con la configuración final, a mano.
