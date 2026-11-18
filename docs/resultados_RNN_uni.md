# TP II — Resultados de la RNN unidireccional

Plan: `docs/plan_RNN_uni.md`. Código: `scripts/rnn.py` y `scripts/graficar_rnn.py`. Datos: `instancias-v2`. Evaluación: F1
macro a nivel palabra sobre el conjunto común de val (203 mil palabras). Historial completo: `resultados/rnn/`.

Salvo la corrida 0, estas corridas usaron `ReduceLROnPlateau` (el lr baja a la mitad si val no mejora), que se sacó de `scripts/rnn.py` el 18/11.
Para reproducirlas hay que usar el código del commit `8046a17`.

## Corrida 0 — learning rate

LSTM 1×256, k = 0, α = 0, 3 épocas, sin early stopping ni plateau. ~21 s por época (RTX 5060 Ti).

| lr | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- |
| 3e-4 | 0,699 | 0,401 | 0,543 | 0,548 |
| 1e-3 | 0,719 | 0,464 | 0,580 | 0,588 |
| **3e-3** | **0,723** | **0,490** | **0,614** | **0,609** |
| 1e-2 | 0,720 | 0,478 | 0,613 | 0,604 |

![F1 en val por época](figuras/c0_f1.png)

![Pérdida de train y val por época](figuras/c0_perdida.png)

F1 por clase, lr 3e-3 (época 3):

| ini | | fin | | | | cap | | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nada | `¿` | nada | `,` | `.` | `?` | 0 | 1 | 2 | 3 |
| 0,995 | 0,452 | 0,934 | 0,210 | 0,427 | 0,389 | 0,959 | 0,766 | 0,113 | 0,618 |

- **Elegido: lr 3e-3.** Mejor F1 en la época 3. 1e-2 arranca mejor (épocas 1–2) pero se estanca antes.
- Sin sobreajuste: la pérdida de train y la de val van juntas, y las curvas siguen subiendo en la época 3.
- Lo más flojo: cap 2 (0,11) y `,` (0,21).

## Corrida 1 — base

LSTM 1×256, k = 0, α = 0, lr 3e-3, `ReduceLROnPlateau`, early stopping (paciencia 3). 15 épocas, 5,4 min.

| Mejor época | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- |
| 12 | 0,725 | 0,514 | 0,630 | **0,623** |

![F1 en val por época](figuras/c1_f1.png)

![Pérdida de train y val por época](figuras/c1_perdida.png)

F1 por clase (época 12):

| ini | | fin | | | | cap | | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nada | `¿` | nada | `,` | `.` | `?` | 0 | 1 | 2 | 3 |
| 0,995 | 0,455 | 0,936 | 0,225 | 0,477 | 0,418 | 0,961 | 0,776 | 0,125 | 0,660 |

- Se estanca desde la época ~9 (0,623 en las épocas 9 y 12; +0,014 sobre la época 3). El lr bajó en las épocas 9,
  12 y 15.
- Desde la época 9 la pérdida de val sube levemente mientras la de train sigue bajando: empieza el sobreajuste.
- `ini` casi no mejora con las épocas (0,72–0,73): sin ver lo que sigue, `¿` queda en 0,46.

## Corrida 2 — shift k

Igual que la base, pero la salida de cada token sale k tokens después. k = 3 y k = 5 corrieron en paralelo (48 s por
época cada una: no se ganó tiempo).

| k | Mejor época | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- | --- |
| 0 (corrida 1) | 12 | 0,725 | 0,514 | 0,630 | 0,623 |
| 2 | 12 | 0,809 | 0,695 | 0,799 | 0,768 |
| **3** | 15 | 0,815 | 0,705 | 0,810 | **0,777** |
| 5 | 11 | 0,818 | 0,706 | 0,809 | 0,778 |

![F1 en val por época según k](figuras/c2_f1.png)

![Pérdida de train y val por época según k](figuras/c2_perdida.png)

F1 por clase:

| k | `¿` | `,` | `.` | `?` | cap 1 | cap 2 | cap 3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0,455 | 0,225 | 0,477 | 0,418 | 0,776 | 0,125 | 0,660 |
| 2 | 0,623 | 0,507 | 0,735 | 0,573 | 0,830 | 0,559 | 0,837 |
| 3 | 0,635 | 0,530 | 0,739 | 0,585 | 0,831 | 0,607 | 0,834 |
| 5 | 0,640 | 0,535 | 0,746 | 0,576 | 0,830 | 0,609 | 0,826 |

- **Elegido: k = 3.** El salto está entre k = 0 y k = 2 (+0,145); de 3 a 5 es un empate (+0,0006), y con k = 3 la red
  ve menos adelante (más cerca de la RNN unidireccional pura).
- cap 2 pasa de 0,12 a 0,61: con k = 0 la capitalización se lee en el primer subtoken de la palabra, sin haber visto
  el resto (`m` de `m ##c ##dona ##ld`).
- Mismo patrón de sobreajuste que la base desde la época ~9.

## Corrida 3 — pesos de clase α = 0,5

k = 3, pesos `(1/frecuencia)^0,5` en la pérdida. Early stopping en la época 6 (2,3 min).

| α | Mejor época | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- | --- |
| **0 (corrida 2)** | 15 | **0,815** | **0,705** | **0,810** | **0,777** |
| 0,5 | 3 | 0,773 | 0,681 | 0,781 | 0,745 |

![F1 en val por época según α](figuras/c3_f1.png)

![Pérdida de train y val por época según α](figuras/c3_perdida.png)

| α | `¿` | `,` | `.` | `?` | cap 1 | cap 2 | cap 3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0,635 | 0,530 | 0,739 | 0,585 | 0,831 | 0,607 | 0,834 |
| 0,5 | 0,554 | 0,519 | 0,707 | 0,543 | 0,812 | 0,557 | 0,793 |

- **Elegido: α = 0.** Con pesos empeoran todas las clases, también las raras: sube el recall pero cae más la
  precisión (`¿`: precisión 0,79 → 0,45, recall 0,53 → 0,71; cap 2: 0,78 → 0,45 y 0,50 → 0,73).
- La pérdida graficada es la CE sin pesos (por eso queda más alta con α = 0,5).

## Corridas 3b y 3c — dropout

Dropout a la salida de la LSTM, en las dos líneas: con shift (k = 3) y base (k = 0). 0,2 = corridas 2 y 1.

| Línea | Dropout | Mejor época | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- | --- | --- |
| k = 3 | **0** | 10 | 0,819 | 0,706 | 0,809 | **0,778** |
| k = 3 | 0,2 | 15 | 0,815 | 0,705 | 0,810 | 0,777 |
| k = 3 | 0,4 | 12 | 0,814 | 0,698 | 0,810 | 0,774 |
| k = 0 | **0** | 11 | 0,728 | 0,525 | 0,638 | **0,630** |
| k = 0 | 0,2 | 12 | 0,725 | 0,514 | 0,630 | 0,623 |
| k = 0 | 0,4 | 12 | 0,723 | 0,504 | 0,625 | 0,617 |

![Pérdida de train y val según dropout, k = 3](figuras/c3b_perdida.png)

![Pérdida de train y val según dropout, k = 0](figuras/c3c_perdida.png)

| Línea | Dropout | `¿` | `,` | `.` | `?` | cap 1 | cap 2 | cap 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k = 3 | 0 | 0,641 | 0,529 | 0,742 | 0,585 | 0,833 | 0,594 | 0,841 |
| k = 3 | 0,2 | 0,635 | 0,530 | 0,739 | 0,585 | 0,831 | 0,607 | 0,834 |
| k = 3 | 0,4 | 0,631 | 0,511 | 0,738 | 0,578 | 0,830 | 0,604 | 0,838 |
| k = 0 | 0 | 0,460 | 0,253 | 0,479 | 0,430 | 0,778 | 0,154 | 0,659 |
| k = 0 | 0,2 | 0,455 | 0,225 | 0,477 | 0,418 | 0,776 | 0,124 | 0,660 |
| k = 0 | 0,4 | 0,452 | 0,203 | 0,472 | 0,405 | 0,774 | 0,111 | 0,654 |

- **Elegido: dropout 0 en las dos líneas.** Con k = 3 es un empate (±0,004); en la base empeora de forma pareja al
  subir el dropout.
- El dropout no corre el sobreajuste: la pérdida de val deja de bajar en la época ~9 con los tres valores.

## Corridas 4a y 4b — capacidad h = 512

Dropout 0. 2,63 M parámetros entrenables (2,5× los de h = 256). 

| Línea | h | Mejor época | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- | --- | --- |
| k = 0 | 256 | 11 | 0,728 | 0,525 | 0,638 | 0,630 |
| k = 0 | **512** | 6 | **0,738** | **0,528** | **0,647** | **0,638** |
| k = 3 | 256 | 10 | 0,819 | 0,706 | 0,809 | 0,778 |
| k = 3 | **512** | 6 | **0,822** | **0,717** | **0,810** | **0,783** |

![F1 en val por época según h](figuras/c4_f1.png)

| Línea | h | `¿` | `,` | `.` | `?` | cap 1 | cap 2 | cap 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k = 0 | 256 | 0,460 | 0,253 | 0,479 | 0,430 | 0,778 | 0,154 | 0,659 |
| k = 0 | 512 | 0,480 | 0,258 | 0,482 | 0,434 | 0,781 | 0,181 | 0,667 |
| k = 3 | 256 | 0,641 | 0,529 | 0,742 | 0,585 | 0,833 | 0,594 | 0,841 |
| k = 3 | 512 | 0,648 | 0,550 | 0,751 | 0,598 | 0,838 | 0,592 | 0,841 |

- **h = 512 mejora poco** (+0,005 a +0,008) y llega antes a su mejor época (6); sobreajusta antes.
- La 4a se cortó la primera vez en la época 8 y se volvió a correr entera: early stopping en la época 9, mejor época
  la 6 (los mismos números que la corrida cortada). En la base, h = 512 mejora más las clases raras (`¿` +0,02, cap 2
  +0,03).
- **Mejor modelo de la RNN unidireccional: k = 3, h = 512, dropout 0, α = 0 → F1 promedio 0,783** (`c4b_shift3_h512`).
