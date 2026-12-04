# Resumen de la simulacion

Periodo evaluado: 2025-11-02 a 2026-10-31 (364 dias).

| Metrica (promedio diario) | Valor |
|---|---|
| WAPE modelo (estacion-hora) | 0.484 |
| WAPE baseline media 4 semanas | 0.536 |
| WAPE baseline semana anterior | 0.633 |
| Mejora vs media 4 sem | 9.6% |
| Mejora vs semana anterior | 23.4% |
| MAE (retiros/estacion-hora) | 1.448 |
| RMSE | 2.478 |
| Sesgo (pronostico/real - 1) | +1.2% |
| WAPE total ciudad por hora | 0.134 |
| WAPE horas pico | 0.492 |
| WAPE top-50 estaciones | 0.359 |
| Cobertura de demanda (estaciones activas) | 100.0% |

Entrenamiento inicial + 13 reentrenamientos (promovidos 5, rechazados 8).

| Fecha | Razon | Decision | WAPE retador | WAPE campeon | Baseline 4 sem |
|---|---|---|---|---|---|
| 2025-10-31 | arranque | promovido | 0.4394 | nan | 0.4571 |
| 2025-11-30 | calendario | promovido | 0.4297 | 0.4363 | 0.4579 |
| 2025-12-29 | drift (PSI max 0.34) | promovido | 0.7064 | 0.7285 | 1.0427 |
| 2026-01-05 | drift (PSI max 0.97) | promovido | 0.5836 | 0.6327 | 0.85 |
| 2026-02-04 | calendario | rechazado | 0.4503 | 0.442 | 0.5145 |
| 2026-02-17 | degradacion (habilidad 7d -0.002 < 0.0) | promovido | 0.4116 | 0.4217 | 0.424 |
| 2026-03-19 | calendario | rechazado | 0.4656 | 0.47 | 0.5586 |
| 2026-04-18 | calendario | rechazado | 0.4308 | 0.4222 | 0.447 |
| 2026-05-18 | calendario | promovido | 0.4474 | 0.4633 | 0.4785 |
| 2026-06-17 | calendario | rechazado | 0.5258 | 0.5221 | 0.562 |
| 2026-07-17 | calendario | rechazado | 0.4736 | 0.4741 | 0.511 |
| 2026-08-16 | calendario | rechazado | 0.4688 | 0.4677 | 0.4938 |
| 2026-09-15 | calendario | rechazado | 0.4725 | 0.47 | 0.5006 |
| 2026-10-15 | calendario | rechazado | 0.4907 | 0.4903 | 0.5228 |
