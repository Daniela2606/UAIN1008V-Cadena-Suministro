# Optimización de la cadena de suministro con análisis de datos (UAIN1008V)

Proyecto de la evaluación final del curso Análisis de Datos.
Estudiante: Yerimi Daniela Granda Mendoza (N00502207).

## Qué hace el proyecto
Genera un conjunto de ventas simulado de consumo masivo (120,000 registros, dic 2025 - nov 2026) con
duplicados, nulos y valores extremos; diagnostica su calidad, lo limpia, hace el análisis exploratorio,
calcula los KPIs y exporta los gráficos y los datos del panel de control.

Los datos son simulados (semilla fija 2026), por lo que los resultados son iguales en cada ejecución.

## Estructura
- `src/pipeline_analisis_datos.py`: script completo (diagnóstico, limpieza, EDA, KPIs, gráficos).
- `data/raw/`: datos originales simulados (se generan al ejecutar).
- `data/processed/`: base depurada (119,280 registros).
- `charts/`: figuras 1 a 8 del informe.
- `dashboard/panel_de_control.html`: panel interactivo (filtros de periodo, canal y región; 2 páginas).
- `dashboard/datos_panel.json`: datos agregados que usa el panel.

## Cómo ejecutarlo
1. Tener Python 3.10 o superior.
2. Instalar dependencias: `pip install -r requirements.txt`
3. Desde la carpeta principal: `python src/pipeline_analisis_datos.py`

## Panel interactivo
Abrir `dashboard/panel_de_control.html` en el navegador (requiere internet para cargar Chart.js).
Usar los tres filtros de la página 1; la página 2 muestra la salud de los datos.
