# Caso Daewoo para el ramo de minería de datos

Este proyecto analiza datos de consumo energético de la industria del acero (DAEWOO Steel Co., 35.040 lecturas de 15 minutos del año 2018) mediante estadística descriptiva, agrupamiento, modelos de clasificación y regresión, y una capa de alertas con LangChain. El análisis se desarrolla en varios notebooks y utiliza módulos Python reutilizables para cargar y procesar los datos.

# Estructura de archivos

```text
Proyecto_Mineria_de_Datos_Daewoo/
├── data/
│   ├── raw/
│   │   └── Steel_industry_data.csv          # Dataset original
│   └── clean/
│       └── Steel_industry_clean.csv         # Dataset procesado para el análisis
├── notebooks/
│   ├── Tarea_2.ipynb                        # Análisis exploratorio y preparación de datos
│   ├── Tarea_3_MD.ipynb                     # Aplicación de clustering
│   ├── Tarea_4_MD.ipynb                     # Árboles de decisión, Random Forest y AdaBoost
│   ├── Tarea_5_MD.ipynb                     # SVM y métodos de validación
│   └── Tarea_Final_MD.ipynb                 # Proyecto final: regresión, K-Means, análisis factorial y agente
├── informe_figuras/                         # Figuras (PNG) y tablas (CSV) generadas para el informe
├── demo/
│   ├── demo_agente.py                       # Chat por consola con el agente (reglas u Ollama)
│   └── app_web.py                           # Interfaz web opcional del agente (Gradio)
├── src/
│   ├── analisis_datos/
│   │   ├── __init__.py
│   │   ├── categoricas.py                   # Frecuencias de variables categóricas
│   │   ├── estadistico.py                   # Estadísticos descriptivos
│   │   ├── graficos.py                      # Gráficos exploratorios
│   │   ├── ingesta.py                       # Localización de la raíz y carga de datos
│   │   └── outliers.py                      # Detección, auditoría e imputación de atípicos
│   ├── clustering/
│   │   ├── __init__.py
│   │   ├── jerarquico.py                    # Clustering jerárquico
│   │   ├── knn.py                            # Modelos KNN y métricas
│   │   └── preparacion.py                    # Preparación de datos para clustering y regresión
│   ├── modelos_aprendizaje/
│   │   ├── __init__.py
│   │   ├── adaboost.py                       # Modelo AdaBoost
│   │   ├── arbol_decision.py                 # Modelo de árbol de decisión
│   │   ├── evaluacion_modelo.py              # Evaluación de modelos
│   │   ├── preparacion.py                    # Preparación de datos
│   │   ├── pronostico.py                     # Funciones de pronóstico
│   │   ├── random_forest.py                  # Modelo Random Forest
│   │   └── redes_bayesianas.py               # Modelos de redes bayesianas
│   ├── proyecto_final/                      # Código exclusivo del proyecto final (no lo usan las tareas)
│   │   ├── __init__.py
│   │   ├── analisis/
│   │   │   ├── factorial.py                 # Determinante, Bartlett, KMO, PCA, comunalidades y varimax
│   │   │   ├── kmeans.py                    # K-Means: codo, silueta y comparación con Ward
│   │   │   ├── figuras_kmeans_pca.py        # Figuras 1, 2 y 4 y tablas de K-Means, correlaciones y PCA
│   │   │   ├── figuras_perfiles.py          # Figuras 3 y 5: cargas varimax y perfiles de K-Means (desde los CSV)
│   │   │   └── resultados_clasificacion.py  # CSV de las Tablas 6, 7 y 8 (modelos, ablación, kernels SVM)
│   │   ├── regresion/
│   │   │   ├── experimento.py               # Regresión de Usage_kWh con líneas base y métricas
│   │   │   └── figuras.py                   # Figuras 6 a 9 de la regresión y CSV de MAPE por tramo
│   │   └── agente/
│   │       ├── herramientas.py              # Herramientas que envuelven los modelos (1, 4 y 24 h)
│   │       └── agente.py                    # Agente de reglas y agente LangChain
│   └── SVM_CV/
│       ├── __init__.py
│       ├── datos.py                          # Preparación y carga de datos
│       ├── diagnosticos.py                   # Diagnósticos de modelos
│       ├── graficos.py                       # Gráficos de análisis
│       ├── modelos_svm.py                    # Modelos SVM
│       └── validacion_cruzada.py             # Validación cruzada
│
├── .gitignore
├── README.md
├── requirements.txt                          # Dependencias base (notebooks y modelos)
└── requirements_agente.txt                   # Dependencias adicionales del agente (LangChain, Ollama, Gradio)
```

Los cuadernos `Tarea_2` a `Tarea_5` usan los módulos de `clustering/`, `modelos_aprendizaje/`, `SVM_CV/` y `analisis_datos/`; el cuaderno final usa además `src/proyecto_final/`. Los notebooks utilizan los datos de `data/`; el dataset procesado se encuentra en `data/clean/Steel_industry_clean.csv`. Las carpetas del entorno virtual (`venv/`) y los checkpoints de Jupyter son locales y no forman parte del código fuente del proyecto.

# Herramientas usadas

| Herramienta | Para qué se usa | Dónde |
| --- | --- | --- |
| Python y Jupyter Lab | Todo el desarrollo y los cuadernos | `notebooks/` |
| pandas y NumPy | Carga, limpieza y transformación de los datos | `src/analisis_datos/`, `src/clustering/preparacion.py` |
| scikit-learn | Modelos, escalamiento, validación cruzada, PCA, K-Means | `src/` completo |
| SciPy | Prueba de Bartlett y pruebas estadísticas | `src/proyecto_final/analisis/factorial.py` |
| Matplotlib y Seaborn | Figuras del informe | `src/proyecto_final/*/figuras*.py`, `src/analisis_datos/graficos.py` |
| LangChain y LangGraph | Agente que elige entre las cuatro herramientas | `src/proyecto_final/agente/agente.py` |
| Ollama (Llama 3.1, Llama 3.2) | Modelo de lenguaje local para el agente | `demo/demo_agente.py` |
| Gradio | Interfaz web opcional del agente | `demo/app_web.py` |

# Instalación

Todos los comandos se ejecutan desde la raíz del repositorio (Linux o macOS; en Windows, la activación del entorno es `venv\Scripts\activate`).

## 1. Crear y activar el entorno virtual

```bash
python3 -m venv venv
source venv/bin/activate
```

Cuando el entorno está activo, el prompt de la terminal comienza con `(venv)`. Hay que activarlo cada vez que se abre una terminal nueva.

## 2. Instalar las dependencias base

```bash
pip install -r requirements.txt
```

Con esto ya se pueden ejecutar todos los notebooks y el agente en modo de reglas.

## 3. Instalar las dependencias del agente

```bash
pip install -r requirements_agente.txt
```

Instala LangChain, LangGraph, el conector de Ollama y Gradio (esta última solo se necesita para la interfaz web y es opcional).

## 4. Instalar Ollama y descargar el modelo

Ollama es un programa independiente (no se instala con pip) que ejecuta el modelo de lenguaje en el propio computador, sin internet ni clave de acceso. Este paso solo es necesario para el modo LangChain.

```bash
curl -fsSL https://ollama.com/install.sh | sh     # instala Ollama (Linux)
ollama --version                                    # comprueba la instalación
ollama pull llama3.1                                # descarga el modelo (≈4,9 GB)
```

Modelos alternativos, si `llama3.1` no elige bien las herramientas o el equipo tiene poca memoria:

| Modelo | Tamaño aprox. | Cuándo usarlo |
| --- | --- | --- |
| `llama3.1` | 4,9 GB | Recomendado por defecto. |
| `qwen2.5:7b` | 4,7 GB | Alternativa que suele elegir mejor las herramientas. |
| `llama3.2:3b` | 2,0 GB | Equipos con menos de 8 GB de memoria libre; se equivoca más. |

En Windows y macOS, Ollama se descarga como instalador desde https://ollama.com.

# Cómo ejecutar

## Notebooks

```bash
jupyter lab
```

`notebooks/Tarea_Final_MD.ipynb` ejecuta la regresión de `Usage_kWh`, K-Means, las correlaciones y el análisis factorial (determinante, Bartlett, KMO, PCA, comunalidades y varimax), y deja el agente listo para probar. Para correrlo completo: *Run → Run All Cells* (tarda unos 2 minutos). Las figuras y tablas se guardan en `informe_figuras/`.

## Agente de alertas

Responde preguntas sobre el estado de la planta, el nivel de carga esperado, el consumo esperado y las alertas de carga máxima, con horizontes de **1, 4 y 24 horas**. Los instantes se escriben como `AAAA-MM-DD HH:MM` y deben estar dentro de 2018.

**Modo de reglas** (no requiere internet, Ollama ni clave de acceso):

```bash
python demo/demo_agente.py
```

**Modo LangChain con Ollama** (requiere los pasos 3 y 4 de la instalación y que Ollama esté en ejecución):

```bash
python demo/demo_agente.py --modo ollama
python demo/demo_agente.py --modo ollama --modelo qwen2.5:7b     # con otro modelo
```

**Interfaz web** (opcional, requiere Gradio):

```bash
python demo/app_web.py                    # modo de reglas
python demo/app_web.py --modo ollama      # modo LangChain con Ollama
```

Abre la dirección que imprime la terminal (normalmente http://127.0.0.1:7860).

Ejemplos de preguntas. La fecha y hora que escribas es el instante **en que se consulta** ("ahora"); el sistema pronostica hacia adelante desde ese instante, con un horizonte de 1, 4 o 24 horas (si no indicas el horizonte, usa 1 hora):

- ¿Cómo está la planta a las 2018-10-02 09:45?
- Son las 2018-10-02 09:45. ¿Hay riesgo de pico de carga en la próxima hora?
- Son las 2018-10-02 09:45. ¿Cuánto consumirá la planta dentro de 4 horas?
- Son las 2018-10-02 09:45. ¿Qué carga habrá dentro de 24 horas?

Para salir del chat por consola se escribe `salir`. La primera ejecución tarda unos 20 segundos en entrenar los modelos.

## Solución de problemas

- **`connection refused` en modo Ollama:** Ollama no está en ejecución. Se inicia con `ollama serve` en otra terminal.
- **Respuestas muy lentas:** sin tarjeta gráfica compatible, el modelo corre en CPU y puede tardar decenas de segundos por respuesta. En ese caso conviene usar el modo de reglas.
- **El modelo inventa cifras o no llama a las herramientas:** probar con otro modelo (`qwen2.5:7b`). Las cifras correctas son las que entrega el modo de reglas.
- **`ModuleNotFoundError`:** el entorno virtual no está activado, o falta instalar un `requirements`.
