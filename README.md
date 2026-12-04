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
│   └── Tarea_Final_MD.ipynb                 # Regresión, K-Means, PCA y agente de alertas
├── informe_figuras/                         # Figuras (PNG) y tablas (CSV) generadas para el informe
├── demo/
│   ├── demo_agente.py                       # Chat por consola con el agente (reglas u Ollama)
│   └── app_web.py                           # Interfaz web opcional del agente (Gradio)
├── src/
│   ├── agente/
│   │   ├── __init__.py
│   │   ├── herramientas.py                   # Herramientas que envuelven los modelos (1, 4 y 24 h)
│   │   └── agente.py                         # Agente de reglas y agente LangChain
│   ├── analisis_datos/
│   │   ├── __init__.py
│   │   ├── categoricas.py                   # Frecuencias de variables categóricas
│   │   ├── estadistico.py                   # Estadísticos descriptivos
│   │   ├── factorial.py                     # PCA, KMO y prueba de Bartlett
│   │   ├── figuras_kmeans_pca.py            # Figuras de K-Means, correlaciones y PCA
│   │   ├── graficos.py                      # Gráficos exploratorios
│   │   ├── ingesta.py                       # Localización de la raíz y carga de datos
│   │   └── outliers.py                      # Detección, auditoría e imputación de atípicos
│   ├── clustering/
│   │   ├── __init__.py
│   │   ├── jerarquico.py                    # Clustering jerárquico
│   │   ├── kmeans.py                        # K-Means: codo, silueta y comparación con Ward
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
│   ├── regresion/
│   │   ├── __init__.py
│   │   ├── experimento.py                    # Regresión de Usage_kWh con líneas base y métricas
│   │   └── figuras.py                        # Figuras de la regresión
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

Los notebooks utilizan los datos de `data/`; el dataset procesado se encuentra en `data/clean/Steel_industry_clean.csv`. Las carpetas del entorno virtual (`venv/`) y los checkpoints de Jupyter son locales y no forman parte del código fuente del proyecto.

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

`notebooks/Tarea_Final_MD.ipynb` ejecuta la regresión de `Usage_kWh`, K-Means, las correlaciones y el PCA, y deja el agente listo para probar. Para correrlo completo: *Run → Run All Cells* (tarda unos 2 minutos). Las figuras y tablas se guardan en `informe_figuras/`.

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
