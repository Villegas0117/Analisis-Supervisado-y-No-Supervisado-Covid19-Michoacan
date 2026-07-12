from pathlib import Path
import json
import sys
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ==========================================================
# CONFIGURAR SALIDA DE CONSOLA EN UTF-8
# ==========================================================

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="replace"
    )

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(
        encoding="utf-8",
        errors="replace"
    )
# ==========================================================
# 1. CONFIGURACIÓN GENERAL
# ==========================================================

SEMILLA = 42
PORCENTAJE_PRUEBA = 0.20

# Se utiliza una muestra para buscar parámetros.
# Después, el mejor modelo se entrena con todos los datos
# disponibles en el conjunto de entrenamiento.
MAX_FILAS_OPTIMIZACION = 80000
N_TRABAJOS = 2

# Número de procesos usados por algunos algoritmos.
# Puede cambiarse a -1 para usar todos los núcleos.

CARPETA_DATOS = Path("datos_preparados_michoacan")
CARPETA_RESULTADOS = Path("resultados_aprendizaje_supervisado")

CARPETA_MODELOS = CARPETA_RESULTADOS / "modelos"
CARPETA_MATRICES = CARPETA_RESULTADOS / "matrices_confusion"
CARPETA_REPORTES = CARPETA_RESULTADOS / "reportes"

for carpeta in [
    CARPETA_RESULTADOS,
    CARPETA_MODELOS,
    CARPETA_MATRICES,
    CARPETA_REPORTES
]:
    carpeta.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

print("==================================================")
print("APRENDIZAJE SUPERVISADO - COVID-19 MICHOACÁN")
print("==================================================")


# ==========================================================
# 2. DEFINICIÓN DE LOS TRES CASOS
# ==========================================================

casos = {
    "caso1_uci": {
        "archivo": CARPETA_DATOS / "caso1_uci_preparado.parquet",
        "objetivo": "objetivo_uci",
        "activacion": "ActObjetivoUci",
        "descripcion": "Predicción de ingreso a UCI"
    },

    "caso2_intubacion": {
        "archivo": CARPETA_DATOS / "caso2_intubacion_preparado.parquet",
        "objetivo": "objetivo_intubado",
        "activacion": "ActObjetivoIntubado",
        "descripcion": "Predicción de intubación"
    },

    "caso3_alto_riesgo": {
        "archivo": CARPETA_DATOS / "caso3_alto_riesgo_preparado.parquet",
        "objetivo": "objetivo_alto_riesgo",
        "activacion": "ActObjetivoAltoRiesgo",
        "descripcion": "Predicción de perfil clínico de alto riesgo"
    }
}


# ==========================================================
# 3. DEFINICIÓN DE LOS ALGORITMOS
# ==========================================================

algoritmos = {
    "RegresionLogistica": {
    "modelo": Pipeline([
        (
            "escalador",
            StandardScaler()
        ),
        (
            "clasificador",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1500,
                random_state=SEMILLA,
                solver="liblinear",
                l1_ratio=0.0
            )
        )
    ]),

    "parametros": {
        "clasificador__C": [
            0.01,
            0.05,
            0.1,
            0.5,
            1.0,
            5.0,
            10.0
        ],

        # 0.0 equivale a regularización L2.
        # 1.0 equivale a regularización L1.
        "clasificador__l1_ratio": [
            0.0,
            1.0
        ],

        "clasificador__solver": [
            "liblinear"
        ]
    },

    "iteraciones": 10
    },

    "ArbolDecision": {
        "modelo": DecisionTreeClassifier(
            criterion="gini",
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=SEMILLA
        ),

        "parametros": {
            "criterion": [
                "gini",
                "entropy",
                "log_loss"
            ],
            "max_depth": [
                4,
                8,
                12,
                18,
                25
            ],
            "min_samples_split": [
                2,
                10,
                30,
                50
            ],
            "min_samples_leaf": [
                1,
                5,
                10,
                20
            ],
            "max_features": [
                None,
                "sqrt",
                "log2"
            ]
        },

        "iteraciones": 12
    },

    "RandomForest": {
        "modelo": RandomForestClassifier(
            n_estimators=150,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=SEMILLA,
            n_jobs=N_TRABAJOS
        ),

        "parametros": {
            "n_estimators": [
                100,
                150,
                200,
                300
            ],
            "max_depth": [
                8,
                12,
                18,
                25
            ],
            "min_samples_split": [
                2,
                10,
                30
            ],
            "min_samples_leaf": [
                1,
                3,
                5,
                10
            ],
            "max_features": [
                "sqrt",
                "log2",
                0.5
            ],
            "class_weight": [
                "balanced",
                "balanced_subsample"
            ]
        },

        "iteraciones": 10
    }
}


# ==========================================================
# 4. FUNCIÓN PARA CARGAR Y VALIDAR UN CASO
# ==========================================================

def cargar_caso(configuracion):
    """
    Carga un archivo Parquet con Polars.

    Conserva únicamente los registros donde la columna
    de activación de la variable objetivo vale 1.

    También elimina la variable objetivo, la activación y
    las columnas constantes del conjunto de características.
    """

    archivo = configuracion["archivo"]
    columna_objetivo = configuracion["objetivo"]
    columna_activacion = configuracion["activacion"]

    if not archivo.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo preparado: {archivo}"
        )

    datos = pl.read_parquet(archivo)

    print("\nArchivo cargado:", archivo)
    print("Registros originales:", datos.height)
    print("Columnas originales:", len(datos.columns))

    if columna_objetivo not in datos.columns:
        raise ValueError(
            f"No existe la columna objetivo: {columna_objetivo}"
        )

    if columna_activacion not in datos.columns:
        raise ValueError(
            f"No existe la columna de activación: "
            f"{columna_activacion}"
        )

    # Solo se usan registros válidos para el caso.
    datos = datos.filter(
        pl.col(columna_activacion) == 1
    )

    print("Registros activos:", datos.height)

    if datos.height == 0:
        raise ValueError(
            "No existen registros activos para este caso."
        )

    # Asegurar que la variable objetivo sea entera.
    datos = datos.with_columns(
        pl.col(columna_objetivo)
        .cast(pl.Int8, strict=False)
        .alias(columna_objetivo)
    )

    # Comprobar distribución de clases.
    distribucion = (
        datos.group_by(columna_objetivo)
        .agg(pl.len().alias("total"))
        .sort(columna_objetivo)
    )

    print("Distribución de clases:")

    for fila in distribucion.iter_rows(named=True):
        clase = int(fila[columna_objetivo])
        total = int(fila["total"])

        print(
            f"Clase {clase}: "
            f"{total:,} registros"
        )

    if datos.get_column(columna_objetivo).n_unique() < 2:
        raise ValueError(
            "La variable objetivo solo contiene una clase. "
            "No se puede entrenar un clasificador."
        )

    # Columnas que no deben usarse como características.
    columnas_excluir = [
        columna_objetivo,
        columna_activacion
    ]

    caracteristicas = [
        columna
        for columna in datos.columns
        if columna not in columnas_excluir
    ]

    # Detectar columnas que tienen un solo valor.
    conteos_unicos = datos.select([
        pl.col(columna)
        .n_unique()
        .alias(columna)
        for columna in caracteristicas
    ]).row(0, named=True)

    columnas_constantes = [
        columna
        for columna, total_unicos in conteos_unicos.items()
        if total_unicos <= 1
    ]

    if columnas_constantes:
        print(
            "Columnas constantes eliminadas:",
            columnas_constantes
        )

    caracteristicas = [
        columna
        for columna in caracteristicas
        if columna not in columnas_constantes
    ]

    if not caracteristicas:
        raise ValueError(
            "No quedaron características disponibles."
        )

    # Convertir todas las características a Float64.
    datos = datos.with_columns([
        pl.col(columna)
        .cast(pl.Float64, strict=False)
        .fill_null(0)
        .fill_nan(0)
        .alias(columna)
        for columna in caracteristicas
    ])

    X = datos.select(caracteristicas).to_numpy()

    y = (
        datos.get_column(columna_objetivo)
        .to_numpy()
        .ravel()
        .astype(np.int8)
    )

    return X, y, caracteristicas, distribucion


# ==========================================================
# 5. FUNCIÓN PARA CALCULAR MÉTRICAS
# ==========================================================

def calcular_metricas(y_real, y_predicha):
    """
    Calcula Accuracy, precisión, recall, F1 y los cuatro
    valores de la matriz de confusión.
    """

    matriz = confusion_matrix(
        y_real,
        y_predicha,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matriz.ravel()

    return {
        "accuracy": float(
            accuracy_score(y_real, y_predicha)
        ),
        "precision": float(
            precision_score(
                y_real,
                y_predicha,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_real,
                y_predicha,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_real,
                y_predicha,
                zero_division=0
            )
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


# ==========================================================
# 6. FUNCIÓN PARA GUARDAR LA MATRIZ DE CONFUSIÓN
# ==========================================================

def guardar_matriz_confusion(
    y_real,
    y_predicha,
    caso,
    algoritmo,
    version
):
    matriz = confusion_matrix(
        y_real,
        y_predicha,
        labels=[0, 1]
    )

    visualizacion = ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=["Clase 0", "Clase 1"]
    )

    visualizacion.plot(values_format="d")

    plt.title(
        f"{caso}\n{algoritmo} - {version}"
    )

    plt.tight_layout()

    nombre = (
        f"{caso}_{algoritmo}_{version}"
        f"_matriz_confusion.png"
    )

    plt.savefig(
        CARPETA_MATRICES / nombre,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================================
# 7. FUNCIÓN PARA GUARDAR REPORTE DE CLASIFICACIÓN
# ==========================================================

def guardar_reporte_clasificacion(
    y_real,
    y_predicha,
    caso,
    algoritmo,
    version
):
    reporte = classification_report(
        y_real,
        y_predicha,
        labels=[0, 1],
        target_names=["Clase 0", "Clase 1"],
        zero_division=0
    )

    nombre = (
        f"{caso}_{algoritmo}_{version}"
        f"_reporte.txt"
    )

    ruta = CARPETA_REPORTES / nombre

    ruta.write_text(
        reporte,
        encoding="utf-8"
    )


# ==========================================================
# 8. FUNCIÓN PARA CREAR MUESTRA DE OPTIMIZACIÓN
# ==========================================================

def crear_muestra_optimizacion(
    X_entrenamiento,
    y_entrenamiento
):
    """
    Limita la cantidad de filas usadas por la búsqueda
    de hiperparámetros.

    Mantiene la proporción de las clases mediante una
    separación estratificada.
    """

    if len(y_entrenamiento) <= MAX_FILAS_OPTIMIZACION:
        return X_entrenamiento, y_entrenamiento

    X_muestra, _, y_muestra, _ = train_test_split(
        X_entrenamiento,
        y_entrenamiento,
        train_size=MAX_FILAS_OPTIMIZACION,
        stratify=y_entrenamiento,
        random_state=SEMILLA
    )

    return X_muestra, y_muestra


# ==========================================================
# 9. LISTAS PARA GUARDAR RESULTADOS
# ==========================================================

resultados = []
mejores_parametros = []


# ==========================================================
# 10. PROCESAMIENTO DE CADA CASO
# ==========================================================

for nombre_caso, configuracion_caso in casos.items():

    print("\n")
    print("=" * 60)
    print(configuracion_caso["descripcion"])
    print("=" * 60)

    X, y, nombres_columnas, distribucion = cargar_caso(
        configuracion_caso
    )

    # Separación de entrenamiento y prueba.
    X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = (
        train_test_split(
            X,
            y,
            test_size=PORCENTAJE_PRUEBA,
            stratify=y,
            random_state=SEMILLA
        )
    )

    print(
        "Registros de entrenamiento:",
        len(y_entrenamiento)
    )
    print(
        "Registros de prueba:",
        len(y_prueba)
    )
    print(
        "Características utilizadas:",
        len(nombres_columnas)
    )

    # Crear muestra únicamente para optimización.
    X_optimizacion, y_optimizacion = (
        crear_muestra_optimizacion(
            X_entrenamiento,
            y_entrenamiento
        )
    )

    print(
        "Registros usados para buscar parámetros:",
        len(y_optimizacion)
    )

    # ======================================================
    # 11. ENTRENAMIENTO DE LOS TRES ALGORITMOS
    # ======================================================

    for nombre_algoritmo, configuracion_algoritmo in (
        algoritmos.items()
    ):

        print("\n" + "-" * 55)
        print("Algoritmo:", nombre_algoritmo)
        print("-" * 55)

        # --------------------------------------------------
        # 11.1 MODELO INICIAL
        # --------------------------------------------------

        print("Entrenando configuración inicial...")

        modelo_inicial = clone(
            configuracion_algoritmo["modelo"]
        )

        modelo_inicial.fit(
            X_entrenamiento,
            y_entrenamiento
        )

        prediccion_inicial = modelo_inicial.predict(
            X_prueba
        )

        metricas_iniciales = calcular_metricas(
            y_prueba,
            prediccion_inicial
        )

        resultados.append({
            "caso": nombre_caso,
            "descripcion": configuracion_caso[
                "descripcion"
            ],
            "algoritmo": nombre_algoritmo,
            "version": "inicial",
            **metricas_iniciales
        })

        print("Resultados iniciales:")
        print(metricas_iniciales)

        guardar_matriz_confusion(
            y_prueba,
            prediccion_inicial,
            nombre_caso,
            nombre_algoritmo,
            "inicial"
        )

        guardar_reporte_clasificacion(
            y_prueba,
            prediccion_inicial,
            nombre_caso,
            nombre_algoritmo,
            "inicial"
        )

        # --------------------------------------------------
        # 11.2 OPTIMIZACIÓN DEL MODELO
        # --------------------------------------------------

        print("Buscando mejores parámetros...")

        validacion = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=SEMILLA
        )

        busqueda = RandomizedSearchCV(
            estimator=clone(
                configuracion_algoritmo["modelo"]
            ),
            param_distributions=configuracion_algoritmo[
                "parametros"
            ],
            n_iter=configuracion_algoritmo[
                "iteraciones"
            ],
            scoring={
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1"
            },
            refit="f1",
            cv=validacion,
            random_state=SEMILLA,
            n_jobs=1,
            verbose=1,
            return_train_score=False,
            error_score="raise"
        )

        busqueda.fit(
            X_optimizacion,
            y_optimizacion
        )

        print(
            "Mejor F1 en validación cruzada:",
            busqueda.best_score_
        )

        print(
            "Mejores parámetros:",
            busqueda.best_params_
        )

        # Volver a entrenar con todos los datos
        # de entrenamiento.
        modelo_optimizado = clone(
            busqueda.best_estimator_
        )

        # Permitir procesamiento paralelo en el modelo
        # Random Forest final.
        if isinstance(
            modelo_optimizado,
            RandomForestClassifier
        ):
            modelo_optimizado.set_params(
                n_jobs=N_TRABAJOS
            )

        modelo_optimizado.fit(
            X_entrenamiento,
            y_entrenamiento
        )

        prediccion_optimizada = modelo_optimizado.predict(
            X_prueba
        )

        metricas_optimizadas = calcular_metricas(
            y_prueba,
            prediccion_optimizada
        )

        resultados.append({
            "caso": nombre_caso,
            "descripcion": configuracion_caso[
                "descripcion"
            ],
            "algoritmo": nombre_algoritmo,
            "version": "optimizado",
            **metricas_optimizadas
        })

        mejores_parametros.append({
            "caso": nombre_caso,
            "algoritmo": nombre_algoritmo,
            "mejor_f1_validacion": float(
                busqueda.best_score_
            ),
            "parametros": json.dumps(
                busqueda.best_params_,
                ensure_ascii=False
            )
        })

        print("Resultados optimizados:")
        print(metricas_optimizadas)

        guardar_matriz_confusion(
            y_prueba,
            prediccion_optimizada,
            nombre_caso,
            nombre_algoritmo,
            "optimizado"
        )

        guardar_reporte_clasificacion(
            y_prueba,
            prediccion_optimizada,
            nombre_caso,
            nombre_algoritmo,
            "optimizado"
        )

        # Guardar modelo junto con sus columnas.
        archivo_modelo = (
            CARPETA_MODELOS
            / f"{nombre_caso}_{nombre_algoritmo}.joblib"
        )

        joblib.dump(
            {
                "modelo": modelo_optimizado,
                "columnas": nombres_columnas,
                "objetivo": configuracion_caso[
                    "objetivo"
                ],
                "activacion": configuracion_caso[
                    "activacion"
                ],
                "metricas": metricas_optimizadas,
                "parametros": busqueda.best_params_
            },
            archivo_modelo
        )

        print(
            "Modelo guardado en:",
            archivo_modelo
        )


# ==========================================================
# 12. GUARDAR RESULTADOS GENERALES
# ==========================================================

tabla_resultados = pl.DataFrame(resultados)

tabla_resultados.write_csv(
    CARPETA_RESULTADOS / "resultados_modelos.csv"
)

tabla_parametros = pl.DataFrame(mejores_parametros)

tabla_parametros.write_csv(
    CARPETA_RESULTADOS / "mejores_parametros.csv"
)


# ==========================================================
# 13. ELEGIR EL MEJOR ALGORITMO POR CASO
# ==========================================================

resultados_optimizados = tabla_resultados.filter(
    pl.col("version") == "optimizado"
)

mejores_por_caso = []

for nombre_caso in casos:

    resultado_caso = (
        resultados_optimizados
        .filter(pl.col("caso") == nombre_caso)
        .sort(
            [
                "f1",
                "recall",
                "precision",
                "accuracy"
            ],
            descending=[
                True,
                True,
                True,
                True
            ]
        )
        .head(1)
    )

    if resultado_caso.height > 0:
        mejores_por_caso.extend(
            resultado_caso.to_dicts()
        )

tabla_mejores = pl.DataFrame(mejores_por_caso)

tabla_mejores.write_csv(
    CARPETA_RESULTADOS
    / "mejor_algoritmo_por_caso.csv"
)


# ==========================================================
# 14. COMPARACIÓN GLOBAL DE LOS ALGORITMOS
# ==========================================================

comparacion_global = (
    resultados_optimizados
    .group_by("algoritmo")
    .agg([
        pl.col("accuracy")
        .mean()
        .alias("accuracy_promedio"),

        pl.col("precision")
        .mean()
        .alias("precision_promedio"),

        pl.col("recall")
        .mean()
        .alias("recall_promedio"),

        pl.col("f1")
        .mean()
        .alias("f1_promedio")
    ])
    .sort(
        [
            "f1_promedio",
            "recall_promedio",
            "precision_promedio"
        ],
        descending=[
            True,
            True,
            True
        ]
    )
)

comparacion_global.write_csv(
    CARPETA_RESULTADOS
    / "comparacion_global_algoritmos.csv"
)


# ==========================================================
# 15. MOSTRAR CONCLUSIONES AUTOMÁTICAS
# ==========================================================

print("\n")
print("=" * 60)
print("MEJOR ALGORITMO POR CASO")
print("=" * 60)

for fila in tabla_mejores.iter_rows(named=True):
    print(
        f"Caso: {fila['caso']} | "
        f"Algoritmo: {fila['algoritmo']} | "
        f"Accuracy: {fila['accuracy']:.4f} | "
        f"Precisión: {fila['precision']:.4f} | "
        f"Recall: {fila['recall']:.4f} | "
        f"F1: {fila['f1']:.4f}"
    )

print("\n")
print("=" * 60)
print("COMPARACIÓN GLOBAL")
print("=" * 60)

for fila in comparacion_global.iter_rows(named=True):
    print(
        f"Algoritmo: {fila['algoritmo']} | "
        f"Accuracy promedio: "
        f"{fila['accuracy_promedio']:.4f} | "
        f"Precisión promedio: "
        f"{fila['precision_promedio']:.4f} | "
        f"Recall promedio: "
        f"{fila['recall_promedio']:.4f} | "
        f"F1 promedio: "
        f"{fila['f1_promedio']:.4f}"
    )

if comparacion_global.height > 0:
    mejor_global = comparacion_global.row(
        0,
        named=True
    )

    print("\nMejor algoritmo global:")
    print(mejor_global["algoritmo"])
    print(
        "F1 promedio:",
        mejor_global["f1_promedio"]
    )

print("\n")
print("=" * 60)
print("PROCESO FINALIZADO CORRECTAMENTE")
print("=" * 60)
print(
    "Resultados guardados en:",
    CARPETA_RESULTADOS
)

