from pathlib import Path
from pymongo import MongoClient
import polars as pl

# ==========================================================
# 1. CONFIGURACIÓN GENERAL
# ==========================================================

MONGO_URI = "mongodb://localhost:27017/"
BASE_DATOS = "covid19_michoacan"
COLECCION = "covid19"

CARPETA_SALIDA = Path("datos_preparados_michoacan")
CARPETA_SALIDA.mkdir(exist_ok=True)

print("======================================")
print("PREPARACIÓN DE DATOS COVID-19 MICHOACÁN")
print("======================================")


# ==========================================================
# 2. CONEXIÓN A MONGODB
# ==========================================================

print("\nConectando a MongoDB...")

cliente = MongoClient(MONGO_URI)
db = cliente[BASE_DATOS]
coleccion = db[COLECCION]

total_documentos = coleccion.count_documents({})

print("Base de datos:", BASE_DATOS)
print("Colección:", COLECCION)
print("Documentos encontrados:", total_documentos)

if total_documentos == 0:
    raise ValueError("La colección está vacía. Verifica la importación en MongoDB.")


# ==========================================================
# 3. CARGA DE DATOS DESDE MONGODB
# ==========================================================

print("\nCargando documentos desde MongoDB...")

documentos = list(coleccion.find({}, {"_id": 0}))

df = pl.from_dicts(documentos, infer_schema_length=None)

df = df.rename({col: col.strip() for col in df.columns})

print("Registros cargados:", df.height)
print("Columnas cargadas:", len(df.columns))
print(df.columns)


# ==========================================================
# 4. ASEGURAR COLUMNAS NECESARIAS
# ==========================================================

columnas_necesarias = [
    "id",
    "origen",
    "sector",
    "entidad_um",
    "sexo",
    "entidad_nacimiento",
    "entidad_residencia",
    "municipio_residencia",
    "tipo_paciente",
    "fecha_ingreso",
    "fecha_sintomas",
    "fecha_defuncion",
    "intubado",
    "neumonia",
    "edad",
    "nacionalidad",
    "embarazo",
    "habla_lengua_indigena",
    "indigena",
    "diabetes",
    "epoc",
    "asma",
    "inmunosupresion",
    "hipertension",
    "otras_comorbilidades",
    "cardiovascular",
    "obesidad",
    "renal_cronica",
    "tabaquismo",
    "otro_caso",
    "toma_muestra_lab",
    "resultado_lab",
    "toma_muestra_antigeno",
    "resultado_antigeno",
    "clasificacion_final",
    "migrante",
    "pais_nacionalidad",
    "pais_origen",
    "uci",
    "resultado_pcr",
    "resultado_pcr_coinfeccion",
    "clasificacion_final_covid",
    "clasificacion_final_flu",
    "fallecio",
    "diasSintomas",
    "diasAtencion",
    "diasEnfermo"
]

for columna in columnas_necesarias:
    if columna not in df.columns:
        df = df.with_columns(pl.lit(None).alias(columna))
        print(f"ADVERTENCIA: No existe la columna {columna}. Se creó vacía.")

print("\nColumnas listas para procesar.")


# ==========================================================
# 5. FUNCIONES DE CONVERSIÓN
# ==========================================================

def texto(columna):
    """
    Convierte una columna a texto, quita espacios
    y pasa el valor a mayúsculas.
    """
    return (
        pl.col(columna)
        .cast(pl.Utf8, strict=False)
        .str.strip_chars()
        .str.to_uppercase()
    )


def binaria_si_no(columna):
    """
    Variable binaria:
    SI = 1
    Todo lo demás = 0

    La validez del dato se controla con su columna Act.
    """
    return (
        pl.when(texto(columna).is_in(["SI", "1"]))
        .then(1)
        .otherwise(0)
        .cast(pl.Int8)
    )


def activacion_si_no(columna):
    """
    Variable de activación:
    SI y NO son datos válidos.

    NO APLICA, SE IGNORA, NO ESPECIFICADO,
    97, 98, 99 y vacíos se desactivan.
    """
    return (
        pl.when(texto(columna).is_in(["SI", "NO", "1", "2"]))
        .then(1)
        .otherwise(0)
        .cast(pl.Int8)
    )


# ==========================================================
# 6. DIAGNÓSTICO DE VALORES ORIGINALES
# ==========================================================

print("\nGenerando diagnóstico de valores originales...")

columnas_diagnostico = [
    "sexo",
    "tipo_paciente",
    "intubado",
    "neumonia",
    "diabetes",
    "epoc",
    "asma",
    "inmunosupresion",
    "hipertension",
    "otras_comorbilidades",
    "cardiovascular",
    "obesidad",
    "renal_cronica",
    "tabaquismo",
    "uci",
    "fallecio"
]

diagnosticos = []

for columna in columnas_diagnostico:
    if columna in df.columns:
        conteo = (
            df.group_by(columna)
            .agg(pl.len().alias("total"))
            .rename({columna: "valor"})
            .with_columns([
                pl.lit(columna).alias("campo"),
                pl.col("valor").cast(pl.Utf8, strict=False)
            ])
            .select(["campo", "valor", "total"])
            .sort("total", descending=True)
        )
        diagnosticos.append(conteo)

if diagnosticos:
    diagnostico_general = pl.concat(diagnosticos, how="vertical")
    diagnostico_general.write_csv(
        CARPETA_SALIDA / "diagnostico_valores_originales.csv"
    )
    print("Diagnóstico guardado en: datos_preparados_michoacan/diagnostico_valores_originales.csv")


# ==========================================================
# 7. CONVERTIR VARIABLES A BINARIO Y CREAR ACTIVACIONES
# ==========================================================

print("\nCreando variables binarias y variables de activación...")

variables_si_no = {
    "intubado": "ActIntubado",
    "neumonia": "ActNeumonia",
    "embarazo": "ActEmbarazo",
    "habla_lengua_indigena": "ActHablaLenguaIndigena",
    "indigena": "ActIndigena",
    "diabetes": "ActDiabetes",
    "epoc": "ActEpoc",
    "asma": "ActAsma",
    "inmunosupresion": "ActInmunosupresion",
    "hipertension": "ActHipertension",
    "otras_comorbilidades": "ActOtrasComorbilidades",
    "cardiovascular": "ActCardiovascular",
    "obesidad": "ActObesidad",
    "renal_cronica": "ActRenalCronica",
    "tabaquismo": "ActTabaquismo",
    "otro_caso": "ActOtroCaso",
    "toma_muestra_lab": "ActTomaMuestraLab",
    "toma_muestra_antigeno": "ActTomaMuestraAntigeno",
    "migrante": "ActMigrante",
    "uci": "ActUci",
    "fallecio": "ActFallecio"
}

expresiones_binarias = []

for columna, columna_activacion in variables_si_no.items():
    expresiones_binarias.append(
        binaria_si_no(columna).alias(f"{columna}_binaria")
    )
    expresiones_binarias.append(
        activacion_si_no(columna).alias(columna_activacion)
    )

df = df.with_columns(expresiones_binarias)


# ==========================================================
# 8. CONVERTIR SEXO A BINARIO
# ==========================================================

print("Convirtiendo sexo a binario...")

df = df.with_columns([
    pl.when(texto("sexo").is_in(["HOMBRE", "2"]))
    .then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("sexo_hombre"),

    pl.when(texto("sexo").is_in(["MUJER", "HOMBRE", "1", "2"]))
    .then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("ActSexo")
])


# ==========================================================
# 9. CONVERTIR TIPO DE PACIENTE A BINARIO
# ==========================================================

print("Convirtiendo tipo de paciente a binario...")

df = df.with_columns([
    pl.when(texto("tipo_paciente").is_in(["HOSPITALIZADO", "2"]))
    .then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("hospitalizado_binario"),

    pl.when(texto("tipo_paciente").is_in(["AMBULATORIO", "HOSPITALIZADO", "1", "2"]))
    .then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("ActTipoPaciente")
])


# ==========================================================
# 10. ESCALAR VARIABLE EDAD
# ==========================================================

print("Procesando y escalando edad...")

df = df.with_columns(
    pl.col("edad").cast(pl.Float64, strict=False).alias("edad_num")
)

df = df.with_columns([
    pl.when((pl.col("edad_num") >= 0) & (pl.col("edad_num") <= 120))
    .then(pl.col("edad_num"))
    .otherwise(None)
    .alias("edad_limpia"),

    pl.when((pl.col("edad_num") >= 0) & (pl.col("edad_num") <= 120))
    .then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("ActEdad")
])

mediana_edad = df.select(pl.col("edad_limpia").median()).item()

if mediana_edad is None:
    mediana_edad = 0

df = df.with_columns([
    pl.col("edad_limpia")
    .fill_null(mediana_edad)
    .alias("edad_limpia"),

    (pl.col("edad_limpia").fill_null(mediana_edad) / 120)
    .clip(0, 1)
    .alias("edad_escalada")
])

print("Mediana de edad utilizada:", mediana_edad)


# ==========================================================
# 11. CREAR COLUMNAS PARA INTERPRETAR FECHAS
# ==========================================================

print("Procesando fechas...")


def convertir_fecha(columna):
    """
    Convierte fechas con el formato:
    2020-07-15T00:00:00.000Z

    Se elimina la letra Z porque para este análisis
    solo se necesita la fecha y no la zona horaria.
    """

    fecha_texto = (
        pl.col(columna)
        .cast(pl.Utf8, strict=False)
        .str.strip_chars()
        .str.replace(r"Z$", "")
    )

    return pl.coalesce([
        # Formato con milisegundos
        fecha_texto.str.strptime(
            pl.Datetime,
            format="%Y-%m-%dT%H:%M:%S%.3f",
            strict=False
        ),

        # Formato sin milisegundos
        fecha_texto.str.strptime(
            pl.Datetime,
            format="%Y-%m-%dT%H:%M:%S",
            strict=False
        ),

        # Formato de fecha simple
        fecha_texto.str.strptime(
            pl.Date,
            format="%Y-%m-%d",
            strict=False
        ).cast(pl.Datetime)
    ])


df = df.with_columns([
    convertir_fecha("fecha_ingreso")
    .alias("fecha_ingreso_dt"),

    convertir_fecha("fecha_sintomas")
    .alias("fecha_sintomas_dt"),

    convertir_fecha("fecha_defuncion")
    .alias("fecha_defuncion_dt")
])

df = df.with_columns([
    pl.when(pl.col("fecha_defuncion_dt").is_not_null())
    .then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("tiene_fecha_defuncion"),

    pl.when(pl.col("fecha_defuncion_dt").is_not_null())
    .then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("ActFechaDefuncion")
])

df = df.with_columns(
    (pl.col("fecha_ingreso_dt") - pl.col("fecha_sintomas_dt"))
    .dt.total_days()
    .alias("dias_sintomas_ingreso_raw")
)

df = df.with_columns([
    pl.when(
        (pl.col("dias_sintomas_ingreso_raw").is_not_null()) &
        (pl.col("dias_sintomas_ingreso_raw") >= 0)
    )
    .then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("ActDiasSintomasIngreso"),

    pl.when(pl.col("dias_sintomas_ingreso_raw") >= 0)
    .then(pl.col("dias_sintomas_ingreso_raw"))
    .otherwise(None)
    .alias("dias_sintomas_ingreso")
])

mediana_dias = df.select(pl.col("dias_sintomas_ingreso").median()).item()

if mediana_dias is None:
    mediana_dias = 0

df = df.with_columns(
    pl.col("dias_sintomas_ingreso")
    .fill_null(mediana_dias)
    .alias("dias_sintomas_ingreso")
)

df = df.with_columns([
    pl.when(pl.col("fecha_ingreso_dt").is_not_null())
    .then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("ActFechaIngreso"),

    pl.col("fecha_ingreso_dt")
    .dt.year()
    .fill_null(0)
    .cast(pl.Int32)
    .alias("anio_ingreso"),

    pl.col("fecha_ingreso_dt")
    .dt.month()
    .fill_null(0)
    .cast(pl.Int8)
    .alias("mes_ingreso")
])

print("Mediana de días entre síntomas e ingreso utilizada:", mediana_dias)


# ==========================================================
# 12. CREAR VARIABLES CON SUMAS
# ==========================================================

print("Creando variables por suma...")

columnas_comorbilidades = [
    "diabetes_binaria",
    "epoc_binaria",
    "asma_binaria",
    "inmunosupresion_binaria",
    "hipertension_binaria",
    "otras_comorbilidades_binaria",
    "cardiovascular_binaria",
    "obesidad_binaria",
    "renal_cronica_binaria",
    "tabaquismo_binaria"
]

columnas_activacion_comorbilidades = [
    "ActDiabetes",
    "ActEpoc",
    "ActAsma",
    "ActInmunosupresion",
    "ActHipertension",
    "ActOtrasComorbilidades",
    "ActCardiovascular",
    "ActObesidad",
    "ActRenalCronica",
    "ActTabaquismo"
]

df = df.with_columns([
    pl.sum_horizontal([pl.col(c) for c in columnas_comorbilidades])
    .alias("total_comorbilidades"),

    pl.sum_horizontal([pl.col(c) for c in columnas_activacion_comorbilidades])
    .alias("total_comorbilidades_activas")
])

df = df.with_columns(
    (pl.col("total_comorbilidades_activas") / len(columnas_activacion_comorbilidades))
    .alias("porcentaje_comorbilidades_validas")
)

df = df.with_columns([
    pl.sum_horizontal([
        pl.col("epoc_binaria"),
        pl.col("asma_binaria"),
        pl.col("tabaquismo_binaria")
    ]).alias("total_factores_respiratorios"),

    pl.sum_horizontal([
        pl.col("ActEpoc"),
        pl.col("ActAsma"),
        pl.col("ActTabaquismo")
    ]).alias("total_factores_respiratorios_activos")
])


# ==========================================================
# 13. CREAR VARIABLES OBJETIVO DE LOS 3 CASOS
# ==========================================================

print("Creando variables objetivo de los casos de estudio...")

df = df.with_columns([
    # Caso 1: UCI
    pl.col("uci_binaria").alias("objetivo_uci"),
    pl.col("ActUci").alias("ActObjetivoUci"),

    # Caso 2: Intubación
    pl.col("intubado_binaria").alias("objetivo_intubado"),
    pl.col("ActIntubado").alias("ActObjetivoIntubado"),

    # Caso 3: Alto riesgo por comorbilidades
    pl.when(pl.col("total_comorbilidades") >= 2)
    .then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("objetivo_alto_riesgo"),

    pl.when(pl.col("total_comorbilidades_activas") == len(columnas_activacion_comorbilidades))
    .then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("ActObjetivoAltoRiesgo")
])


# ==========================================================
# 14. SELECCIÓN DE VARIABLES PARA LOS ARCHIVOS FINALES
# ==========================================================

print("Preparando columnas para los archivos finales...")

columnas_numericas_base = [
    "sexo_hombre",
    "ActSexo",
    "edad_escalada",
    "ActEdad",
    "hospitalizado_binario",
    "ActTipoPaciente",
    "dias_sintomas_ingreso",
    "ActDiasSintomasIngreso",
    "anio_ingreso",
    "mes_ingreso",
    "ActFechaIngreso",
    "total_comorbilidades",
    "total_comorbilidades_activas",
    "porcentaje_comorbilidades_validas",
    "total_factores_respiratorios",
    "total_factores_respiratorios_activos",

    "diabetes_binaria",
    "ActDiabetes",
    "epoc_binaria",
    "ActEpoc",
    "asma_binaria",
    "ActAsma",
    "inmunosupresion_binaria",
    "ActInmunosupresion",
    "hipertension_binaria",
    "ActHipertension",
    "otras_comorbilidades_binaria",
    "ActOtrasComorbilidades",
    "cardiovascular_binaria",
    "ActCardiovascular",
    "obesidad_binaria",
    "ActObesidad",
    "renal_cronica_binaria",
    "ActRenalCronica",
    "tabaquismo_binaria",
    "ActTabaquismo",
    "neumonia_binaria",
    "ActNeumonia"
]

columnas_categoricas_base = [
    "origen",
    "sector",
    "nacionalidad",
    "resultado_lab",
    "resultado_antigeno",
    "clasificacion_final"
]

columnas_numericas_caso3 = [
    "sexo_hombre",
    "ActSexo",
    "edad_escalada",
    "ActEdad",
    "hospitalizado_binario",
    "ActTipoPaciente",
    "dias_sintomas_ingreso",
    "ActDiasSintomasIngreso",
    "anio_ingreso",
    "mes_ingreso",
    "ActFechaIngreso"
]


# ==========================================================
# 15. FUNCIÓN PARA GUARDAR ARCHIVOS
# ==========================================================

def guardar_archivo(nombre, columnas_numericas, columnas_categoricas, columna_objetivo, columna_activacion):
    print("\nGenerando archivo:", nombre)

    columnas_usar = []

    for columna in columnas_numericas + columnas_categoricas + [columna_objetivo, columna_activacion]:
        if columna in df.columns:
            columnas_usar.append(columna)

    datos = df.select(columnas_usar)

    categoricas_existentes = [
        c for c in columnas_categoricas
        if c in datos.columns
    ]

    if categoricas_existentes:
        datos = datos.to_dummies(columns=categoricas_existentes)

    datos = datos.with_columns([
        pl.col(c).cast(pl.Float64, strict=False).fill_null(0).alias(c)
        for c in datos.columns
    ])

    ruta_csv = CARPETA_SALIDA / f"{nombre}.csv"
    ruta_parquet = CARPETA_SALIDA / f"{nombre}.parquet"

    datos.write_csv(ruta_csv)
    datos.write_parquet(ruta_parquet)

    activos = datos.filter(pl.col(columna_activacion) == 1)

    print("Registros totales conservados:", datos.height)
    print("Registros activos para entrenamiento:", activos.height)

    if activos.height > 0:
        distribucion = (
            activos.group_by(columna_objetivo)
            .agg(pl.len().alias("total"))
            .sort(columna_objetivo)
        )
        print("Distribución de la variable objetivo en registros activos:")
        print(distribucion)
    else:
        print("ADVERTENCIA: No hay registros activos para esta variable objetivo.")

    print("CSV guardado en:", ruta_csv)
    print("Parquet guardado en:", ruta_parquet)


# ==========================================================
# 16. GUARDAR ARCHIVOS DE LOS 3 CASOS
# ==========================================================

guardar_archivo(
    nombre="caso1_uci_preparado",
    columnas_numericas=columnas_numericas_base,
    columnas_categoricas=columnas_categoricas_base,
    columna_objetivo="objetivo_uci",
    columna_activacion="ActObjetivoUci"
)

guardar_archivo(
    nombre="caso2_intubacion_preparado",
    columnas_numericas=columnas_numericas_base,
    columnas_categoricas=columnas_categoricas_base,
    columna_objetivo="objetivo_intubado",
    columna_activacion="ActObjetivoIntubado"
)

guardar_archivo(
    nombre="caso3_alto_riesgo_preparado",
    columnas_numericas=columnas_numericas_caso3,
    columnas_categoricas=columnas_categoricas_base,
    columna_objetivo="objetivo_alto_riesgo",
    columna_activacion="ActObjetivoAltoRiesgo"
)


# ==========================================================
# 17. GUARDAR BASE GENERAL PREPARADA
# ==========================================================

print("\nGuardando base general preparada...")

ruta_general_csv = CARPETA_SALIDA / "base_michoacan_preparada_general.csv"
ruta_general_parquet = CARPETA_SALIDA / "base_michoacan_preparada_general.parquet"

df.write_csv(ruta_general_csv)
df.write_parquet(ruta_general_parquet)

print("Base general CSV:", ruta_general_csv)
print("Base general Parquet:", ruta_general_parquet)

print("\n======================================")
print("PREPARACIÓN FINALIZADA CORRECTAMENTE")
print("======================================")