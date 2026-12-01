# DMD estándar como línea base para señales de vibración de rodamientos (CWRU)

Proyecto de **Metodología de la Investigación** – Universidad Distrital Francisco José de Caldas.
Autores: Jaider, Dilan y Yaxel.

**Pregunta de investigación.** ¿Cómo permiten los patrones dinámicos extraídos con la Descomposición Modal Dinámica (DMD) diferenciar el estado normal de los distintos tipos de falla de un rodamiento?

**Objetivo.** Aplicar DMD estándar a señales de vibración del CWRU Bearing Data Center (normal, falla en pista interna, en bola y en pista externa) para establecer una línea base reproducible.

- Video: _pegar aquí el enlace_
- Notebook en Colab: [Abrir en Colab](https://colab.research.google.com/github/JaiderSantiago/Proyecto-rodamientos-con-dmd/blob/main/DMD_CWRU_Resultados.ipynb) · [Repositorio](https://github.com/JaiderSantiago/Proyecto-rodamientos-con-dmd)

## Qué hace el notebook

1. Carga 16 grabaciones del CWRU (4 condiciones × 4 cargas del motor, sensor del lado del motor, fallas de 0.007") y las lleva a 12 kHz.
2. Corta cada señal en ventanas de 4096 muestras (389 ventanas) y resta la media de cada una.
3. Construye una matriz de Hankel (300 × 3797 por ventana) y aplica DMD exacto con rango r = 30. Incluye una prueba con una señal sintética que verifica la implementación.
4. Compara contra líneas base: persistencia, autorregresivo AR(30) y FFT.
5. Barre el rango r (5 a 200), hace análisis de envolvente de las frecuencias características de falla y clasifica con validación dejando una carga fuera.

## Resultados principales

| Condición | Error DMD (r=30) | Error AR(30) | Error persistencia |
| --- | --- | --- | --- |
| Normal | 0.64 ± 0.07 | 0.58 ± 0.06 | 1.27 ± 0.11 |
| Pista interna | 0.75 ± 0.06 | 0.36 ± 0.03 | 1.35 ± 0.02 |
| Bola | 0.71 ± 0.05 | 0.24 ± 0.01 | 1.44 ± 0.02 |
| Pista externa | 0.67 ± 0.04 | 0.23 ± 0.01 | 1.50 ± 0.00 |

- Normal contra falla: 100 % de exactitud (validación dejando una carga fuera), igual que la FFT.
- Cuatro clases: 87 ± 12 % con modos DMD frente a 100 % con FFT.
- Subir r reduce el error de predicción (0.69 con r = 30; 0.35 con r = 200), pero el de reconstrucción se estanca cerca de 0.83 desde r ≈ 50.

## Prueba de concepto (ponencia)

La carpeta `prueba_de_concepto/` contiene el script y los resultados usados en las diapositivas de la ponencia (4 archivos, carga de 0 HP, r = 30). Sus cifras de error de predicción no coinciden con las de este notebook porque aquel script medía la predicción de la columna completa con los mismos datos del ajuste; el notebook mide la muestra siguiente en datos no usados para ajustar y usa 16 grabaciones. Los resultados válidos para la entrega son los del notebook.

## Estructura del repositorio

```
.
├── DMD_CWRU_Resultados.ipynb   # notebook principal (con salidas guardadas)
├── data/                       # archivos .mat del CWRU
│   ├── 97.mat 98.mat 99.mat 100.mat       # normal
│   ├── 105.mat ... 108.mat                # pista interna
│   ├── 118.mat ... 121.mat                # bola
│   └── 130.mat ... 133.mat                # pista externa
├── figs/                       # figuras y tablas generadas por el notebook
├── prueba_de_concepto/         # código y resultados de la ponencia (versión anterior)
├── requirements.txt
└── README.md
```

## Cómo ejecutarlo

**Local (Jupyter o VS Code)**

```bash
pip install -r requirements.txt
jupyter notebook DMD_CWRU_Resultados.ipynb
```

Ejecutar todas las celdas de arriba hacia abajo (unos 3 minutos). Las figuras y tablas se guardan en la carpeta `figs/`.

**Colab**: abrir el enlace de arriba; si la carpeta `data/` no está, la primera celda pide subir los 16 archivos `.mat`.

Los nombres de los archivos deben ser exactamente `97.mat`, `105.mat`, etc.

## Datos

[Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter). Sensor del lado del motor (Drive End), aceleración en g. Las grabaciones de falla están a 12 kHz; las normales (97–100) parecen corresponder a la versión de 48 kHz (por su longitud) y se diezman por 4 hasta 12 kHz. El archivo `99.mat` contiene también la grabación 98; el código selecciona cada señal por su número.

## Reproducibilidad

Semilla fija (`np.random.seed(0)`); DMD y la regresión logística son deterministas. El notebook imprime las versiones de Python y de las librerías al final.

## Limitaciones

Solo 16 grabaciones, un único diámetro de falla, ventanas de una misma grabación muy parecidas entre sí (la desviación estándar no es un intervalo de confianza) y resolución en frecuencia de unos 40 Hz con 300 retardos.

## Referencias

P. J. Schmid, "Dynamic mode decomposition of numerical and experimental data," *J. Fluid Mech.*, vol. 656, pp. 5–28, 2010. · W. A. Smith y R. B. Randall, *Mech. Syst. Signal Process.*, vols. 64–65, pp. 100–131, 2015.
