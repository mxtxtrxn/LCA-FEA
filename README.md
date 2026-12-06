# LCA-FEA

Motor propio de elementos finitos no lineal, en C++17, para simulación biomecánica **sintética** del ligamento cruzado anterior (LCA). No es una herramienta clínica y no usa datos de pacientes: la geometría, la orientación de las fibras de colágeno, los ángulos de inserción y la pretensión se generan de forma procedural con semillas fijas.

Estado actual: **Fase 1 completa** (cinemática y leyes constitutivas de punto material, ver «Formulación constitutiva» abajo). **Fase 2 en curso**: elemento isoparamétrico Hex8 (funciones de forma, Jacobiano, cuadratura de Gauss) implementado y verificado; faltan Tet4, ensamblaje y el solucionador Newton-Raphson. Las fases 3 y 4 y el visor web siguen sin código.

## Objetivo

Implementar desde cero la cinemática, las leyes constitutivas, la cuadratura, el ensamblaje y el solucionador no lineal necesarios para simular el LCA bajo un escenario tipo Lachman o cajón anterior. El objetivo es que cada resultado sea verificable: tangente comprobada por diferencias finitas, *patch test* y comparación contra soluciones analíticas o sintéticas, sin promesas de uso clínico real.

## Alcance previsto por fases

- **Baseline y contrato de datos:** verificar el toolchain offline, decidir el formato CSV/JSON de salida y confirmar que no entren datos reales de salud al repositorio.
- **Fase 1 — punto material:** cinemática de Lagrange total (`F`, `C`, `J`, `I1`, `I4`) y leyes hiperelásticas neo-Hookeanas y HGO con refuerzo exponencial de fibras, con *split* volumétrico/isocórico totalmente desacoplado (ver «Formulación constitutiva» abajo) y verificación de la tangente por diferencias finitas.
- **Fase 2 — elemento y solver:** funciones de forma isoparamétricas Hex8 (listo) y Tet4 (pendiente), cuadratura de Gauss (lista para Hex8), ensamblaje disperso, Newton-Raphson, condiciones de Dirichlet y Neumann, *patch test* y benchmarks de tracción uniaxial y corte simple — todo lo demás pendiente.
- **Fase 3 — ligamento sintético:** malla procedural del LCA, campo sintético de fibras y escenario de desplazamiento tipo Lachman.
- **Fase 4 — reporte y reproducibilidad:** salida CSV/JSON y visor web estático con historial de convergencia, curvas, malla y procedencia de cada dato.
- **Cierre:** robustez, documentación y capturas.

## Arquitectura modular prevista

La implementación se hará módulo por módulo, sin generar todo el proyecto de una vez:

- `src/linalg.hpp` — vectores, matrices y operaciones tensoriales de tamaño fijo.
- `src/kinematics.hpp` — tensores `F`, `C`, invariantes y operaciones tensoriales.
- `src/constitutive.hpp` — energía `Psi`, esfuerzo `S`, tangente `C` y esfuerzo de Cauchy.
- `src/elements.hpp` — funciones de forma, jacobianos y puntos de Gauss.
- `src/assembler.hpp` — ensamblaje de `K_T` y `f_int`.
- `src/solver.hpp` — Newton-Raphson incremental y condiciones de frontera.
- `tests/test_unit_cube.cpp` — validación física y convergencia.
- `dashboard/` — visor web estático o servido con la librería estándar de Python.

Ya existen `src/linalg.hpp`, `src/kinematics.hpp`, `src/constitutive.hpp` (Fase 1) y `src/elements.hpp` (Fase 2, solo Hex8 por ahora); el resto de las rutas de arriba son una guía de diseño para los pasos siguientes y **todavía no existen como archivos**.

## Formulación constitutiva (Fase 1)

`src/kinematics.hpp` y `src/constitutive.hpp` implementan un *split* multiplicativo de Flory, `F = J^(1/3) F_bar`, con parte isocórica `C_bar = J^(-2/3) C` e invariantes desacoplados:

- `I1_bar = J^(-2/3) I1`
- `I4_bar = J^(-2/3) I4`

La energía se separa en una parte puramente volumétrica y una puramente isocórica, `Psi(C) = Psi_vol(J) + Psi_bar(I1_bar, I4_bar)`, con:

- `Psi_vol(J) = (K/2)(J-1)^2` — penalización de (casi) incompresibilidad, función solo de `J`.
- `Psi_bar = (mu/2)(I1_bar - 3) + (k1/2k2)[exp(k2·<I4_bar - 1>^2) - 1]` — matriz neo-Hookeana más fibra exponencial tipo HGO, con el paréntesis de Macaulay `<I4_bar - 1>` evaluado sobre el **estiramiento isocórico** de la fibra (no el estiramiento bruto `I4`), como es práctica estándar en HGO/GOH: las fibras cargan tensión según su estiramiento libre de dilatación volumétrica.

Este desacople evita que la penalización volumétrica contamine la respuesta isocórica (y viceversa) — justo el efecto que había que resolver antes de construir elementos y ensamblaje en la Fase 2, para reducir el riesgo de *locking* volumétrico. El esfuerzo `S` y la tangente material de 4º orden `C` se derivan analíticamente con la regla de la cadena a través de `C_bar(C)` y el operador desviador lagrangiano `DEV[X] = X - (1/3)(X:C) C^-1`; la derivación completa (y su verificación cruzada) está documentada como comentario en `src/constitutive.hpp`. La tangente se validó por diferencias finitas centradas sobre varios `F` sintéticos (incluida una fibra en dirección oblicua), con **25 casos y 963 aserciones en verde** (`ctest --test-dir build --output-on-failure`).

Nota conocida: el paréntesis de Macaulay hace que `Psi_bar` sea C¹ pero no C² exactamente en `I4_bar = 1` (el estado de referencia, donde toda fibra está en su longitud natural): el esfuerzo es continuo ahí, pero la tangente tiene un salto acotado de tamaño `4*k1`. Es una propiedad esperada del modelo — documentada y probada explícitamente en `tests/test_material_point.cpp` — no un defecto de la implementación.

## Stack

- C++17, CMake 3.16+ y CTest.
- Álgebra lineal de tamaño fijo propia en `src/linalg.hpp`; no hay dependencias matemáticas externas.
- doctest 2.4.11 (MIT) vendorizado en `external/doctest/`, para pruebas sin red.
- Python 3 de la librería estándar para el servidor local del visor (fase 4, aún sin código).
- HTML, CSS y JavaScript plano, sin CDN, frameworks ni base de datos (fase 4, aún sin código).
- Quedan fuera de alcance FEBio, Abaqus, Ansys, FEniCS, GPU, CUDA, JAX, PyTorch, MeshGraphNet, PINN, Docker y ParaView.
- No se incluye aprendizaje automático ni modelos entrenados: el proyecto es mecánica computacional y verificación numérica de principio a fin.

## Datos, unidades y límites

- Unidades consistentes: mm, N y MPa.
- Solo datos analíticos o sintéticos con semillas fijas.
- No se usarán imágenes clínicas, geometrías de pacientes, historiales médicos ni datos personales.
- No se incluirán credenciales, tokens ni contraseñas en el repositorio.
- El proyecto no requiere red, GPU ni contenedores.

## Compilación y pruebas

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

CMake no descarga nada: la única dependencia externa es el header de doctest, ya vendorizado.

## Licencia

MIT. Ver `LICENSE`. La dependencia vendorizada conserva su propia licencia y se detalla en `THIRD_PARTY_NOTICES.md`.
