---
name: pr-creation
description: Pull Request creation workflow for preparing, validating, describing, and opening PRs with GitHub/GitNexus context. Use when the user asks to create a PR, open a PR from completed work, or proceed after an issue is ready for PR creation.
allowed-tools: Read, Grep, Glob, Bash
model: sonnet
---

# Flujo de creación de PRs

A continuación se describe cómo realizar la creación de un PR.

## Pasos y acciones a seguir

### Paso 1: Evaluar el cambio
Antes de crear un PR, se debe evaluar si el cambio está listo para ser enviado. Esto incluye linters, formatters y tests unitarios y de integración, además de verificar que la rama desde donde se va a crear el PR se encuentra actualizada con la rama de `development`, y que el PR se hará hacia solo hacia la rama `development`. Puedes usar el comando `git diff development...HEAD` para ver todos los cambios en esta rama.

### Paso 2: Crear el PR
Se debe crear un PR en el repositorio donde se encuentra el código modificado. El PR debe de crearse hacia la rama de `development`, y debe de crearse la descripción de este basado en la habilidad `pr-description`.

### Paso 3: Hacer Review del PR
Se debe revisar el PR para asegurarse de que no haya errores. Aquí se incluye también la tarea de:

1. Revisar los issues que están asociados al PR. Analiza todos los issues y evalúa impacto.
2. En todos aquellos issues que el PR toque o solucione, se debe agregar en ese issue correspondiente un comentario indicando lo que el PR soluciona o impacta.

### Paso 4: Espera de revisión.
Una vez se actualicen los issues correspondientes, es hora de esperar confirmación del usuario para que él procesa con la revisión el PR y su posterior merging.
