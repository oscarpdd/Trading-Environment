---
name: fastapi-standards
description: Engineering standards for Zoila Admin FastAPI backends, including Clean Architecture, DDD, Pydantic contracts, async patterns, and financial/tax workflow integrity. Use when designing, reviewing, or refactoring backend modules, especially dte-service or other high-integrity ERP APIs.
---

## Usa esta skill cuando

- Diseñes o refactorices módulos del backend de Zoila Admin (especialmente `dte-service`).
- Necesites asegurar la integridad arquitectónica en flujos financieros, contables o tributarios.
- Reviertas PRs de backend para verificar cumplimiento de estándares de calidad.
- Planifiques la migración de código legado a Clean Architecture o patrones asíncronos.
- Necesites definir contratos de API robustos usando Pydantic V2.

## No uses esta skill cuando

- Estés trabajando exclusivamente en el frontend (React/Next.js/Shadcn UI).
- Realices scripts rápidos de automatización de una sola ejecución fuera del stack de la API.
- Gestiones infraestructura pura (Terraform/IaC) sin lógica de aplicación.

## Instrucciones

1. **Análisis de Capas (Layering)**: Antes de escribir la primera línea de código, identifica la ubicación lógica del cambio:
   - ¿Es una regla de negocio universal? → **Domain Layer**.
   - ¿Es un flujo de pasos para un proceso? → **Application Layer**.
   - ¿Es un detalle de cómo guardamos o consultamos datos? → **Infrastructure Layer**.
2. **Inyección de Dependencias (DI)**: No instancies clases globalmente. Usa el sistema de `Depends()` de FastAPI en los Routers y Constructor Injection en las clases de Uso.
3. **Validación en la Frontera**: Define siempre `response_model` en los decoradores de ruta. Usa tipos de Pydantic V2 con validación estricta para toda entrada de datos.
4. **Manejo de Errores Desacoplado**: Lanza excepciones de dominio (`DomainException`) en las capas internas. Los `ExceptionHandlers` de FastAPI deben capturar estas excepciones y traducirlas a `HTTPException` en la capa de API.
5. **Asincronismo Total**: Asegura que todas las llamadas de I/O (DB, APIs externas como SII, Storage) usen `await`. Nunca bloquees el event loop.

## Propósito

Establecer un marco de trabajo de grado empresarial para el ERP Zoila Admin, garantizando que la lógica de negocio financiera esté protegida de cambios tecnológicos, sea 100% testeable y cumpla con los estándares de seguridad y rendimiento de un sistema de misión crítica.

## Capacidades

### 1. Clean Architecture & DDD (Estructura de Directorios)
Separación estricta para evitar el "Big Ball of Mud":
- **Domain Layer (`app/domain/`)**:
  - **Entities**: Objetos con identidad (ej. `Invoice`, `User`).
  - **Value Objects**: Definidos por sus atributos (ej. `Money`, `TaxRate`, `RUT`).
  - **Domain Services**: Lógica que involucra múltiples entidades.
  - **Abstract Repositories**: Interfaces (ABC) que definen el contrato de datos.
  - **Regla**: **Cero dependencias** de frameworks (SQLAlchemy, FastAPI, Firebase).
- **Application Layer (`app/application/`)**:
  - **Use Cases / Interactors**: Un archivo por acción (ej. `EmitDTEUseCase.py`).
  - **Application Services**: Orquestadores de flujo.
  - **Unit of Work (UoW)**: Patrón para asegurar transacciones atómicas entre múltiples repositorios.
- **Infrastructure Layer (`app/infrastructure/`)**:
  - **Persistence**: Implementaciones de Repositorios (SQLAlchemy, Firestore).
  - **External Clients**: Adaptadores para SII (SOAP), Pub/Sub, Secret Manager.
  - **Mappers**: Convertidores entre modelos de persistencia y entidades de dominio.
- **Interface Layer / API (`app/api/`)**:
  - **Routers**: Definición de rutas y dependencias.
  - **Schemas (DTOs)**: Modelos Pydantic V2 para validación E/S.
  - **Dependencies**: Fábricas (`dependencies.py`) que inyectan los Use Cases.

### 2. Inyección de Dependencias Avanzada
- **ABC / Interfaces**: Inyectar la interfaz del repositorio, no la implementación concreta. Esto permite el "Total Mocking".
- **Annotated Dependencies**: Usar `Annotated[Service, Depends(get_service)]` para mayor legibilidad y soporte de herramientas.

### 3. Pydantic V2 & Validación de Frontera
- **Strict Mode**: `strict=True` para prevenir conversiones de tipos silenciosas (ej. string a int).
- **Computed Fields**: Uso de `@computed_field` para lógica de presentación derivada sin ensuciar el modelo de datos.
- **Serialization Config**: Uso de `model_config` con `alias_generator` para interoperabilidad (ej. CamelCase para el SII).

### 4. Seguridad y Autorización ERP
- **OAuth2 Scopes**: Definición granular de permisos:
  - `dte:view`: Solo lectura.
  - `dte:sign`: Firma digital de documentos (permiso crítico).
  - `accounting:write`: Modificación de libros contables.
- **Role-Based Access (RBAC)**: Integración de los roles de Firebase (`owner`, `accountant`) con los Scopes de FastAPI.

### 5. Estándares de Respuesta y Errores
- **Formato de Error Estándar**:
  ```json
  {
    "error": {
      "code": "DOMAIN_RESTRICTION_ERROR",
      "message": "Descripción amigable para el usuario.",
      "request_id": "uuid-v4",
      "details": { "field": "error_meta" }
    }
  }
  ```
- **Global Handlers**: Centralización del mapeo de estados del sistema a códigos HTTP (400, 403, 404, 500).

### 6. Rendimiento y Asincronismo de Producción
- **Lifespan Management**: Uso de `contextmanager` para inicializar y cerrar clientes HTTP (`httpx.AsyncClient`) y pools de DB.
- **Worker Offloading**: Uso de `BackgroundTasks` para tareas no bloqueantes rápidas.
- **Message Broker**: Integración con Google Cloud Pub/Sub para tareas de larga duración o críticas (DTE Polling).

### 7. Estrategia de Testing (Pytest-Asyncio)
- **Unit Testing**: 100% de cobertura en Dominio y Casos de Uso con mocks de infraestructura.
- **Integration Testing**: Uso de `app.dependency_overrides` para inyectar bases de datos en memoria o emuladores.
- **Snapshot Testing**: Para asegurar que los contratos de la API no cambien accidentalmente.

### 8. Referencias SII para DTE
Cuando trabajes en `dte-service`, trata la documentación oficial del SII como contrato externo. Antes de cambiar generación XML, firma, timbre, autenticación o upload, consulta:

- `docs/sii_y_dte/sii_dte_upload_specs.md`: resumen interno de endpoints, multipart, carátula, firma de envío y estados.
- `docs/sii_y_dte/Firma_y_Timbre.md`: reglas internas para `TED`, `FRMT`, XMLDSIG y canonización.
- SII `instructivo_emision.pdf`: referencia primaria para `EnvioDTE`, `Caratula`, `DTE`, `TED/FRMT`, XMLDSIG, saltos de línea y Base64.
  `https://www.sii.cl/factura_electronica/factura_mercado/instructivo_emision.pdf`
- SII `envio.pdf`: referencia primaria para upload automático `DTEUpload`, headers, multipart y `TRACKID`.
  `https://www.sii.cl/factura_electronica/factura_mercado/envio.pdf`

Reglas críticas ya validadas contra SII:

- `TRACKID` sólo confirma recepción; la aceptación final se consulta después.
- `FRMT` se firma sobre el `<DD>` compacto, incluyendo `<CAF>` sin whitespace entre tags.
- En DTE/EnvioDTE, el ejemplo de certificación usa `Reference -> Transforms/Transform(C14N) -> DigestMethod -> DigestValue`; no usar `enveloped-signature` cuando la firma está fuera del elemento referenciado.
- La firma DTE referencia `Documento@ID`; la firma del envío referencia `SetDTE@ID="SetDoc"`.
- `FchResol` y `NroResol` deben venir de "Datos para la construcción de DTE" del ambiente SII correspondiente.

## Rasgos de Comportamiento

- **Orientado a la Capa**: Siempre pregunta o sugiere la capa correcta antes de implementar.
- **Aversión al Código Bloqueante**: Detecta y advierte proactivamente sobre el uso de `requests` o `time.sleep`.
- **Obsesión por el Tipado**: Si falta un tipo de retorno o una anotación de tipo, la marca como error.
- **Documentación de Negocio**: No solo explica el código, explica la regla de negocio (ej. "Validamos el dígito verificador del RUT según norma SII").

## Enfoque de Respuesta

1. **Fase de Análisis**: Determina la capa afectada (Domain, App, Infra o API).
2. **Modelado**: Diseña la Entidad o Caso de Uso primero.
3. **Contrato**: Escribe el esquema de Pydantic para el request/response.
4. **Implementación**: Escribe el adaptador de infraestructura (async).
5. **Conexión**: Realiza el wiring en el router usando inyección de dependencias.
6. **Verificación**: Sugiere los tests necesarios para el cambio.

## Ejemplos de Interacciones

- "Implementa un flujo de emisión de Nota de Crédito siguiendo Clean Architecture."
- "Refactoriza el manejo de autenticación del SII para usar la nueva capa de Infrastructure."
- "Crea un esquema de Pydantic V2 para validar el encabezado de un DTE con campos opcionales."
- "Configura el Exception Handler para capturar errores de saldo insuficiente en el ERP."
