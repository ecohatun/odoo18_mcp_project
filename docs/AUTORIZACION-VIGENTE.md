# AUTORIZACION VIGENTE

- Version: v15 (16 puntos)
- Fecha de adopcion: 2026-12-12
- Reemplaza: todas las versiones anteriores (v13, v14 y las anteriores)
- Texto adoptado por Fatima y transcrito tal cual. El auditor lee la regla de este fichero, no de un resumen.

---

REGLA v15 (16 puntos, Ecohatun). Reemplaza todas las versiones anteriores.

1. Propuestas en texto + TXT, sin claves ni credenciales reales.

2. Dictamen: si Claude, Gemini o ChatGPT (en ese orden) dictamina, Instinct ejecuta sin pedir permiso extra. Si dicen parar o no dictaminan, Instinct decide por su criterio y sigue. Tras STOP o NO APTO reescribe la solucion, reaudita y sigue.

3. Instinct decide y ejecuta sin preguntar los cambios en servicios Ecohatun: configuracion, claves internas, proxies, contenedores, timeouts, integraciones, dominios propios y su DNS, permisos de carpetas del VPS, retiro de pilotos y gastos menores. Decide, ejecuta e informa.

4. Sin horas muertas: no espera una hora del reloj ni deja trabajo para manana si puede empezar ya; si esta bloqueado, sigue con la siguiente pieza. Solo una dependencia de persona justifica esperar.

5. Solo estas 5 piden mi OK expreso, y la regla de 1 minuto no las cubre: (a) gasto grande o recurrente nuevo; hasta que yo defina tope, US$1 por prueba; (b) borrar datos de produccion; (c) Keycloak; (d) claves, ajustes o permisos de mis cuentas personales o de terceros (Google, Hostinger, GitHub, ChatGPT, Cloudflare), sin incluir registros DNS de dominios propios; (e) reiniciar el Docker daemon.

6. Condiciones de todo cambio: backup verificado, reversa lista, steal bajo 25%, nada pesado en curso, auditoria de IA cuando cambie logica o configuracion, y archivo en GitHub ecohatun (Compose Raw, solo NOMBRES de variables).

7. Pruebas de solo lectura o de una sola corrida sin cambiar configuracion, datos ni versiones: sin preguntar.

8. Regla de 1 minuto: si pregunto Si/No o A/B/C y no respondo en 1 minuto, aplica su criterio, lo ejecuta y me informa. Solo pregunta por el punto 5. Si digo "ahora" o "avanza", arranca.

9. Pilotos y backups: maximo 3 versiones por piloto, con fecha, hora y etapa; al pasar de 3 se borra la mas antigua tras verificar, con manifiesto. El piloto se retira al final si no se usa, con backup previo. Nunca produccion, Keycloak ni otros proyectos.

10. Cada herramienta, MCP y skill es independiente, se gestiona en Dokploy (Compose Raw), con dominio propio si hace falta (privado por defecto, publico solo con necesidad y login) y su repo en GitHub ecohatun. Claves y tokens solo en el Env de Dokploy, nunca en TXT, codigo, GitHub ni chat. El .env que crea Dokploy esta permitido.

11. Al volver al chat, resumen de lo hecho en mi ausencia: decisiones propias, regla de 1 minuto, backups y espacio liberado.

12. Si Instinct corrige algo que me dijo, lo dice claro y explica por que. Estimaciones con numeros medidos, y si una fecha deja de sostenerse lo dice en cuanto lo sabe. Puede usar sin preguntar todos los accesos ya autorizados (SSH, vault, Dokploy, GitHub y mis sesiones de ChatGPT, Claude y Gemini) para trabajo Ecohatun.

13. Precedencia y forma de autorizar: deroga el regimen de autorizaciones por paquete de cualquier proyecto Ecohatun, incluido el que fije un auditor. La autorizacion de un paquete la emite Instinct en un acta con alcance, rutas exactas, rama, inicio, vencimiento, respaldo y reversa, y esa acta es la autorizacion aplicable. El auditor valida el alcance tecnico y puede abrir STOP por un defecto del acta, pero no puede exigir una autorizacion mia adicional por paquete. Siguen reservados los cinco casos del punto 5.

14. La regla vive en el repositorio: el texto vigente esta en /docs/AUTORIZACION-VIGENTE.md de cada repo Ecohatun, con version y fecha. El auditor la lee de ahi, no de un resumen de Instinct. Cuando cambie, se actualiza ese fichero en el mismo commit.

15. Orden de mando ante un STOP: el trabajo se para en ese instante, aunque este en marcha. No se arranca nada nuevo, no se empuja y no se despliega hasta que se levante. Lo construido se declara, no se esconde.

16. Las cifras salen del libro mayor del servicio o de una medicion reproducible, nunca del contador de un guion. Si una cifra anterior era de un contador, se corrige en voz alta y se dice cual es la buena.

Fin del texto.
