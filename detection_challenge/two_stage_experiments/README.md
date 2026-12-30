# Parte final: detectores de dos etapas

## Qué se ha visto en el ZIP recibido
`detection_challenge/one_stage_experiments/01/notebook.ipynb` es idéntico byte a
byte a `detector_example.ipynb`. Contiene YOLOv8 y salidas históricas (mAP 19,730%),
no Faster R-CNN. No están el notebook corregido que se ejecutó en CeSViMa ni sus
resultados. `job.sh` antiguo apunta a un ffNN. Este paquete añade una carpeta
nueva y NO modifica one_stage_experiments, clasificación o el job antiguo.
No se han encontrado datos ni pesos de dos etapas. No se inventan resultados.

## Reparto de trabajo y objetivo
Si un compañero termina todo Image Recognition y otro one-stage, esta carpeta
cubre two-stage de Object Detection: Faster R-CNN ResNet50-FPN v2 preentrenado
COCO, cabeza nueva para 4 clases + fondo. PyTorch/torchvision proporcionan una
implementación oficial; se usa un entorno separado del TensorFlow del grupo.
No es obligatorio añadir sliding windows según las opciones del ejemplo docente.
Confirmar con las instrucciones específicas de la última entrega si hay más requisitos.

## Experimentos: ejecutar secuencialmente
| Config | Modelo | Lado de entrada | Épocas máx. | Objetivo |
|---|---|---|---|---|
| configs/01.json | Faster R-CNN ResNet50-FPN v2 COCO | 640 | 18 | Referencia two-stage |
| configs/02.json | El mismo, desde los mismos pesos COCO | 800 | 18 | Más resolución para objetos pequeños |

Ambos: semilla 42, SGD LR 0.0025, momentum 0.9, weight decay 1e-4; batch físico 2,
acumulación 2 (nominalmente 4 imágenes/actualización), AMP fp16, warmup inicial,
ReduceLROnPlateau sobre AP50 factor .5/paciencia 3, early stopping paciencia 6.
No congelar todo backbone: se afinan layer2..4, FPN, RPN y cabeza. BatchNorm
congelada incluyendo estadísticas por el lote pequeño. Flips H/V conjuntos para
imagen y cajas, normalización ImageNet interna de torchvision. Imágenes RGB [0,1].
Resize interno transforma cajas y devuelve predicciones en coordenadas originales.
800 no garantiza mejora ni más velocidad. Ambas ejecuciones parten de COCO;
02 NO continúa desde 01, para aislar resolución. Si se cambia batch/AMP, usar un
nuevo run_name y registrarlo: no es una comparación de resolución pura.

## Instalación en el proyecto
Descomprimir y añadir `detection_challenge/two_stage_experiments/` al repositorio.
Los notebooks 01 y 02 son interfaces del mismo runner.py: evitan que las dos
versiones acumulen correcciones distintas. `final_two_stage.ipynb` compara,
selecciona por validación y permite regenerar resultados del ganador.
Guardar el código y los archivos config junto a los checkpoints.

## Entorno: no reutilizar el venv TensorFlow
Necesita PyTorch >=2.4 y torchvision compatible, con operaciones CUDA NMS y ROIAlign,
Rasterio, NumPy, sklearn, matplotlib e ipykernel. No se instalan paquetes al ejecutar.
No hay PyTorch en el entorno de preparación de este paquete: falta prueba real GPU.
En CeSViMa consultar primero, sin entrenar en login:

```bash
module spider PyTorch
module spider torchvision
```

Elegir módulo CUDA y dependencias siguiendo su `module spider <versión exacta>`.
No se inventan módulos ni una versión Python instalada. Alternativamente crear
un venv independiente (Python 3.11/3.12) con pareja oficial torch/torchvision CUDA
adecuada al driver del nodo. Ejemplo histórico documentado para CUDA 12.4:
`torch==2.6.0 torchvision==0.21.0`, índice https://download.pytorch.org/whl/cu124.
Es un ejemplo, NO una orden de instalarlo sin comprobar GPU/driver; una RTX 5060
local puede requerir una distribución CUDA/PyTorch más reciente.
Consultar https://pytorch.org/get-started/previous-versions/ para parejas.
Instalar requirements-extra.txt en ese entorno y copiar/adaptar
`environment.sh.example` a `environment.sh` con los módulos/venv reales.
No heredar las rutas LD_LIBRARY_PATH/PYTHONPATH de TensorFlow; abrir sesión limpia
para configurar PyTorch si es preciso. El job necesita encontrar las mismas
bibliotecas que en la prueba de importación.

## CeSViMa: comprobar antes de gastar horas
La cuenta y partición de job.sh se basan en el acceso previo y404/standard-gpu;
comprobar que siguen autorizadas. Enviar DESDE two_stage_experiments.

1. Dataset por defecto del job: `/home/y404/PROJECT/xview_detection`.
   Override `XVIEW_DETECTION_DIR` si cambia. No copiar el dataset compartido.
2. Con entorno activado, preparar pesos y figura (no entrena; puede usar login
   si las normas de descargas/preparación del centro lo permiten):

```bash
python runner.py --config configs/01.json --data /home/y404/PROJECT/xview_detection --mode prepare
```

Revisar `01_frcnn_640/annotations.pdf` y `annotation_audit.json`. Si el centro
no permite preparación en login, pedir un trabajo para ese paso. Los pesos se
cachean en TORCH_HOME y se reutilizan; si compute no tiene red, descargarlos antes.

3. Prueba corta en GPU: 12 lotes train y 32 imágenes valid, carpeta separada:

```bash
sbatch job.sh configs/01.json smoke
```

El smoke usa backward real + NMS/inferencia; no es una evaluación de resultados.
Leer tiempo/VRAM, comprobar pérdidas finitas, GPU y archivos. Sus primeros lotes
incluyen arranque/warmup: no extrapolar con precisión al entrenamiento completo.
No repetir smoke en la misma carpeta: renombrarla/conservarla o usar --output
al llamar runner.py directamente. Nada se borra automáticamente.

4. Si pasa la prueba, entrenar/evaluar/exportar:

```bash
sbatch job.sh configs/01.json all
```

5. Si terminó por límite de tiempo, reanudar MISMA config con estado completo:

```bash
sbatch job.sh configs/01.json all resume
```

Se reanuda desde última época completa (model/optimizer/scheduler/scaler/RNG).
Si se interrumpe a mitad de época se repite esa época. No se promete bit a bit
entre máquinas/versiones. best.pt conserva el mejor AP50, last.pt el último.
Si expiró tras entrenamiento, --resume omite épocas completadas y rehace evaluación
/exportación. Respetar misma versión/config; no cargar checkpoints desconocidos.

6. Después de revisar 01, repetir smoke y all para configs/02.json. No enviar
ambos a ciegas ni editar un archivo mientras el trabajo lo utiliza.

## Seguimiento y duración
Logs stdout: cada 100 lotes y cada época con segundos train, validación, velocidad,
VRAM máxima y estimación restante orientativa (sin export final). `history.csv`
se actualiza después de cada época y checkpoint. No depende de nbconvert para ver logs.
Revisar squeue y sacct; 12h es límite solicitado, no duración prevista.
Leer en paralelo con 2 workers, prefetch2 y memoria pinned; no hay caché completa.
Cambiar workers puede ayudar si disco compartido es cuello de botella, pero medir.
GPU A100/L40S y VRAM no se presuponen: el job imprime hardware y prueba NMS CUDA.
No prometer que Faster R-CNN sea más rápido que YOLO: normalmente es más costoso.
Si falta VRAM: nuevo config con batch1/accumulation4; documentar. Para 800 comenzar
con el mismo batch2 y comprobar smoke. No modificar una ejecución ya empezada.

## Protocolo y comparación con el compañero one-stage
- JSON docente: image_id + nombres de clase, cajas xyxy (no COCO xywh).
- Se conserva orden JSON y train_test_split 90/10, random_state=1, sin estratificar.
- Cajas se recortan a límites; área cero se elimina y cuenta. Cajas invertidas
  fallan para revisar datos. Guardar todas las imágenes, incluidas vacías.
- split.json y hash/archivo de anotaciones fijan la comparación. Reparto por recorte
  histórico puede compartir escenas; no se afirma independencia geográfica.
- Fondo 0; clases 1..4 en PyTorch. Exportación vuelve a nombres originales.
- Modelo elegido por VOC AP50 de TODO el conjunto de validación cada época.
- Scores >=0.001, NMS IoU .5 por clase, máximo1000 detecciones/imagen. Se registra
  cuántas imágenes alcanzan el tope. Es una limitación: puede afectar recall.
- AP50/75 y media VOC all-points en .50:.95. La última NO es COCO AP oficial:
  no se implementan sus reglas 101 puntos/maxDets/áreas/crowd. Etiquetar correctamente.
- Los scores y cajas se ordenan juntos; un GT solo puede ser TP una vez. No se
  usa accuracy de clasificación como indicador principal.
- Para comparar con YOLO, pedir al compañero su split, limpieza y predicciones
  de VALIDACIÓN en formato prediction.json del ejemplo (todas las imágenes,
  incluso vacías). Usar evaluate_submission.py para el mismo evaluador. NMS y
  topes distintos deben declararse; si se puede, armonizar previamente.

```bash
python evaluate_submission.py --data /ruta/xview_detection \
 --predictions /ruta/yolo_validation.json --output yolo_common_metrics.json
```

Nunca usar prediction.json de TEST como si tuviera GT de validación. La puntuación
Codabench se registra por separado. No ajustar hiperparámetros repetidamente al test.

## Elegir modelo final y entrega
Después de ambas evaluaciones:
```bash
python compare.py 01_frcnn_640 02_frcnn_800 --output comparison
```
Selecciona máximo AP50 validación (empate: primer run suministrado). Inspeccionar AP
por clase, PR, imágenes de fallos y coste antes de concluir. Si 02 no mejora,
conservar 01. No hace falta reentrenar automáticamente con 100% de datos: mantener
checkpoint validado facilita trazabilidad. Si se decide un refit total, acordar
número fijo de épocas sin utilizar test y etiquetarlo como ejecución distinta.

Cada run genera config/split/auditoría/entorno, history csv/json, best/last.pt,
metrics.json, validation_predictions.json, training.pdf, precision_recall.pdf,
detections.pdf, prediction.json y submission.zip. Los últimos se generan con
--mode all o export. TRAIN y EVALUATE son tareas separables. El ZIP de entrega a
Codabench contiene solo prediction.json en la raíz y esquema del ejemplo docente;
falta verificar aceptación por la plataforma. Cajas int xyxy y confidence cadena,
num_objects coincide con número real. Exportación TIFF excluye Zone.Identifier.

Para entrega académica: ejecutar y guardar final_two_stage.ipynb con las salidas,
adjuntar runner.py/protocol.py/configs (notebook depende de ellos), recoger resultados
de todas las pruebas en el informe y comparar con one-stage. Conservar pesos fuera
de Git si son grandes, pero accesibles para reproducir.

## Pruebas hechas y pendientes
Ejecutado: tests sintéticos de AP (perfecto, vacío, duplicados, orden de score,
IoU=0.5, clase equivocada, ausencia de clase), clipping/auditoría/reparto y conteo JSON.
Sintaxis de todos los Python/celdas y bash. NO se ha ejecutado PyTorch/torchvision,
forward/backward, descarga de pesos ni entrenamiento real: no hay torch, dataset o
GPU en el entorno de creación. El smoke en vuestro nodo es un requisito antes de
entrenamientos largos. Resultados y mejoras están pendientes; no hay cifras inventadas.

Fuentes API:
https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html
https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html
