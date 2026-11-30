import cv2  #para encender la cámara web y tomar la foto

import os  #leer rutas de carpetas y extraer los nombres de los archivos

import webbrowser  #abre páginas web automáticamente según quién entre a la casa

from deepface import DeepFace  #IA encargada de comparar rostros

# --- PASO 1: CAPTURAR EL ROSTRO EN TIEMPO REAL ---
camara = cv2.VideoCapture(0)  # Encendemos la cámara principal de tu laptop (el 0 indica cámara integrada)

foto_capturada = "captura_actual.jpg"  # Guardamos el nombre archivo donde se almacenará la foto recién tomada
tomo_foto = False

print("🎥 Cámara lista. Mira de frente y presiona [ESPACIO] para entrar a casa (o [ESC] para salir).")

# Ciclo infinito para mostrar el video en vivo cuadro por cuadro
while True:
    exito, frame = camara.read()
    if not exito:
        print("❌ No se pudo acceder a la cámara.")
        break

    # Mostramos la ventana con tu rostro en vivo
    cv2.imshow("Escaneo Casa Inteligente", frame)

    # Escuchamos si presionas una tecla
    tecla = cv2.waitKey(1) & 0xFF

    # Si presionas ESPACIO (código 32), guardamos la imagen y salimos del ciclo
    if tecla == 32:
        cv2.imwrite(foto_capturada, frame)
        tomo_foto = True
        print("📸 ¡Foto capturada! Analizando identidad...")
        break

    elif tecla == 27:   # Si presionas ESC (código 27), cancelamos todo
        print("👋 Escaneo cancelado.")
        break

# Apagamos la cámara y cerramos la ventana de video antes de analizar
camara.release()
cv2.destroyAllWindows()

# --- PASO 2: RECONOCIMIENTO FACIAL Y ACCIONES AUTOMÁTICAS ---
# Solo ejecutamos la inteligencia artificial si realmente tomaste una foto con Espacio
if tomo_foto:
    try:
        # Le pedimos a DeepFace que busque 'captura_actual.jpg' dentro de tu carpeta 'family'
        # enforce_detection=False evita que el programa truene si hay poca luz o sales un poco movida
        resultados = DeepFace.find(
            img_path=foto_capturada,
            db_path="family",
            model_name="Facenet512",     # Modelo mucho más preciso con cámaras web de baja calidad
            threshold=0.45,              # Margen de tolerancia más flexible para diferencias de luz/cámara
            enforce_detection=False,
            silent=True
        )

        # DeepFace devuelve una lista de tablas; revisamos si la primera tabla encontró alguna coincidencia
        if len(resultados) > 0 and not resultados[0].empty:
            # Obtenemos la ruta exacta de la foto que más se pareció (ej: 'family/karol.jpeg')
            ruta_coincidencia = resultados[0].iloc[0]["identity"]

            # Limpiamos esa ruta para quedarnos solo con el nombre sin extensión (ej: 'karol')
            nombre_archivo = os.path.basename(ruta_coincidencia)
            persona = os.path.splitext(nombre_archivo)[0].lower()

            print(f"✅ ¡Identidad confirmada! Bienvenida a casa, {persona.capitalize()}.")

            # --- PASO 3: AUTOMATIZACIÓN PERSONALIZADA POR PERSONA ---
            # Aquí decides qué hace la casa inteligente según quién haya entrado
            if persona == "karol":
                print("💡 Encendiendo luces cálidas, poniendo tu playlist y abriendo YouTube...")
                webbrowser.open("https://www.youtube.com")

            elif persona == "lele":
                print("💡 Activando modo estudio/trabajo y abriendo ChatGPT...")
                webbrowser.open("https://chatgpt.com")

            else:
                # Por si después agregas más fotos a la carpeta 'family'
                print(f"💡 Hola {persona.capitalize()}, activando ambiente general de la casa.")
                webbrowser.open("https://www.google.com")

        else:
            # Si tu cara no se pareció a nadie de la carpeta 'family'
            print("🚨 ALERTA DE SEGURIDAD: Rostro no reconocido. Acceso denegado.")

    except Exception as error:
        print(f"⚠️ Ocurrió un problema al analizar el rostro: {error}")