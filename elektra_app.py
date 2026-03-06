"""
VendePro MV — Flask + EasyOCR
======================================
Instalación (una sola vez):
    pip install flask easyocr pillow numpy

Ejecutar:
    python vendepro_mv.py

Luego abre:  http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template_string
import easyocr
import base64
import re
import io
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

app = Flask(__name__)

# ─────────────────────────────────────────────────
# EasyOCR se inicializa UNA sola vez al arrancar
# gpu=False → funciona en cualquier máquina sin GPU
# ─────────────────────────────────────────────────
import gc
import os

_reader = None   # instancia global, cargada lazy

def get_reader():
    """
    Carga EasyOCR la primera vez que se necesita y lo reutiliza.
    Lazy loading → Render Free no crashea en el arranque.
    """
    global _reader
    if _reader is None:
        print("⏳ Cargando EasyOCR por primera vez...")
        _reader = easyocr.Reader(
            ['es', 'en'],
            gpu=False,
            model_storage_directory=os.environ.get(
                'EASYOCR_MODULE_PATH', os.path.expanduser('~/.EasyOCR')
            )
        )
        print("✅ EasyOCR listo.")
    return _reader
# ─────────────────────────────────────────────────
# PRE-PROCESAMIENTO DE IMAGEN
# ─────────────────────────────────────────────────
def preprocesar_imagen(pil_img: Image.Image) -> Image.Image:
    MAX_W = 2000
    MIN_W = 1200
    w, h = pil_img.size

    if w < MIN_W:
        factor = MIN_W / w
        pil_img = pil_img.resize((int(w * factor), int(h * factor)), Image.LANCZOS)
        w, h = pil_img.size

    if w > MAX_W:
        pil_img = pil_img.resize((MAX_W, int(h * MAX_W / w)), Image.LANCZOS)

    pil_img = pil_img.convert("RGB")
    pil_img = ImageEnhance.Contrast(pil_img).enhance(1.8)
    pil_img = ImageEnhance.Sharpness(pil_img).enhance(2.0)

    brillo_medio = np.array(pil_img.convert("L")).mean()
    if brillo_medio < 100:
        pil_img = ImageEnhance.Brightness(pil_img).enhance(1.4)

    return pil_img


def normalizar_ocr(texto: str) -> str:
    """
    Corrige errores típicos de EasyOCR calibrados con los logs reales.
    Esta función es PROGRAMÁTICA (no requiere re-entrenamiento):
    - EasyOCR confunde letras visualmente similares: a↔o, e↔o, i↔l↔1, n↔m
    - Aquí definimos reglas de corrección específicas para la pantalla Elektra
    - Si encuentras nuevos errores en los logs, agrégalos aquí como nuevos patrones
    """
    reemplazos = [
        (r'C[ao]p[auo][co][il1]d[ao]d\s+d[il1]s[pn][o0]n[il1]bl[eo]', 'Capacidad disponible', re.IGNORECASE),
        (r'C[ao]p[auo][co][il1]d[ao]d\s+[JD][il1]s[pn][o0]n[il1]bl[eo]', 'Capacidad disponible', re.IGNORECASE),
        (r'[KCG][pao][ao]c[il1]d[ao]d\s+d[il1]s', 'Capacidad dis', re.IGNORECASE),
        (r'M[o0]v[il1][il1]?d[ao]d', 'Movilidad', re.IGNORECASE),
        (r'H[o0][gq][ao]r', 'Hogar', re.IGNORECASE),
        (r'C[o0]n[eo]ct[il1]v[il1]?d[ao]d', 'Conectividad', re.IGNORECASE),
        (r'C[o0]n[eo]cu?v[il1]?d[ao]d', 'Conectividad', re.IGNORECASE),
        (r'El[eo]ct[il1]v[o0]', 'Efectivo',   re.IGNORECASE),
        (r'E[fl][eo]ct[il1]v[o0]', 'Efectivo', re.IGNORECASE),
        (r'C[eo][il1][u\|][il1]l?[ao]r?', 'Celular', re.IGNORECASE),
        (r'[\{\[\(]\s*(\d)', r'$\1', 0),
        (r'\bS\s*(\d{3,4})\b', r'$\1', 0),
    ]
    for patron, reemplazo, flags in reemplazos:
        if flags:
            texto = re.sub(patron, reemplazo, texto, flags=flags)
        else:
            texto = re.sub(patron, reemplazo, texto)
    return texto


def extraer_monto(linea: str) -> int | None:
    m = re.search(r'[\$\{\[\(S5]?\s*(\d{2,5})(?:[.,]\d{1,2})?(?:\s|$)', linea)
    if m:
        n = int(m.group(1))
        if 50 <= n <= 5000:
            return n
    return None


def bbox_centro_y(bbox):
    ys = [p[1] for p in bbox]
    return (min(ys) + max(ys)) / 2

def bbox_centro_x(bbox):
    xs = [p[0] for p in bbox]
    return (min(xs) + max(xs)) / 2

def bbox_y_min(bbox):
    return min(p[1] for p in bbox)

def bbox_x_min(bbox):
    return min(p[0] for p in bbox)


def parsear_texto_ocr(resultados: list, img_w: int, img_h: int) -> dict:
    datos = {
        "nombre": None, "telefono": None,
        "capMovilidad": None, "capHogar": None,
        "capConectividad": None, "capEfectivo": None,
    }

    if not resultados:
        return datos

    items = []
    for bbox, texto, conf in resultados:
        cy = bbox_centro_y(bbox) / img_h
        cx = bbox_centro_x(bbox) / img_w
        ay = bbox_y_min(bbox) / img_h
        ax = bbox_x_min(bbox) / img_w
        texto_norm = normalizar_ocr(texto)
        items.append({
            "texto_raw":  texto,
            "texto":      texto_norm,
            "conf":       conf,
            "cy":         cy,
            "cx":         cx,
            "ay":         ay,
            "ax":         ax,
            "bbox":       bbox,
        })

    items.sort(key=lambda x: x["cy"])

    print("\n── ITEMS ORDENADOS POR POSICIÓN ──")
    for it in items:
        print(f"  Y={it['cy']:.2f} X={it['cx']:.2f} [{it['conf']:.2f}] {it['texto']}")

    y_inicio_pantalla = 0.0

    patron_titulo = re.compile(
        r'(Datos\s+de\s+mi|Informaci[o0]n\s+de\s+su|D[ao]t[ao]s\s+d[eo])',
        re.IGNORECASE
    )
    for it in items:
        if patron_titulo.search(it["texto"]):
            y_inicio_pantalla = max(0.0, it["cy"] - 0.05)
            print(f"  ✓ Pantalla Elektra detectada en Y={it['cy']:.2f}, inicio={y_inicio_pantalla:.2f}")
            break

    items_pantalla = [it for it in items if it["cy"] >= y_inicio_pantalla]

    if not items_pantalla:
        items_pantalla = items

    y_max_nombre = y_inicio_pantalla + 0.30

    excluir_nombre = re.compile(
        r'(datos\s+de\s+mi|cliente\s+[úu]nico|informaci[oó]n\s+de\s+su|'
        r'l[ií]nea\s+de\s+cr[eé]dito|capacidad|disponible|contacto|'
        r'historial|gestionar|opci[oó]n\s+de\s+pago|sucursal|'
        r'informaci[oó]n\s+adicional|agregar\s+tel[eé]fono|'
        r'\bcliente\b|\b[úu]nico\b|\bnivel\b|\bcelular\b|\bcasa\b|'
        r'\bhogar\b|\bmovilidad\b|\bconectividad\b|\befectivo\b|'
        r'\bsemanal\b|\bcr[eé]dito\b|\bl[ií]nea\b|\bcontacto\b|'
        r'ver\s+m[aá]s|gestionar\s+a\s+mi)',
        re.IGNORECASE
    )

    candidatos_nombre = []
    for it in items_pantalla:
        if it["cy"] > y_max_nombre:
            continue
        if it["cx"] < 0.25:
            continue
        t = it["texto"].strip()
        solo_letras = re.sub(r'[^A-Za-záéíóúüñÁÉÍÓÚÜÑ\s\']', '', t).strip()
        palabras = [p for p in solo_letras.split() if len(p) >= 2]
        if (len(palabras) >= 2
                and len(solo_letras) >= 5
                and not excluir_nombre.search(t)
                and not re.search(r'\d', t)
                and it["conf"] >= 0.25):
            candidatos_nombre.append(it)

    if candidatos_nombre:
        mejor = max(candidatos_nombre, key=lambda x: x["conf"])
        nombre_limpio = re.sub(r'[^A-Za-záéíóúüñÁÉÍÓÚÜÑ\s\']', '', mejor["texto"]).strip()
        nombre_limpio = re.sub(r'\s{2,}', ' ', nombre_limpio)
        datos["nombre"] = nombre_limpio.title()
        print(f"  ✓ Nombre encontrado: '{datos['nombre']}' (conf={mejor['conf']:.2f}, Y={mejor['cy']:.2f})")

    patrones_cap = {
        "capHogar":        re.compile(r'Hogar',        re.IGNORECASE),
        "capMovilidad":    re.compile(r'Movilidad',    re.IGNORECASE),
        "capConectividad": re.compile(r'Conectividad', re.IGNORECASE),
        "capEfectivo":     re.compile(r'Efectivo',     re.IGNORECASE),
    }
    patrones_raw = {
        "capHogar":        re.compile(r'H[o0][gq][ao]r', re.IGNORECASE),
        "capMovilidad":    re.compile(r'M[o0]v[il1]', re.IGNORECASE),
        "capConectividad": re.compile(r'C[o0]n[eo]c', re.IGNORECASE),
        "capEfectivo":     re.compile(r'E[fl][eo]c', re.IGNORECASE),
    }

    for it_etq in items_pantalla:
        t = it_etq["texto"]
        for clave in list(patrones_cap.keys()):
            if datos[clave] is not None:
                continue
            if not (patrones_cap[clave].search(t) or patrones_raw[clave].search(t)):
                continue

            n = extraer_monto(t)
            if n:
                datos[clave] = n
                print(f"  ✓ {clave}={n} (misma línea)")
                continue

            TOLERANCIA_Y = 0.04
            for it_num in items_pantalla:
                if abs(it_num["cy"] - it_etq["cy"]) <= TOLERANCIA_Y:
                    n = extraer_monto(it_num["texto"])
                    if n:
                        datos[clave] = n
                        print(f"  ✓ {clave}={n} (renglón Y={it_etq['cy']:.2f})")
                        break

            if datos[clave] is None:
                idx = items_pantalla.index(it_etq)
                for it_sig in items_pantalla[idx+1 : idx+4]:
                    n = extraer_monto(it_sig["texto"])
                    if n:
                        datos[clave] = n
                        print(f"  ✓ {clave}={n} (siguiente item)")
                        break

    patron_celular = re.compile(r'C[eo][il1][u\|l][il1]?l?[ao]r?', re.IGNORECASE)
    patron_casa    = re.compile(r'\bC[ao]s[ao]\b', re.IGNORECASE)

    for i, it in enumerate(items_pantalla):
        if patron_casa.search(it["texto"]) and not patron_celular.search(it["texto"]):
            continue

        if patron_celular.search(it["texto"]):
            digitos = re.sub(r'[^0-9]', '', it["texto"])
            if len(digitos) >= 10:
                datos["telefono"] = digitos[-10:]
                print(f"  ✓ Celular={datos['telefono']} (misma línea)")
                break
            if i + 1 < len(items_pantalla):
                sig = items_pantalla[i + 1]
                if not patron_casa.search(sig["texto"]):
                    digitos += re.sub(r'[^0-9]', '', sig["texto"])
                    if len(digitos) >= 10:
                        datos["telefono"] = digitos[-10:]
                        print(f"  ✓ Celular={datos['telefono']} (línea siguiente)")
                        break

    if not datos["telefono"]:
        for it in items_pantalla:
            if patron_casa.search(it["texto"]):
                continue
            d = re.sub(r'[^0-9]', '', it["texto"])
            if len(d) == 10 and d[0] in '789':
                datos["telefono"] = d
                print(f"  ✓ Celular fallback={d}")
                break

    print("── DATOS FINALES ──", datos)
    return datos


@app.route('/ocr', methods=['POST'])
def ocr():
    try:
        body     = request.get_json(force=True)
        b64_data = body.get('imagen', '')

        img_bytes = base64.b64decode(b64_data)
        pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        img_proc = preprocesar_imagen(pil_img)
        img_np   = np.array(img_proc)
        img_h, img_w = img_np.shape[:2]

        reader = get_reader()           
        resultados = reader.readtext(
            img_np,
            detail=1,
            paragraph=False,
            min_size=10,
            text_threshold=0.4,
            low_text=0.3,
            link_threshold=0.3,
        )
        gc.collect()  

        print("\n── OCR RAW ──")
        for bbox, txt, conf in resultados:
            cy = bbox_centro_y(bbox) / img_h
            cx = bbox_centro_x(bbox) / img_w
            print(f"  Y={cy:.2f} X={cx:.2f} [{conf:.2f}] {txt}")

        datos = parsear_texto_ocr(resultados, img_w, img_h)

        return jsonify({"ok": True, "datos": datos})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"ok": False, "error": str(e)}), 500


# ─────────────────────────────────────────────────
# FRONTEND
# ─────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>VendePro MV</title>
<link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,700;1,9..40,400&display=swap" rel="stylesheet">
<style>
:root {
  --rojo:#E8002D; --rojo-dark:#b5001f; --rojo-light:#fff0f2;
  --oro:#b87000; --bg:#f0f1f4; --bg2:#ffffff; --bg3:#f4f5f7;
  --border:#e2e4ea; --text:#12131a; --muted:#7a7f8e;
  --green:#00963e; --green-light:#e8f7ef;
  --blue:#0057b7; --blue-light:#e8f0fe;
  --purple:#7c3aed; --purple-light:#f8f0ff;
  --radius:14px; --radius-sm:8px;
}
*{margin:0;padding:0;box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html{font-size:16px}
body{background:var(--bg);color:var(--text);font-family:'DM Sans',sans-serif;min-height:100dvh;overflow-x:hidden;-webkit-font-smoothing:antialiased}

header{background:#fff;border-bottom:2.5px solid var(--rojo);padding:0 16px;height:56px;display:flex;align-items:center;gap:12px;position:sticky;top:0;z-index:200;box-shadow:0 2px 12px rgba(0,0,0,.08)}
.logo-badge{background:var(--rojo);color:white;font-family:'Bebas Neue',sans-serif;font-size:19px;letter-spacing:2px;padding:5px 12px;border-radius:5px;flex-shrink:0}
header h1{font-family:'Bebas Neue',sans-serif;font-size:20px;letter-spacing:2.5px;flex:1}
.badge{font-size:10px;font-weight:700;letter-spacing:1px;padding:3px 8px;border-radius:20px;color:white}
.badge-ocr{background:linear-gradient(135deg,#0057b7,#0095ff)}
.badge-py{background:linear-gradient(135deg,#3d7ab5,#ffd343);color:#1a1a1a}

main{max-width:480px;margin:0 auto;padding:16px 12px 100px;display:flex;flex-direction:column;gap:12px}
@media(min-width:900px){
  main{max-width:1280px;display:grid;grid-template-columns:420px 1fr;gap:20px;padding:24px 24px 40px;align-items:start}
  .col-left{display:flex;flex-direction:column;gap:12px}
  .col-right{position:sticky;top:72px;display:flex;flex-direction:column;gap:12px}
}

.card{background:var(--bg2);border:1px solid var(--border);border-radius:var(--radius);padding:16px;box-shadow:0 1px 4px rgba(0,0,0,.06)}
.card-header{display:flex;align-items:center;gap:8px;margin-bottom:14px}
.section-label{font-family:'Bebas Neue',sans-serif;font-size:14px;letter-spacing:3px;color:var(--rojo);text-transform:uppercase;flex:1}

.scanner-btn{width:100%;background:linear-gradient(135deg,#0057b7,#0095ff);color:white;border:none;border-radius:var(--radius-sm);padding:14px 16px;font-family:'DM Sans',sans-serif;font-size:15px;font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:10px;transition:opacity .2s}
.scanner-btn:active{opacity:.85}
.scanner-hint{font-size:11px;color:var(--muted);margin-top:8px;text-align:center;font-style:italic;line-height:1.5}

.ocr-status-badge{border-radius:var(--radius-sm);padding:10px 14px;font-size:12px;display:none;align-items:center;gap:10px;margin-top:8px}
.ocr-status-badge.visible{display:flex}
.ocr-status-badge.loading{background:var(--purple-light);border:1px solid #c4b5fd;color:var(--purple)}
.ocr-status-badge.success{background:var(--green-light);border:1px solid #a3d9b8;color:var(--green)}
.ocr-status-badge.error{background:#fff3f3;border:1px solid #f5a0a0;color:#c0392b}
.ocr-spinner{width:16px;height:16px;border:2px solid #c4b5fd;border-top-color:var(--purple);border-radius:50%;animation:spin .7s linear infinite;flex-shrink:0}
@keyframes spin{to{transform:rotate(360deg)}}

.ocr-overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,0.93);z-index:999;flex-direction:column;align-items:center;justify-content:center;gap:20px;padding:20px}
.ocr-overlay.visible{display:flex}
.ocr-wrap{width:min(90vw,360px);background:#111;border-radius:12px;overflow:hidden;position:relative}
#ocr-video{width:100%;display:block;max-height:55vh;object-fit:cover}
#ocr-canvas{display:none}
.ocr-guide{position:absolute;inset:12px;border:2px solid rgba(0,255,136,.6);border-radius:8px;pointer-events:none}
.ocr-scan-line{position:absolute;left:12px;right:12px;height:2px;background:linear-gradient(90deg,transparent,#00ff88,transparent);box-shadow:0 0 10px #00ff88;animation:scanAnim 2s linear infinite}
@keyframes scanAnim{0%{top:12px}100%{top:calc(100% - 14px)}}
.ocr-label{color:#00ff88;font-size:13px;font-weight:600;text-align:center}
.ocr-btns{display:flex;gap:12px;align-items:center}
.ocr-capture{background:white;color:#111;border:none;border-radius:50%;width:64px;height:64px;font-size:26px;cursor:pointer;display:flex;align-items:center;justify-content:center;box-shadow:0 4px 20px rgba(255,255,255,.25);transition:transform .15s}
.ocr-capture:active{transform:scale(.9)}
.ocr-gallery{background:rgba(255,255,255,.12);color:white;border:1px solid rgba(255,255,255,.25);border-radius:var(--radius-sm);padding:12px 18px;font-family:'DM Sans',sans-serif;font-size:13px;font-weight:600;cursor:pointer}
.ocr-cancel{background:rgba(255,255,255,.08);color:rgba(255,255,255,.7);border:1px solid rgba(255,255,255,.15);border-radius:var(--radius-sm);padding:12px 18px;font-family:'DM Sans',sans-serif;font-size:13px;font-weight:600;cursor:pointer}
.ocr-privacy{color:rgba(255,255,255,.35);font-size:10px;text-align:center;max-width:280px;line-height:1.5}
.ocr-processing-overlay{display:none;position:absolute;inset:0;background:rgba(0,0,0,.7);align-items:center;justify-content:center;flex-direction:column;gap:12px;border-radius:12px}
.ocr-processing-overlay.visible{display:flex}
.ocr-processing-overlay p{color:#00ff88;font-size:13px;font-weight:600}

.field-group{display:flex;flex-direction:column;gap:6px;margin-bottom:12px}
.field-group:last-child{margin-bottom:0}
label{font-size:11px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:1px}
input[type=text],input[type=tel],input[type=number]{background:var(--bg3);border:1.5px solid var(--border);color:var(--text);font-family:'DM Sans',sans-serif;font-size:16px;padding:12px 14px;border-radius:var(--radius-sm);transition:border-color .2s,box-shadow .2s;width:100%;-webkit-appearance:none}
input:focus{outline:none;border-color:var(--rojo);box-shadow:0 0 0 3px rgba(232,0,45,.1);background:white}
input::placeholder{color:#bbb}

.cap-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.cap-field{display:flex;flex-direction:column;gap:4px}
.input-pfx{position:relative}
.input-pfx .pfx{position:absolute;left:12px;top:50%;transform:translateY(-50%);color:var(--oro);font-weight:700;font-size:16px;pointer-events:none}
.input-pfx input{padding-left:28px}
.cap-preview{font-size:10px;color:var(--green);font-weight:700;min-height:14px}

.chips-row{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.chip{background:white;border:1px solid var(--border);color:var(--muted);font-size:12px;padding:4px 12px;border-radius:20px;cursor:pointer;font-family:'DM Sans',sans-serif;transition:all .15s}
.chip:hover{border-color:var(--rojo);color:var(--rojo);background:var(--rojo-light)}

.btn-generar{background:var(--rojo);color:white;border:none;padding:18px;border-radius:var(--radius-sm);font-family:'Bebas Neue',sans-serif;font-size:22px;letter-spacing:4px;cursor:pointer;width:100%;transition:all .2s;box-shadow:0 4px 16px rgba(232,0,45,.3)}
.btn-generar:hover{background:var(--rojo-dark);transform:translateY(-1px)}
.btn-generar:active{transform:translateY(0)}
.btn-generar.loading{background:#aaa;pointer-events:none}

.empty-state{background:var(--bg2);border:1.5px dashed var(--border);border-radius:var(--radius);padding:48px 24px;display:flex;flex-direction:column;align-items:center;gap:12px;text-align:center}
.empty-state p{font-size:14px;color:#aaa;line-height:1.6}

.prod-scroll{display:flex;gap:10px;overflow-x:auto;padding-bottom:4px;-webkit-overflow-scrolling:touch;scrollbar-width:none}
.prod-scroll::-webkit-scrollbar{display:none}
.prod-card{flex:0 0 155px;background:var(--bg2);border:1.5px solid var(--border);border-radius:var(--radius-sm);padding:13px 12px;position:relative}
.prod-card.estrella{border-color:var(--oro);background:linear-gradient(145deg,#fdf6e3,#fff)}
.prod-card.bonus{border-color:var(--rojo);background:var(--rojo-light)}
.prod-tipo{font-size:9px;letter-spacing:2px;color:var(--muted);text-transform:uppercase;margin-bottom:3px}
.prod-nombre{font-family:'Bebas Neue',sans-serif;font-size:13px;line-height:1.2;margin-bottom:3px}
.prod-sub{font-size:10px;color:var(--muted)}
.estrella-badge{position:absolute;top:7px;right:7px;background:var(--oro);color:white;font-size:8px;font-weight:700;letter-spacing:1px;padding:2px 5px;border-radius:4px}

.msg-card{overflow:hidden}
.msg-header{display:flex;align-items:center;justify-content:space-between;padding:12px 16px;border-bottom:1px solid var(--border);background:#f8f9fb}
.msg-header-l{display:flex;align-items:center;gap:8px}
.wa-dot{width:9px;height:9px;border-radius:50%;background:var(--green);box-shadow:0 0 6px rgba(0,150,62,.5);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.msg-header span{font-size:13px;color:var(--muted);font-weight:500}
.char-c{font-size:10px;color:#bbb}
.msg-body{padding:20px 16px;min-height:160px}
.msg-text{font-size:14px;line-height:1.8;color:#2a2a2a;white-space:pre-wrap;display:none}
.msg-text.visible{display:block}
.msg-actions{display:grid;grid-template-columns:1fr 1fr;gap:10px;padding:12px 16px;border-top:1px solid var(--border);background:#f8f9fb}
.btn-a{padding:13px 12px;border-radius:var(--radius-sm);border:none;cursor:pointer;font-family:'DM Sans',sans-serif;font-weight:700;font-size:13px;display:flex;align-items:center;justify-content:center;gap:6px;transition:all .2s;text-decoration:none}
.btn-copy{background:white;border:1.5px solid var(--border);color:var(--text)}
.btn-copy:hover{border-color:var(--rojo);color:var(--rojo);background:var(--rojo-light)}
.btn-copy.ok{border-color:var(--green);color:var(--green);background:var(--green-light)}
.btn-wa{background:#25D366;color:white}
.btn-wa:hover{background:#1aa854}
.btn-regen{width:100%;background:linear-gradient(135deg,#f8f0ff,#ede8fe);border:1px solid #c4b5fd;color:var(--purple);border-radius:var(--radius-sm);padding:11px;font-family:'DM Sans',sans-serif;font-weight:700;font-size:13px;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:8px;transition:all .2s;grid-column:1/-1}

/* Toast de confirmación al limpiar */
.toast{position:fixed;bottom:80px;left:50%;transform:translateX(-50%) translateY(20px);background:#111;color:white;font-size:13px;font-weight:600;padding:12px 20px;border-radius:30px;z-index:9999;opacity:0;transition:all .3s;pointer-events:none;white-space:nowrap}
.toast.show{opacity:1;transform:translateX(-50%) translateY(0)}

.ubicacion-link{background:linear-gradient(135deg,#fff8f0,#fff);border:1.5px solid #f0d9b5;border-radius:var(--radius);padding:14px 16px;display:flex;align-items:center;gap:14px;text-decoration:none;transition:all .2s;box-shadow:0 2px 8px rgba(184,112,0,.08)}
.ubicacion-link:hover{box-shadow:0 4px 16px rgba(184,112,0,.15);transform:translateY(-1px)}
.ubi-icon{width:44px;height:44px;background:var(--oro);border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:20px;flex-shrink:0}
.ubi-info{flex:1}
.ubi-name{font-family:'Bebas Neue',sans-serif;font-size:15px;letter-spacing:1.5px;color:var(--text);margin-bottom:2px}
.ubi-sub{font-size:11px;color:var(--muted)}
.ubi-arrow{font-size:18px;color:var(--oro)}

.fab{display:none;position:fixed;bottom:16px;left:16px;right:16px;z-index:100;background:var(--rojo);color:white;border:none;border-radius:12px;padding:17px;font-family:'Bebas Neue',sans-serif;font-size:20px;letter-spacing:4px;cursor:pointer;box-shadow:0 6px 24px rgba(232,0,45,.4);transition:all .2s}
.fab.loading{background:#aaa;pointer-events:none}
@media(max-width:899px){.fab{display:block}.btn-generar-desk{display:none}}
@media(min-width:900px){.fab{display:none}.btn-generar-desk{display:block}}

@keyframes fadeUp{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}
.anim{animation:fadeUp .35s ease forwards}
</style>
</head>
<body>

<header>
  <div class="logo-badge">ELEKTRA</div>
  <h1>VendePro MV</h1>
  <div style="display:flex;gap:5px">
    <span class="badge badge-ocr">EasyOCR</span>
    <span class="badge badge-py">Python</span>
  </div>
</header>

<!-- Toast global -->
<div class="toast" id="toast"></div>

<main>
<div class="col-left">

  <!-- ESCANER -->
  <div class="card">
    <div class="card-header">
      <div class="section-label">Escaner Inteligente</div>
    </div>
    <button class="scanner-btn" onclick="abrirCamara()">
      📷 Fotografiar pantalla del sistema
    </button>
    <input type="file" id="file-input" accept="image/*" style="display:none" onchange="procesarDesdeArchivo(event)">
    <p class="scanner-hint">
      Toma una foto a la pantalla <strong>"Datos de mi Cliente"</strong> del sistema Elektra.<br>
      EasyOCR corre en tu computadora — sin internet, sin costo, sin cuentas.
    </p>
    <div class="ocr-status-badge" id="ocr-badge">
      <div class="ocr-spinner" id="ocr-spinner" style="display:none"></div>
      <span id="ocr-txt"></span>
    </div>
  </div>

  <!-- DATOS CLIENTE -->
  <div class="card">
    <div class="card-header">
      <div class="section-label">Datos del Cliente</div>
    </div>
    <div class="field-group">
      <label>Nombre del Cliente</label>
      <input type="text" id="nombre" placeholder="Ej. Marcos Vladimir" autocomplete="off">
      <div class="chips-row" id="chips"></div>
    </div>
    <div class="field-group" style="margin-bottom:0">
      <label>Telefono (WhatsApp)</label>
      <input type="tel" id="telefono" placeholder="10 digitos" maxlength="15" inputmode="tel">
    </div>
  </div>

  <!-- CAPACIDAD -->
  <div class="card">
    <div class="card-header">
      <div class="section-label">Capacidad Semanal</div>
    </div>
    <div class="cap-grid">
      <div class="cap-field">
        <label>Movilidad</label>
        <div class="input-pfx"><span class="pfx">$</span>
          <input type="number" id="cap-mov" placeholder="381" min="0" step="1" inputmode="numeric"
            oninput="prevCap('cap-mov','prev-mov')"></div>
        <div class="cap-preview" id="prev-mov"></div>
      </div>
      <div class="cap-field">
        <label>Hogar</label>
        <div class="input-pfx"><span class="pfx">$</span>
          <input type="number" id="cap-hog" placeholder="381" min="0" step="1" inputmode="numeric"
            oninput="prevCap('cap-hog','prev-hog')"></div>
        <div class="cap-preview" id="prev-hog"></div>
      </div>
      <div class="cap-field">
        <label>Conectividad</label>
        <div class="input-pfx"><span class="pfx">$</span>
          <input type="number" id="cap-con" placeholder="381" min="0" step="1" inputmode="numeric"
            oninput="prevCap('cap-con','prev-con')"></div>
        <div class="cap-preview" id="prev-con"></div>
      </div>
      <div class="cap-field">
        <label>Efectivo</label>
        <div class="input-pfx"><span class="pfx">$</span>
          <input type="number" id="cap-efe" placeholder="381" min="0" step="1" inputmode="numeric"
            oninput="prevCap('cap-efe','prev-efe')"></div>
        <div class="cap-preview" id="prev-efe"></div>
      </div>
    </div>
  </div>

  <!-- FIRMANTE -->
  <div class="card">
    <div class="field-group" style="margin-bottom:0">
      <label>Tu nombre (Firmante)</label>
      <input type="text" id="firmante" value="" placeholder="Ej. Marcos Vladimir" autocomplete="off">
    </div>
  </div>

  <!-- UBICACION -->
  <a class="ubicacion-link" href="https://maps.app.goo.gl/dMn2dhVJg2bq2bBi9" target="_blank">
    <div class="ubi-icon">📍</div>
    <div class="ubi-info">
      <div class="ubi-name">Elektra Kalleres</div>
      <div class="ubi-sub">Toca para abrir en Google Maps</div>
    </div>
    <div class="ubi-arrow">›</div>
  </a>

  <button class="btn-generar btn-generar-desk" onclick="generar()">GENERAR MENSAJE</button>

</div>

<!-- COL RIGHT -->
<div class="col-right">
  <div class="empty-state" id="empty-state">
    <div style="font-size:48px;opacity:.3">💬</div>
    <p>Llena los datos del cliente<br>y presiona <strong>Generar Mensaje</strong></p>
  </div>

  <div id="resultado" style="display:none;flex-direction:column;gap:12px;">
    <div class="card">
      <div class="card-header"><div class="section-label">Productos Sugeridos</div></div>
      <div class="prod-scroll" id="prod-scroll"></div>
    </div>
    <div class="card msg-card">
      <div class="msg-header">
        <div class="msg-header-l">
          <div class="wa-dot"></div>
          <span>Mensaje WhatsApp</span>
        </div>
        <span class="char-c" id="char-c"></span>
      </div>
      <div class="msg-body">
        <div class="msg-text" id="msg-text"></div>
      </div>
      <div class="msg-actions">
        <button class="btn-a btn-copy" id="btn-copy" onclick="copiar()">Copiar</button>
        <a class="btn-a btn-wa" id="btn-wa" href="#" target="_blank" onclick="abrirWhatsAppYLimpiar(event)">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M17.472 14.382c-.297-.149-1.758-.867-2.03-.967-.273-.099-.471-.148-.67.15-.197.297-.767.966-.94 1.164-.173.199-.347.223-.644.075-.297-.15-1.255-.463-2.39-1.475-.883-.788-1.48-1.761-1.653-2.059-.173-.297-.018-.458.13-.606.134-.133.298-.347.446-.52.149-.174.198-.298.298-.497.099-.198.05-.371-.025-.52-.075-.149-.669-1.612-.916-2.207-.242-.579-.487-.5-.669-.51-.173-.008-.371-.01-.57-.01-.198 0-.52.074-.792.372-.272.297-1.04 1.016-1.04 2.479 0 1.462 1.065 2.875 1.213 3.074.149.198 2.096 3.2 5.077 4.487.709.306 1.262.489 1.694.625.712.227 1.36.195 1.871.118.571-.085 1.758-.719 2.006-1.413.248-.694.248-1.289.173-1.413-.074-.124-.272-.198-.57-.347m-5.421 7.403h-.004a9.87 9.87 0 01-5.031-1.378l-.361-.214-3.741.982.998-3.648-.235-.374a9.86 9.86 0 01-1.51-5.26c.001-5.45 4.436-9.884 9.888-9.884 2.64 0 5.122 1.03 6.988 2.898a9.825 9.825 0 012.893 6.994c-.003 5.45-4.437 9.884-9.885 9.884m8.413-18.297A11.815 11.815 0 0012.05 0C5.495 0 .16 5.335.157 11.892c0 2.096.547 4.142 1.588 5.945L.057 24l6.305-1.654a11.882 11.882 0 005.683 1.448h.005c6.554 0 11.89-5.335 11.893-11.893a11.821 11.821 0 00-3.48-8.413z"/></svg>
          WhatsApp
        </a>
        <button class="btn-a btn-regen" onclick="regen()">Regenerar mensaje</button>
      </div>
    </div>
  </div>
</div>
</main>

<button class="fab" id="fab" onclick="generar()">GENERAR MENSAJE</button>

<!-- OCR OVERLAY -->
<div class="ocr-overlay" id="ocr-overlay">
  <div class="ocr-wrap">
    <video id="ocr-video" autoplay playsinline muted></video>
    <canvas id="ocr-canvas"></canvas>
    <div class="ocr-guide"></div>
    <div class="ocr-scan-line"></div>
    <div class="ocr-processing-overlay" id="ocr-processing-overlay">
      <div class="ocr-spinner" style="border-color:#00ff88;border-top-color:transparent;width:32px;height:32px;border-width:3px"></div>
      <p>Procesando con EasyOCR...</p>
    </div>
  </div>
  <div class="ocr-label">Encuadra la pantalla "Datos de mi Cliente"</div>
  <div class="ocr-btns" id="ocr-btns">
    <button class="ocr-capture" onclick="capturar()">📷</button>
    <button class="ocr-gallery" onclick="abrirGaleria()">Galeria</button>
    <button class="ocr-cancel" onclick="cerrarCamara()">Cerrar</button>
  </div>
  <p class="ocr-privacy">Imagen procesada localmente en tu equipo. No se envia a internet.</p>
</div>

<script>
// ══════════════════════════════════════════════════
// CATÁLOGO DE PRODUCTOS
// ══════════════════════════════════════════════════
const CAT = {
  movilidad:[
    {n:"Italika AT110 RT Azul",t:"Moto trabajo",a:120},
    {n:"Italika FT125 TS Roja",t:"Moto trabajo",a:160},
    {n:"Italika D125 Azul",t:"Motoneta",a:180},
    {n:"Italika FT150 TS",t:"Moto trabajo",a:220},
    {n:"Italika 125Z GPS",t:"Moto urbana",a:250},
    {n:"Motoneta WS150 Sport",t:"Motoneta",a:280},
    {n:"Italika Bit 150",t:"Motoneta",a:290},
    {n:"Italika 150Z GPS",t:"Moto GPS",a:320},
    {n:"Italika Vitalia 150",t:"Motoneta GPS",a:330},
    {n:"Italika FT200",t:"Moto trabajo",a:350},
    {n:"Italika RC250 Chopper",t:"Chopper",a:400},
    {n:"Italika Modena 175",t:"Motoneta GPS",a:420},
    {n:"Italika Spitfire 250",t:"Cafe Racer",a:450},
    {n:"Italika 250Z GPS",t:"Deportiva GPS",a:480},
    {n:"Italika RT 250 GPS",t:"Deportiva GPS",a:510},
    {n:"Italika FT250 GTS",t:"Trabajo GPS",a:540},
    {n:"Italika DM300",t:"Moto GPS",a:600},
    {n:"Italika Firebird 300",t:"Moto GPS",a:650},
    {n:"Italika TC 300",t:"Chopper",a:700},
    {n:"Italika Vort-X 300",t:"Deportiva",a:800},
  ],
  hogar:[
    {n:"Microondas Daewoo 1.1p",t:"Linea blanca",a:80},
    {n:"Colchon Restonic Comfort",t:"Descanso",a:130},
    {n:"Lavadora HKPRO 11Kg",t:"Linea blanca",a:170},
    {n:'Xiaomi TV 43" Full HD',t:"Pantalla",a:200},
    {n:'Hisense 50" QLED 4K',t:"Pantalla",a:260},
    {n:'Samsung 58" Crystal 4K',t:"Pantalla",a:310},
    {n:"Estufa Mabe 50cm",t:"Linea blanca",a:340},
    {n:"Refri Mabe 11p Black SS",t:"Refrigerador",a:380},
    {n:'HKPRO Roku TV 65" 4K',t:"Pantalla",a:420},
    {n:'LG 65" UHD 4K AI',t:"Pantalla",a:480},
    {n:"Lavadora Mabe 19kg",t:"Linea blanca",a:520},
    {n:"Refri Mabe 482L Inox",t:"Refrigerador",a:600},
    {n:"Lavadora Whirlpool 22Kg",t:"Linea blanca",a:680},
    {n:'Hisense 75" 4K Smart',t:"Pantalla",a:750},
    {n:'LG 86" UHD 4K AI',t:"Pantalla",a:950},
  ],
  conectividad:[
    {n:"Xiaomi Redmi 14C 128GB",t:"Smartphone",a:100},
    {n:"Motorola Moto G15 256GB",t:"Smartphone",a:130},
    {n:"Xiaomi Redmi Note 15",t:"Smartphone",a:170},
    {n:"Samsung Galaxy A16",t:"Smartphone",a:200},
    {n:"OPPO Reno 14F 5G",t:"Smartphone",a:240},
    {n:"Motorola Edge 60 Fusion",t:"Smartphone",a:280},
    {n:"Samsung Galaxy A56",t:"Smartphone",a:320},
    {n:"Xiaomi Redmi Note 15 Pro 5G",t:"Smartphone",a:360},
    {n:"Google Pixel 10 128GB",t:"Smartphone",a:400},
    {n:"Samsung Galaxy S24 FE 5G",t:"Smartphone",a:440},
    {n:"iPhone 15 128GB",t:"iPhone",a:520},
    {n:"Honor V3 512GB",t:"Smartphone",a:570},
    {n:"Samsung Galaxy Tab S10",t:"Tablet",a:620},
    {n:"iPhone 17 Pro 256GB",t:"iPhone",a:750},
    {n:"iPhone 17 Pro Max 256GB",t:"iPhone",a:900},
  ],
  efectivo:[
    {n:"$500",t:"Prestamo Efectivo",a:120},
    {n:"$1,000",t:"Prestamo Efectivo",a:220},
    {n:"$2,000",t:"Prestamo Efectivo",a:380},
    {n:"$3,500",t:"Prestamo Efectivo",a:550},
    {n:"$5,000",t:"Prestamo Efectivo",a:750},
    {n:"$8,000",t:"Prestamo Efectivo",a:1050},
  ]
};

const MAPS_URL = "https://maps.app.goo.gl/dMn2dhVJg2bq2bBi9";

// ══════════════════════════════════════════════════
// HELPERS
// ══════════════════════════════════════════════════
const $  = id => document.getElementById(id);
const fmx = n => '$' + n.toLocaleString('es-MX');
const cr  = s  => s * 40;

function prevCap(iid, pid) {
  const v = parseFloat($(iid).value) || 0;
  $(pid).textContent = v > 0 ? `≈ ${fmx(cr(v))} total` : '';
}

function mejor(cat, cap) {
  const ok = cat.filter(p => p.a <= cap);
  return ok.length ? ok.reduce((b, p) => p.a > b.a ? p : b) : null;
}

// ══════════════════════════════════════════════════
// TOAST
// ══════════════════════════════════════════════════
function showToast(msg, duracion = 2500) {
  const t = $('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), duracion);
}

// ══════════════════════════════════════════════════
// LIMPIAR FORMULARIO — llamado al abrir WhatsApp
// ══════════════════════════════════════════════════
function limpiarFormulario() {
  // Guardar firmante (no se borra, es del vendedor)
  const firmante = $('firmante').value;

  // Limpiar campos del cliente
  $('nombre').value   = '';
  $('telefono').value = '';
  $('cap-mov').value  = '';
  $('cap-hog').value  = '';
  $('cap-con').value  = '';
  $('cap-efe').value  = '';

  // Limpiar previews de capacidad
  ['prev-mov','prev-hog','prev-con','prev-efe'].forEach(id => $(id).textContent = '');

  // Limpiar badge OCR
  const badge = $('ocr-badge');
  badge.className = 'ocr-status-badge';

  // Ocultar resultado y volver al empty state
  $('resultado').style.display = 'none';
  $('empty-state').style.display = '';

  // Restaurar firmante
  $('firmante').value = firmante;

  // Restaurar datos de última gestión por si lastData es útil
  lastData = null;
}

function abrirWhatsAppYLimpiar(e) {
  // Dejar que el link abra WhatsApp normalmente (no cancelar el evento)
  // Limpiar con pequeño delay para que el link alcance a abrirse
  setTimeout(() => {
    limpiarFormulario();
    showToast('✅ Formulario listo para el siguiente cliente');
  }, 400);
}

// ══════════════════════════════════════════════════
// OCR — llama al endpoint Python /ocr
// ══════════════════════════════════════════════════
function setBadge(estado, texto) {
  const badge = $('ocr-badge');
  $('ocr-spinner').style.display = estado === 'loading' ? 'block' : 'none';
  badge.className = `ocr-status-badge visible ${estado}`;
  $('ocr-txt').textContent = texto;
}

async function procesarImagen(blob) {
  setBadge('loading', 'Procesando con EasyOCR...');
  try {
    const b64 = await new Promise((res, rej) => {
      const reader = new FileReader();
      reader.onload  = () => res(reader.result.split(',')[1]);
      reader.onerror = rej;
      reader.readAsDataURL(blob);
    });

    const resp = await fetch('/ocr', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ imagen: b64 })
    });

    const json = await resp.json();
    if (!json.ok) throw new Error(json.error || 'Error en servidor');

    aplicarDatos(json.datos);

    const campos = [
      json.datos.nombre         && 'Nombre',
      json.datos.telefono       && 'Telefono',
      json.datos.capMovilidad   && 'Movilidad',
      json.datos.capHogar       && 'Hogar',
      json.datos.capConectividad && 'Conectividad',
      json.datos.capEfectivo    && 'Efectivo',
    ].filter(Boolean);

    if (campos.length > 0) {
      setBadge('success', `Detectado: ${campos.join(', ')}`);
    } else {
      setBadge('error', 'No se detectaron datos. Intenta con mejor iluminacion y enfoque.');
    }

  } catch(e) {
    console.error(e);
    setBadge('error', `Error: ${e.message}`);
  }
}

function aplicarDatos(d) {
  if (d.nombre)   $('nombre').value = d.nombre;
  if (d.telefono) {
    const tel = String(d.telefono).replace(/\D/g,'').slice(0,10);
    if (tel.length >= 8) $('telefono').value = tel;
  }
  [['cap-mov','prev-mov',d.capMovilidad],
   ['cap-hog','prev-hog',d.capHogar],
   ['cap-con','prev-con',d.capConectividad],
   ['cap-efe','prev-efe',d.capEfectivo]
  ].forEach(([id, pid, val]) => {
    if (val > 0) { $(id).value = val; prevCap(id, pid); }
  });
}

// ── CÁMARA
let streamRef = null;

async function abrirCamara() {
  try {
    streamRef = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 } }
    });
    $('ocr-video').srcObject = streamRef;
    $('ocr-video').style.display = 'block';
    $('ocr-btns').style.display  = 'flex';
    $('ocr-overlay').classList.add('visible');
  } catch { abrirGaleria(); }
}

function cerrarCamara() {
  $('ocr-overlay').classList.remove('visible');
  $('ocr-processing-overlay').classList.remove('visible');
  if (streamRef) { streamRef.getTracks().forEach(t => t.stop()); streamRef = null; }
}

function capturar() {
  const video  = $('ocr-video');
  const canvas = $('ocr-canvas');
  canvas.width  = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  $('ocr-btns').style.display = 'none';
  $('ocr-processing-overlay').classList.add('visible');
  canvas.toBlob(blob => { cerrarCamara(); procesarImagen(blob); }, 'image/jpeg', 0.93);
}

function abrirGaleria() { cerrarCamara(); $('file-input').click(); }

function procesarDesdeArchivo(e) {
  const f = e.target.files[0];
  if (!f) return;
  procesarImagen(f);
  e.target.value = '';
}

// ══════════════════════════════════════════════════
// GENERAR MENSAJE
// ══════════════════════════════════════════════════
let lastData = null;

async function generar() {
  const nombre   = $('nombre').value.trim();
  const capMov   = parseFloat($('cap-mov').value) || 0;
  const capHog   = parseFloat($('cap-hog').value) || 0;
  const capCon   = parseFloat($('cap-con').value) || 0;
  const capEfe   = parseFloat($('cap-efe').value) || 0;
  const firmante = $('firmante').value.trim() || 'Marcos Vladimir';
  const telefono = $('telefono').value.trim().replace(/\D/g,'');

  if (!nombre) { alert('Por favor ingresa el nombre del cliente.'); $('nombre').focus(); return; }

  const prods = {
    moto:         mejor(CAT.movilidad,    capMov),
    hogar:        mejor(CAT.hogar,        capHog),
    conectividad: mejor(CAT.conectividad, capCon),
    efectivo:     mejor(CAT.efectivo,     capEfe),
  };
  const caps = { capMov, capHog, capCon, capEfe };
  lastData = { nombre, prods, caps, firmante, telefono };

  $('empty-state').style.display = 'none';
  const res = $('resultado');
  res.style.display = 'flex';
  res.style.flexDirection = 'column';

  renderProds(prods);
  mostrarMsg(generarMensaje(lastData), telefono);
  guardarNombre(nombre);
  res.classList.add('anim');
}

function regen() {
  if (!lastData) return;
  mostrarMsg(generarMensaje(lastData), lastData.telefono);
}

function mostrarMsg(msg, tel) {
  const el = $('msg-text');
  el.textContent = msg;
  el.classList.add('visible');
  $('char-c').textContent = `${msg.length} car.`;
  const num = tel.length >= 10 ? (tel.startsWith('52') ? tel : `52${tel}`) : '';
  $('btn-wa').href = num
    ? `https://wa.me/${num}?text=${encodeURIComponent(msg)}`
    : `https://wa.me/?text=${encodeURIComponent(msg)}`;
}

function generarMensaje({ nombre, prods, caps, firmante }) {
  const pn = nombre.split(' ')[0];
  const idx = Math.floor(Math.random() * 3);

  const saludos = [
    `Hola, buen dia ${pn}.`,
    `Buenas tardes ${pn}, espero que se encuentre bien.`,
    `Hola ${pn}, que tal, espero este teniendo un buen dia.`,
  ];
  const intros = [
    `Le escribe *${firmante}* de *Elektra Kalleres*. Revise su expediente y tiene *credito disponible en varias categorias*, algo que no todos los clientes tienen activo al mismo tiempo.`,
    `Soy *${firmante}*, de *Elektra Kalleres*. Revise su perfil hoy y me da mucho gusto informarle que cuenta con *credito disponible en diferentes categorias*. No queria que esta oportunidad pasara sin avisarle.`,
    `Le contacta *${firmante}* de *Elektra Kalleres*. Estuve revisando su cuenta y vi que tiene *credito autorizado en varias categorias*. Son condiciones que no siempre estan disponibles, por eso me parecio importante avisarle.`,
  ];
  const cierres = [
    `Los montos exactos y condiciones completas se los puedo dar directamente en sucursal o aqui por este medio. Estas condiciones estan vigentes por ahora, me gustaria que las aprovechara antes de que cambien.`,
    `Los detalles completos de montos y plazos se los doy en sucursal o con gusto lo atiendo por aqui. Le aviso porque este tipo de disponibilidad no siempre se mantiene igual.`,
    `Si le interesa saber mas o quiere que le detalle los plazos, aqui estoy o puede pasar a la sucursal cuando le quede bien. Vale la pena que lo vea pronto.`,
  ];

  const lineas = [saludos[idx], '', intros[idx], '', 'Esto es lo que podria llevarse *sin dar ni un peso de enganche*:', ''];

  const cats = [
    [prods.moto,         caps.capMov, false],
    [prods.hogar,        caps.capHog, false],
    [prods.conectividad, caps.capCon, false],
    [prods.efectivo,     caps.capEfe, true],
  ];
  cats.forEach(([prod, cap, esEfectivo]) => {
    if (!prod || cap <= 0) return;
    const ap = Math.ceil(prod.a / 50) * 50;
    const label = esEfectivo ? `Prestamo en efectivo de ${prod.n}` : prod.n;
    lineas.push(`- *${label}* — pagos semanales de alrededor de $${ap} pesos.`);
  });

  lineas.push('', cierres[idx], '', 'Puede visitarnos cuando guste:', MAPS_URL, '', `*${firmante}*`, 'Elektra Kalleres');
  return lineas.join('\n');
}

// ══════════════════════════════════════════════════
// RENDER TARJETAS
// ══════════════════════════════════════════════════
function renderProds(prods) {
  const scroll = $('prod-scroll');
  scroll.innerHTML = '';
  const cfg = {
    moto:{l:'MOVILIDAD',star:true}, hogar:{l:'HOGAR',star:false},
    conectividad:{l:'CONECTIVIDAD',star:false}, efectivo:{l:'EFECTIVO',star:false}
  };
  Object.entries(prods).forEach(([k,p]) => {
    if (!p) return;
    const {l,star} = cfg[k];
    const c = document.createElement('div');
    c.className = `prod-card${star?' estrella':''}`;
    c.innerHTML = `${star?'<span class="estrella-badge">ESTRELLA</span>':''}
      <div class="prod-tipo">${l}</div>
      <div class="prod-nombre">${p.n}</div>
      <div class="prod-sub">${p.t}</div>`;
    scroll.appendChild(c);
  });
  const b = document.createElement('div');
  b.className = 'prod-card bonus';
  b.innerHTML = `<div class="prod-tipo">VENTAJA</div><div class="prod-nombre">$0 Enganche</div>
    <div class="prod-sub">Sin dinero inicial</div>
    <div style="font-size:12px;color:var(--rojo);font-weight:700;margin-top:4px">Aparta HOY</div>`;
  scroll.appendChild(b);
}

// ══════════════════════════════════════════════════
// HISTORIAL Y UTILS
// ══════════════════════════════════════════════════
function guardarNombre(n) {
  let h = JSON.parse(sessionStorage.getItem('h')||'[]');
  if (!h.includes(n)) { h=[n,...h].slice(0,5); sessionStorage.setItem('h',JSON.stringify(h)); }
  renderChips();
}
function renderChips() {
  const h = JSON.parse(sessionStorage.getItem('h')||'[]');
  const c = $('chips'); c.innerHTML='';
  h.forEach(n => {
    const b = document.createElement('button');
    b.className='chip'; b.textContent=n;
    b.onclick=()=>{ $('nombre').value=n; };
    c.appendChild(b);
  });
}
function copiar() {
  const txt = $('msg-text').textContent;
  if (!txt) return;
  const ok = () => {
    const b=$('btn-copy'); b.textContent='Copiado!'; b.classList.add('ok');
    setTimeout(()=>{ b.textContent='Copiar'; b.classList.remove('ok'); }, 2000);
  };
  navigator.clipboard ? navigator.clipboard.writeText(txt).then(ok) : (() => {
    const ta=document.createElement('textarea'); ta.value=txt;
    document.body.appendChild(ta); ta.select();
    document.execCommand('copy'); document.body.removeChild(ta); ok();
  })();
}
document.addEventListener('keydown', e => {
  if (e.key==='Enter' && !e.shiftKey && document.activeElement.tagName==='INPUT') generar();
});
renderChips();
</script>
</body>
</html>"""


@app.route('/')
def index():
    return render_template_string(HTML)


if __name__ == '__main__':
    print("\n🚀 VendePro MV corriendo en http://localhost:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)