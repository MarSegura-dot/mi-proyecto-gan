import sys
import os
import pickle
import numpy as np
from PIL import Image
import io
import base64
from flask import Flask, request, jsonify, send_file
import threading
from uuid import uuid4
import time
from flask_cors import CORS

try:
    from interfacegan.models.stylegan_generator import StyleGANGenerator
    import interfacegan.models.model_settings as ig_settings
except Exception:
    StyleGANGenerator = None
    ig_settings = None

app = Flask(__name__, static_folder='.', static_url_path='')
@app.route('/')
def home():
    return send_file('index.html')

@app.route('/style.css')
def style():
    return send_file('style.css')

@app.route('/app.js')
def js():
    return send_file('app.js')

CORS(app)

# PyTorch / StyleGAN2-ADA (opcional)
torch = None
legacy = None
torch_device = None
G_torch = None
try:
    import torch as _torch
    torch = _torch
    # Intentar importar módulos de NVLabs stylegan2-ada-pytorch si existen
    def _try_import_legacy():
        global legacy
        # a) import directo
        try:
            from legacy import load_network_pkl as _load_network_pkl  # type: ignore
            legacy = type('L', (), {'load_network_pkl': _load_network_pkl})
            return True
        except Exception:
            pass
        try:
            from stylegan2_ada_pytorch.legacy import load_network_pkl as _load_network_pkl  # type: ignore
            legacy = type('L', (), {'load_network_pkl': _load_network_pkl})
            return True
        except Exception:
            pass
        # b) probar agregando rutas locales comunes
        for candidate in ("stylegan2-ada-pytorch", "stylegan2_ada_pytorch"):
            local_path = os.path.join(os.path.dirname(__file__), candidate)
            if os.path.isdir(local_path) and local_path not in sys.path:
                sys.path.insert(0, local_path)
                try:
                    from legacy import load_network_pkl as _load_network_pkl  # type: ignore
                    legacy = type('L', (), {'load_network_pkl': _load_network_pkl})
                    return True
                except Exception:
                    pass
                try:
                    from stylegan2_ada_pytorch.legacy import load_network_pkl as _load_network_pkl  # type: ignore
                    legacy = type('L', (), {'load_network_pkl': _load_network_pkl})
                    return True
                except Exception:
                    pass
        legacy = None
        return False

    _try_import_legacy()
except Exception:
    torch = None

# Intento de import de dnnlib (StyleGAN2 - TF 1.x)
try:
    import dnnlib
    import dnnlib.tflib as tflib
except Exception as e:
    dnnlib = None
    tflib = None
    print(f"Aviso: no se pudo importar dnnlib/tflib: {e}")

BASE_DIR = os.path.dirname(__file__)

MODEL_PKL = "stylegan2-ffhq-config-f.pkl"              # TensorFlow (antiguo)
MODEL_PKL_TORCH = "ffhq-512-avg-tpurun1.pkl"           # StyleGAN2-ADA (PyTorch)
INTERFACEGAN_MODEL_NAME = "stylegan_ffhq"
INTERFACEGAN_PTH = os.path.join(
    BASE_DIR, "interfacegan", "models", "pretrain", f"{INTERFACEGAN_MODEL_NAME}.pth"
)

BOUNDARY_FILES = {
    "z": {
        "edad": "stylegan_ffhq_age_boundary.npy",
        "sonrisa": "stylegan_ffhq_smile_boundary.npy",
        "lentes": "stylegan_ffhq_eyeglasses_boundary.npy",
    },
    "w": {
        "edad": "stylegan_ffhq_age_w_boundary.npy",
        "sonrisa": "stylegan_ffhq_smile_w_boundary.npy",
        "lentes": "stylegan_ffhq_eyeglasses_w_boundary.npy",
    },
}

Gs_global = None  # TF1
attr_vectors = {"z": {}, "w": {}}
degraded_mode = False  # Si True, devolvemos ruido para probar UI
use_torch = False      # True cuando cargamos el generador PyTorch
interfacegan_generator = None
backend_label = "demo"
# Ganancia por atributo para controlar la intensidad del efecto
ATTRIBUTE_GAIN = {
    "edad": 1.0,
    "sonrisa": 1.2,
    "lentes": 1.5,
}

# Cola de trabajos simples en memoria
JOBS = {}
JOBS_LOCK = threading.Lock()


def _load_pickle_model(model_path):
    with open(model_path, "rb") as f:
        try:
            G, D, Gs = pickle.load(f, encoding="latin1")
        except TypeError:
            G, D, Gs = pickle.load(f)
    return Gs


def _load_vectors():
    out = {"z": {}, "w": {}}
    missing = []
    for space, mapping in BOUNDARY_FILES.items():
        for attr_name, path in mapping.items():
            if not os.path.exists(path):
                missing.append(path)
                continue
            try:
                v = np.load(path).astype(np.float32).reshape(1, -1)
            except Exception as exc:
                print(f"No se pudo cargar {path}: {exc}")
                continue
            out[space][attr_name] = v
    if missing:
        print("Aviso: faltan vectores:", ", ".join(missing))
    return out


def _current_vector_space():
    if interfacegan_generator is not None:
        return "w"
    if use_torch and G_torch is not None:
        return "w"
    if Gs_global is not None:
        return "z"
    return None


def _match_vector(vec: np.ndarray, target_dim: int) -> np.ndarray:
    """Recorta o rellena el vector de atributos para coincidir con target_dim."""
    if vec.shape[1] == target_dim:
        return vec
    if vec.shape[1] > target_dim:
        return vec[:, :target_dim]
    pad = np.zeros((1, target_dim - vec.shape[1]), dtype=np.float32)
    return np.concatenate([vec, pad], axis=1)


def _apply_numpy_vectors(latent: np.ndarray, atributos, space: str) -> np.ndarray:
    """Aplica atributos sobre un array numpy (Z, W o W+)."""
    vectors = attr_vectors.get(space) or {}
    if not vectors or not atributos:
        return latent
    out = latent.copy()
    target_dim = out.shape[-1]
    for name, value in atributos.items():
        if not value:
            continue
        vec = vectors.get(name)
        if vec is None:
            continue
        vec_use = _match_vector(vec, target_dim)
        gain = ATTRIBUTE_GAIN.get(name, 1.0)
        if out.ndim == 2:
            out = out + (float(value) * gain) * vec_use
        else:
            vec_use = vec_use.reshape(1, 1, target_dim)
            out = out + (float(value) * gain) * vec_use
    return out


def initialize():
    global Gs_global, attr_vectors, degraded_mode, use_torch, G_torch, torch_device, interfacegan_generator, backend_label
    attr_vectors = _load_vectors()
    degraded_mode = False
    backend_label = "demo"
    interfacegan_generator = None
    use_torch = False
    Gs_global = None
    G_torch = None

    try:
        if StyleGANGenerator is not None and os.path.exists(INTERFACEGAN_PTH):
            try:
                if ig_settings is not None:
                    ig_settings.USE_CUDA = bool(torch and torch.cuda.is_available())
                    ig_settings.MAX_IMAGES_ON_DEVICE = 1
                print(f"Cargando StyleGAN (InterfaceGAN) desde {INTERFACEGAN_PTH} ...")
                interfacegan_generator = StyleGANGenerator(INTERFACEGAN_MODEL_NAME)
                backend_label = "stylegan_ffhq_pth"
                return
            except Exception as exc:
                interfacegan_generator = None
                print(f"No se pudo usar InterfaceGAN: {exc}")

        if torch is not None and legacy is not None and os.path.exists(MODEL_PKL_TORCH):
            torch_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            try:
                torch.set_grad_enabled(False)
                max_threads = max(1, min(4, (os.cpu_count() or 1)))
                if hasattr(torch, 'set_num_threads'):
                    torch.set_num_threads(max_threads)
                if hasattr(torch, 'set_num_interop_threads'):
                    torch.set_num_interop_threads(max_threads)
                try:
                    import torch.backends.mkldnn as mkldnn  # type: ignore
                    mkldnn.enabled = True
                except Exception:
                    pass
            except Exception:
                pass
            print(f"Cargando StyleGAN2-ADA (PyTorch) desde {MODEL_PKL_TORCH} en {torch_device} ...")
            with open(MODEL_PKL_TORCH, 'rb') as f:
                data = legacy.load_network_pkl(f)
                G_torch = data.get('G_ema') or data.get('G')
                if G_torch is None:
                    raise RuntimeError('No se encontró G/G_ema en el .pkl de PyTorch')
                G_torch = G_torch.to(torch_device).eval()
            print("Modelo PyTorch cargado.")
            use_torch = True
            backend_label = "stylegan2ada_pkl"
            return

        if dnnlib is None or tflib is None:
            raise RuntimeError("dnnlib/tflib no disponible y modelo PyTorch ausente")
        print("Inicializando TensorFlow 1.x ...")
        tflib.init_tf()
        if not os.path.exists(MODEL_PKL):
            raise FileNotFoundError(f"No se encuentra {MODEL_PKL}")
        print("Cargando StyleGAN2 (TensorFlow) .pkl ...")
        Gs_global = _load_pickle_model(MODEL_PKL)
        print("Modelo TF cargado.")
        backend_label = "stylegan_tf_pkl"
        use_torch = False
    except Exception as e:
        print(f"[MODO DEMO] No se pudo cargar el modelo real: {e}")
        print("El endpoint funcionara pero devolvera imagenes de ruido para probar el front.")
        degraded_mode = True
        backend_label = "demo"


def _combine_latent(z, atributos):
    z_edit = z.copy()
    vectors = attr_vectors.get("z") or {}
    for name, value in atributos.items():
        if not value:
            continue
        vec = vectors.get(name)
        if vec is None:
            continue
        vec_use = _match_vector(vec, z.shape[1])
        gain = ATTRIBUTE_GAIN.get(name, 1.0)
        z_edit = z_edit + (float(value) * gain) * vec_use
    return z_edit


def _combine_w(w_tensor, atributos):
    """Aplica los atributos en el espacio W/W+."""
    if not atributos:
        return w_tensor
    vectors = attr_vectors.get("w") or {}
    w_np = w_tensor.detach().cpu().numpy()
    target_dim = w_np.shape[2]
    for name, value in atributos.items():
        if not value:
            continue
        vec = vectors.get(name)
        if vec is None:
            continue
        vec_use = _match_vector(vec, target_dim)  # (1, target_dim)
        vec_use = vec_use.reshape(1, 1, target_dim)
        gain = ATTRIBUTE_GAIN.get(name, 1.0)
        w_np = w_np + (float(value) * gain) * vec_use
    return torch.from_numpy(w_np).to(w_tensor.device)


def generate_image(atributos):
    # Ruta StyleGAN original (.pth) vía InterfaceGAN
    if interfacegan_generator is not None and not degraded_mode:
        latent_z = interfacegan_generator.easy_sample(1, latent_space_type='Z')
        z_tensor = torch.from_numpy(latent_z).type(torch.FloatTensor).to(interfacegan_generator.run_device)
        with torch.no_grad():
            w_tensor = interfacegan_generator.model.mapping(z_tensor)
        latent_w = interfacegan_generator.get_value(w_tensor)
        latent_w = _apply_numpy_vectors(latent_w, atributos, "w")
        outputs = interfacegan_generator.easy_synthesize(latent_w, latent_space_type='W')
        img = outputs['image'][0]
        try:
            from PIL import Image as _PILImage
            _RESAMPLE = getattr(_PILImage, 'Resampling', _PILImage).LANCZOS
        except Exception:
            _RESAMPLE = Image.LANCZOS if hasattr(Image, 'LANCZOS') else Image.BICUBIC
        return Image.fromarray(img, 'RGB').resize((256, 256), _RESAMPLE)

    # Ruta PyTorch
    if use_torch and not degraded_mode and G_torch is not None and torch is not None:
        z_dim = int(getattr(G_torch, 'z_dim', 512))
        z = np.random.randn(1, z_dim).astype(np.float32)
        c_dim = int(getattr(G_torch, 'c_dim', 0))
        c = torch.zeros([1, c_dim], device=torch_device)
        with torch.no_grad():
            t0 = time.time()
            z_t = torch.from_numpy(z).to(torch_device)
            w = G_torch.mapping(z_t, c, truncation_psi=0.7)
            w = _combine_w(w, atributos)
            img_t = G_torch.synthesis(w, noise_mode='const')  # NCHW, [-1,1]
            t1 = time.time()
            img_t = (img_t.clamp(-1, 1) + 1) * 127.5
            img = img_t.permute(0, 2, 3, 1).byte().cpu().numpy()[0]
            t2 = time.time()
            print(f"Torch forward={int((t1-t0)*1000)}ms post={int((t2-t1)*1000)}ms")
        try:
            from PIL import Image as _PILImage
            _RESAMPLE = getattr(_PILImage, 'Resampling', _PILImage).LANCZOS
        except Exception:
            _RESAMPLE = Image.LANCZOS if hasattr(Image, 'LANCZOS') else Image.BICUBIC
        img_pil = Image.fromarray(img, 'RGB').resize((256, 256), _RESAMPLE)
        return img_pil

    # Ruta TensorFlow
    if not degraded_mode and Gs_global is not None:
        rnd = np.random.RandomState()
        z = rnd.randn(1, Gs_global.input_shape[1]).astype(np.float32)
        z_edit = _combine_latent(z, atributos)
        fmt = dict(func=tflib.convert_images_to_uint8, nchw_to_nhwc=True)
        images = Gs_global.run(z_edit, None, truncation_psi=0.7, randomize_noise=True, output_transform=fmt)
        try:
            from PIL import Image as _PILImage
            _RESAMPLE = getattr(_PILImage, 'Resampling', _PILImage).LANCZOS
        except Exception:
            _RESAMPLE = Image.LANCZOS if hasattr(Image, 'LANCZOS') else Image.BICUBIC
        img = Image.fromarray(images[0], "RGB").resize((256, 256), _RESAMPLE)
        return img

    # Modo demo
    arr = (np.random.rand(256, 256, 3) * 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def pil_to_base64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# Flask 3.x ya no expone before_first_request en el objeto app.
# La inicialización se realiza en el bloque __main__ más abajo.


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "degraded": degraded_mode,
        "model": bool(interfacegan_generator or Gs_global or G_torch),
        "backend": backend_label,
        "vector_space": _current_vector_space(),
        "vectors": {k: list(v.keys()) for k, v in attr_vectors.items() if v}
    })


@app.route('/generate', methods=['POST'])
def handle_generation():
    data = request.get_json(silent=True) or {}
    atributos = {
        "edad": float(data.get('edadValue', 0)),
        "sonrisa": float(data.get('sonrisaValue', 0)),
        "lentes": float(data.get('lentesValue', 0))
    }
    t0 = time.time()
    print(f"Generando -> edad={atributos['edad']} sonrisa={atributos['sonrisa']} lentes={atributos['lentes']}")
    img_pil = generate_image(atributos)
    elapsed = int((time.time() - t0) * 1000)
    img_str = pil_to_base64(img_pil)
    print(f"Listo -> backend={backend_label} tiempo={elapsed}ms tam={len(img_str)}b64")
    return jsonify({"status": "success", "degraded": degraded_mode, "backend": backend_label, "elapsed_ms": elapsed, "image_base64": img_str})


def _run_job(job_id, atributos):
    try:
        t0 = time.time()
        img_pil = generate_image(atributos)
        buf = io.BytesIO()
        img_pil.save(buf, format='PNG')
        data = buf.getvalue()
        with JOBS_LOCK:
            job = JOBS.get(job_id, {})
            job.update({
                'status': 'done',
                'bytes': data,
                'elapsed_ms': int((time.time() - t0) * 1000),
                'backend': backend_label
            })
            JOBS[job_id] = job
        print(f"[JOB {job_id}] listo -> bytes={len(data)} elapsed={JOBS[job_id]['elapsed_ms']}ms")
    except Exception as e:
        with JOBS_LOCK:
            job = JOBS.get(job_id, {})
            job.update({'status': 'error', 'error': str(e)})
            JOBS[job_id] = job
        print(f"[JOB {job_id}] error: {e}")


@app.route('/start_job', methods=['POST'])
def start_job():
    data = request.get_json(silent=True) or {}
    atributos = {
        "edad": float(data.get('edadValue', 0)),
        "sonrisa": float(data.get('sonrisaValue', 0)),
        "lentes": float(data.get('lentesValue', 0))
    }
    job_id = uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {'status': 'pending', 'started_at': time.time()}
    th = threading.Thread(target=_run_job, args=(job_id, atributos), daemon=True)
    th.start()
    print(f"[JOB {job_id}] iniciado")
    return jsonify({"job_id": job_id, "status": "pending"})


@app.route('/job_status/<job_id>', methods=['GET'])
def job_status(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"status": "not_found"}), 404
        out = {k: v for k, v in job.items() if k != 'bytes'}
        out['now'] = time.time()
        return jsonify(out)


@app.route('/job_result_png/<job_id>', methods=['GET'])
def job_result_png(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"status": "not_found"}), 404
        if job.get('status') != 'done' or 'bytes' not in job:
            return jsonify({"status": job.get('status', 'pending')}), 202
        data = job['bytes']
    return send_file(io.BytesIO(data), mimetype='image/png')

@app.route('/generate_png', methods=['POST'])
def handle_generation_png():
    data = request.get_json(silent=True) or {}
    atributos = {
        "edad": float(data.get('edadValue', 0)),
        "sonrisa": float(data.get('sonrisaValue', 0)),
        "lentes": float(data.get('lentesValue', 0))
    }
    t0 = time.time()
    print(f"[PNG] Generando -> edad={atributos['edad']} sonrisa={atributos['sonrisa']} lentes={atributos['lentes']}")
    img_pil = generate_image(atributos)
    elapsed = int((time.time() - t0) * 1000)
    buf = io.BytesIO()
    img_pil.save(buf, format='PNG')
    buf.seek(0)
    print(f"[PNG] Listo -> backend={backend_label} tiempo={elapsed}ms bytes={buf.getbuffer().nbytes}")
    return send_file(buf, mimetype='image/png')


if __name__ == '__main__':
    initialize()
    if degraded_mode:
        print("Servidor en modo DEMO (sin modelo real).")
    print("Escuchando en http://127.0.0.1:5000")
    app.run(debug=False, host='0.0.0.0', port=5000)
