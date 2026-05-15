# Backend InterfaceGAN

1. Descarga el checkpoint oficial stylegan_ffhq.pth desde el repositorio de InterFaceGAN (o usa el enlace del cuaderno de Colab) y colócalo en interfacegan/models/pretrain/stylegan_ffhq.pth.
2. Si el archivo existe al iniciar pp.py, el servidor usará el generador original de InterFaceGAN y aplicará los límites semánticos en el espacio W. Caso contrario, intentará usar fhq-512-avg-tpurun1.pkl (StyleGAN2-ADA) y como último recurso stylegan2-ffhq-config-f.pkl (TensorFlow).
3. Asegúrate de conservar los archivos stylegan_ffhq_*_boundary.npy (tanto las variantes normales como las _w). El backend selecciona automáticamente el tipo correcto según el generador activo.
4. Ejecuta python app.py (o lask run) desde la raíz del proyecto una vez que el checkpoint esté en su lugar. Consulta http://127.0.0.1:5000/health para verificar ackend y ector_space.
