document.addEventListener('DOMContentLoaded', () => {
  const generateButton = document.getElementById('generate-button');
  const generatedImage = document.getElementById('generated-image');
  const loadingSpinner = document.getElementById('loading-spinner');

  const toggleState = {
    edad: -2,
    sonrisa: -2,
    lentes: -2,
  };

  document.querySelectorAll('.toggle-buttons').forEach(group => {
    const attr = group.dataset.target;
    group.addEventListener('click', ev => {
      const btn = ev.target.closest('button[data-value]');
      if (!btn) return;
      group.querySelectorAll('button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      toggleState[attr] = parseFloat(btn.dataset.value);
    });
  });

  // Ajusta esta base según dónde corra tu backend
  const API_BASE = 'https://nondecaying-unperiphrastic-ryker.ngrok-free.dev';
  // app.js
  //const API_BASE = 'http://127.0.0.1:5000';
  // const API_BASE = 'https://nondecaying-…'; // deja esto comentado para producción


  // Ejemplo local:
  // const API_BASE = 'http://127.0.0.1:5000';

  const API_START = `${API_BASE}/start_job`;
  const API_JOB = id => `${API_BASE}/job_status/${id}`;
  const API_RESULT_PNG = id => `${API_BASE}/job_result_png/${id}`;


  async function fetchNewImage(ev) {
    if (ev && typeof ev.preventDefault === 'function') ev.preventDefault();
    loadingSpinner.style.display = 'block';
    generateButton.disabled = true;
    generateButton.textContent = 'Generando...';

    const payload = {
      edadValue: toggleState.edad,
      sonrisaValue: toggleState.sonrisa,
      lentesValue: toggleState.lentes,
    };

    try {
      // 1) Crear trabajo asíncrono
      const startRes = await fetch(API_START, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!startRes.ok) throw new Error(`HTTP start ${startRes.status}`);
      const { job_id } = await startRes.json();
      console.log('Job iniciado:', job_id);

      // 2) Polling de estado hasta DONE
      const t0 = Date.now();
      let status = 'pending';
      while (status === 'pending') {
        await new Promise(r => setTimeout(r, 3000));
        const st = await fetch(API_JOB(job_id));
        if (!st.ok) throw new Error(`HTTP status ${st.status}`);
        const js = await st.json();
        status = js.status;
        const elapsed = Math.floor((Date.now() - t0) / 1000);
        generateButton.textContent = `Generando... (${elapsed}s)`;
        if (status === 'error') throw new Error(js.error || 'Job error');
      }

      // 3) Descargar PNG cuando está listo
      const res = await fetch(API_RESULT_PNG(job_id));
      if (!res.ok) throw new Error(`HTTP result ${res.status}`);
      const blob = await res.blob();
      console.log('PNG recibido:', blob && blob.size, 'bytes');
      const url = URL.createObjectURL(blob);
      generatedImage.onload = () => { URL.revokeObjectURL(url); };
      generatedImage.src = url;
    } catch (err) {
      console.error('Error al generar la imagen:', err);
      alert('No se pudo generar. Verifica que app.py está corriendo y espera más tiempo si estás en CPU.');
    } finally {
      loadingSpinner.style.display = 'none';
      generateButton.disabled = false;
      generateButton.textContent = 'Generar Nueva Persona';
    }
  }

  generateButton.addEventListener('click', fetchNewImage);
});

