(() => {
  const fileInput = document.getElementById('file')
  const uploadBtn = document.getElementById('uploadBtn')
  const result = document.getElementById('result')
  const predLabel = document.getElementById('predLabel')
  const probs = document.getElementById('probs')
  const player = document.getElementById('player')

  fileInput.addEventListener('change', () => {
    uploadBtn.disabled = !fileInput.files.length
  })

  uploadBtn.addEventListener('click', async () => {
    if (!fileInput.files.length) return
    uploadBtn.disabled = true
    uploadBtn.textContent = 'Uploading...'
    const fd = new FormData()
    fd.append('file', fileInput.files[0])

    try {
      const res = await fetch('/predict_api', { method: 'POST', body: fd })
      const j = await res.json()
      if (j.error) throw new Error(j.error)

      predLabel.textContent = j.label || '—'
      // show audio playback
      const blob = fileInput.files[0]
      player.src = URL.createObjectURL(blob)
      result.classList.remove('hidden')

      probs.innerHTML = ''
      if (j.probs) {
        j.probs.forEach(p => {
          const row = document.createElement('div')
          row.className = 'prob'
          const name = document.createElement('div')
          name.textContent = p.label
          name.style.width = '90px'
          const bar = document.createElement('div')
          bar.className = 'bar'
          const inner = document.createElement('i')
          inner.style.width = Math.round(p.score * 100) + '%'
          bar.appendChild(inner)
          const score = document.createElement('div')
          score.textContent = (p.score*100).toFixed(1)+'%'
          score.style.width = '60px'
          row.appendChild(name)
          row.appendChild(bar)
          row.appendChild(score)
          probs.appendChild(row)
        })
      }
    } catch (err) {
      alert('Prediction failed: ' + err.message)
    } finally {
      uploadBtn.disabled = false
      uploadBtn.textContent = 'Upload & Predict'
    }
  })
})();
