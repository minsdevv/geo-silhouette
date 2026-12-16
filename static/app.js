const $ = selector => document.querySelector(selector)
const form = $('form'), file = form.elements.video, video = $('video')
const note = $('#status'), bar = $('progress'), link = $('a')
const cacheControls = $('#cache-controls'), cacheList = $('#frame-cache')
let source
let caches = []

function show(url, caption, image = false) {
  video.pause()
  video.hidden = image
  $('img').hidden = !image
  if (image) $('img').src = url
  else {
    video.removeAttribute('poster')
    video.src = url
  }
  setText($('#caption'), caption)
  link.hidden = true
}

file.onchange = () => {
  const input = file.files[0]
  if (!input) return
  file.setCustomValidity(input.size > 500 * 1024 ** 2 ? t('limit') : '')
  if (!file.reportValidity()) return
  if (source) URL.revokeObjectURL(source)
  source = URL.createObjectURL(input)
  show(source, 'source')
  delete $('#filename').dataset.text
  $('#filename').textContent = input.name
  duration = null
  setText($('#info'), 'change')
  note.className = ''
  setText(note, 'tip')
  form.elements.start.value = 0
  video.onloadedmetadata = () => {
    if (video.src !== source || !Number.isFinite(video.duration)) return
    duration = video.duration
    setText($('#info'), 'change')
    form.elements.length.value = Math.max(.1, Math.min(5, video.duration))
  }
}

async function refreshCaches() {
  const res = await fetch('/frame-caches')
  if (!res.ok) return
  caches = (await res.json()).caches
  updateCacheOptions()
}

function updateCacheOptions() {
  const selected = cacheList.value
  cacheList.replaceChildren(...caches.map(({key, created, count, fps}) => {
    const date = new Date(created).toLocaleString(language.value)
    return new Option(date + ' · ' + count + ' ' + t('frameUnit') + ' · ' + Number(fps.toFixed(2)) + ' fps', key)
  }))
  if (caches.some(item => item.key === selected)) cacheList.value = selected
  cacheControls.hidden = !caches.length
}

async function runJob(url, data, image, label) {
  for (const fieldset of form.querySelectorAll('fieldset')) fieldset.disabled = true
  video.pause()
  note.className = ''
  setText(note, label)
  bar.hidden = false
  bar.removeAttribute('value')
  try {
    const response = await fetch(url, {method:'POST', headers:{'X-Studio':'local'}, body:data})
    const job = await response.json()
    if (!response.ok) throw Error(job.error || 'range')
    const path = '/jobs/' + job.key
    while (true) {
      await new Promise(resolve => setTimeout(resolve, 900))
      const status = await (await fetch(path)).json()
      if (status.error) throw Error(status.error)
      if (status.ready) break
      setText(note, status.message, status.done ? status.done + "/" + status.total : "")
      if (status.percent) bar.value = status.percent
    }
    show(path + '/result', image ? 'preview' : 'result', image)
    link.href = path + '/result?download'
    setText(link, image ? 'png' : 'mp4')
    link.hidden = false
    setText(note, 'done')
    $('article').scrollIntoView({behavior:'smooth', block:'nearest'})
  } catch (error) {
    note.className = 'error'
    setText(note, Object.hasOwn(messages.en, error.message) ? error.message : 'network')
  } finally {
    for (const fieldset of form.querySelectorAll('fieldset')) fieldset.disabled = false
    bar.hidden = true
    refreshCaches().catch(() => {})
  }
}

form.onsubmit = event => {
  event.preventDefault()
  const data = new FormData(form)
  const kind = event.submitter.value
  data.set('kind', kind)
  runJob('/jobs', data, kind === 'image', 'reading')
}

$('#export-cache').onclick = () => {
  if (cacheList.value) runJob('/frame-caches/' + cacheList.value + '/export', undefined, false, 'encoding')
}

const language = $('#language')
let duration = null
const t = key => messages[language.value][key] ?? messages.en[key]
function setText(element, key, suffix = '') {
  element.dataset.text = key
  element.dataset.suffix = suffix
  let text = t(key)
  if (key === 'change' && duration !== null) {
    text = duration.toLocaleString(language.value, {
      style: 'unit', unit: 'second', maximumFractionDigits: 1
    }) + ' · ' + text
  }
  element.textContent = text + (suffix ? ' ' + suffix : '')
}

function translate() {
  const locale = language.value
  document.documentElement.lang = locale
  document.title = 'Geo Silhouette · ' + t('heading')
  const regions = new Intl.DisplayNames([locale], {type:'region'})
  const codes = {VNM:'VN', JPN:'JP', KOR:'KR', ITA:'IT', PHL:'PH'}
  for (const option of form.elements.country.options) {
    option.textContent = regions.of(codes[option.value])
  }
  document.querySelectorAll('[data-text]').forEach(element => {
    const {text, suffix} = element.dataset
    setText(element, text, text === 'sample' ? '· ' + regions.of('JP') : suffix)
  })
  form.elements.title.placeholder = t('placeholder')
  $('img').alt = t('preview')
  updateCacheOptions()
  if (file.validity.customError) file.setCustomValidity(t('limit'))
}

for (const [code, strings] of Object.entries(messages)) {
  language.add(new Option(strings.name, code))
}
let saved
try { saved = localStorage.getItem('geo-language') } catch {}
language.value = [saved, ...navigator.languages].filter(Boolean)
  .map(code => code.split('-')[0]).find(code => Object.hasOwn(messages, code)) || 'en'
language.onchange = () => {
  translate()
  try { localStorage.setItem('geo-language', language.value) } catch {}
}
translate()
refreshCaches().catch(() => {})
