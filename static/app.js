'use strict';
const $ = selector => document.querySelector(selector);
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const labels = {positive:'Положительные', neutral:'Нейтральные', negative:'Отрицательные', uncertain:'Неопределённо'};
const languages = {ru:'Русский', kk:'Казахский', en:'Английский', mixed:'Смешанная речь', unknown:'Не определён'};
const state = {object:null, job:null, charts:[], busy:false, updated:null, polling:false, lastUrl:null, lastForm:null, reviews:{offset:0, total:0, rows:[]}};

async function api(path, options = {}) {
  const response = await fetch('/api' + path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Проверьте введённые данные.');
  return data;
}
const jsonRequest = (method, body) => ({method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
let retryAction = null;
function message(text = '', retry = null) {
  $('#message-text').textContent = text;
  $('#message').hidden = !text;
  retryAction = retry;
  $('#message-retry').hidden = !(text && retry);
}
function retryLast() {
  if (state.lastForm === 'import') $('#import-form').requestSubmit();
  else if (state.lastUrl) { $('#url').value = state.lastUrl; $('#link-form').requestSubmit(); }
}
$('#message-retry').addEventListener('click', () => { if (retryAction) retryAction(); });
function busy(value) {
  state.busy = value;
  $('#link-form button').disabled = value;
  $('#import-form button').disabled = value;
}
// A new submission must not leave the previous job's panel on screen, even if this one is rejected.
function resetJobView() {
  state.job = null; state.object = null; state.updated = null;
  localStorage.removeItem('ria-last-object');
  $('#progress-panel').hidden = true;
  $('#result').hidden = true;
}
function jobStarted(job) {
  state.job = job.id;
  state.object = job.object_id;
  state.updated = null;
  localStorage.setItem('ria-last-object', state.object);
  $('#result').hidden = true;
  $('#progress-panel').hidden = false;
  $('#stage').textContent = 'В очереди';
  $('#progress').value = 0;
  $('#cancel-job').hidden = false;
  poll();
}
$('#link-form').addEventListener('submit', async event => {
  event.preventDefault(); message(); resetJobView(); busy(true);
  state.lastUrl = $('#url').value.trim(); state.lastForm = 'link';
  try { jobStarted((await api('/jobs', jsonRequest('POST', {urls:[state.lastUrl]}))).jobs[0]); }
  catch (error) { message(error.message, retryLast); }
  finally { busy(false); }
});
$('#import-form').addEventListener('submit', async event => {
  event.preventDefault(); message(); resetJobView(); busy(true);
  try {
    state.lastForm = 'import';
    const job = await api('/import', {method:'POST', body:new FormData(event.target)});
    jobStarted(job); $('#import').open = false;
    $('#progress-panel').scrollIntoView({behavior:'smooth', block:'center'});
  } catch (error) { message(error.message, retryLast); }
  finally { busy(false); }
});
$('#cancel-job').addEventListener('click', async () => {
  try { await api('/jobs/' + state.job + '/cancel', {method:'POST'}); await poll(); }
  catch (error) { message(error.message); }
});
$('#refresh-result').addEventListener('click', async event => {
  event.target.disabled = true;
  try { jobStarted(await api('/objects/' + state.object + '/analyze', {method:'POST'})); }
  catch (error) { message(error.message); }
  finally { event.target.disabled = false; }
});
$('#monitor').addEventListener('change', async event => {
  const enabled = event.target.checked;
  event.target.disabled = true;
  try {
    await api('/monitors/' + state.object, jsonRequest('PUT', {interval_seconds:86400, enabled}));
    $('#monitor-status').textContent = enabled ? 'Проверка включена' : 'Проверка выключена';
  } catch (error) { event.target.checked = !enabled; message(error.message); }
  finally { event.target.disabled = false; }
});
function reviewList(rows) {
  return rows.length ? rows.map(row => `<article class="evidence"><p>${escapeHTML(row.text)}</p><small class="muted">Уверенность модели: ${row.confidence == null ? 'не определена' : Math.round(row.confidence * 100) + '%'} · ${row.likes} отметок «Нравится»</small></article>`).join('') : '<p class="muted">В этой категории пока нет текстов.</p>';
}
function aspectList(aspects, sentiment) {
  const items = Object.entries(aspects).filter(([, a]) => a.counts[sentiment]).sort((a,b) => b[1].counts[sentiment] - a[1].counts[sentiment]);
  return items.length ? items.slice(0, 6).map(([name, a]) => `<div class="aspect"><b>${escapeHTML(name)}</b> <span class="muted">· ${a.counts[sentiment]} упоминаний</span>${a.evidence.filter(e => e.sentiment === sentiment).slice(0,1).map(e => `<p>«${escapeHTML(e.text)}»</p>`).join('')}</div>`).join('') : '<p class="muted">Недостаточно уверенных упоминаний.</p>';
}
function drawCharts(stats) {
  state.charts.forEach(chart => chart.destroy());
  const colors = ['#97d9a8','#9fbce2','#ed9b90','#8d929c'];
  const values = Object.keys(labels).map(k => stats.sentiments[k]);
  Chart.defaults.color = '#a1aba8'; Chart.defaults.font.family = 'Segoe UI, Arial, sans-serif';
  state.charts = ['doughnut','bar'].map((type,index) => new Chart($(index ? '#count-chart' : '#sentiment-chart'), {
    type, data:{labels:Object.values(labels), datasets:[{data:values, backgroundColor:colors, borderWidth:0, borderRadius:type === 'bar' ? 5 : 0}]},
    options:{responsive:true, maintainAspectRatio:false, animation:false, ...(type === 'doughnut' ? {cutout:'72%'} : {indexAxis:'y', scales:{x:{beginAtZero:true, ticks:{precision:0}, grid:{color:'#303538'}},y:{grid:{display:false}}}}),
      plugins:{legend:{display:!index,position:'bottom',labels:{usePointStyle:true,boxWidth:7,padding:18,font:{size:11}}},tooltip:{callbacks:{label:context => `${context.label}: ${context.raw} (${stats.percentages[Object.keys(labels)[context.dataIndex]]}%)`}}}}
  }));
}
async function showResult(id) {
  const data = await api('/objects/' + id);
  const s = data.statistics;
  const empty = !s.total;
  $('#result-body').hidden = empty;
  $('#empty-state').hidden = !empty;
  $('#empty-advice').textContent = empty ? emptyAdvice(data.source) : '';
  state.object = id;
  localStorage.setItem('ria-last-object', id);
  $('#result').hidden = false;
  $('#result-title').textContent = data.title;
  $('#collection-note').textContent = `Сохранено ${s.total} · обработано ${s.processed}` + (data.source === 'youtube' ? (s.collection.complete ? ' · Получена доступная API выборка' : ' · Сбор ограничен квотой, лимитом или доступностью') : ' · Загруженные пользователем тексты');
  $('#statistics').innerHTML = `<div class="stat"><span>Обработано текстов</span><strong>${s.processed}</strong><small>из ${s.total} сохранённых</small></div>` + Object.entries(labels).map(([key,label]) => `<div class="stat"><span>${label}</span><strong class="${key}">${s.sentiments[key]}</strong><small>${s.percentages[key]}% выборки</small></div>`).join('');
  $('#summary').textContent = s.summary;
  $('#limitations').textContent = s.notes.join(' ');
  $('#positive-reviews').innerHTML = reviewList(s.top_positive);
  $('#negative-reviews').innerHTML = reviewList(s.top_negative);
  $('#pros').innerHTML = aspectList(s.aspects, 'positive');
  $('#cons').innerHTML = aspectList(s.aspects, 'negative');
  $('#keywords').innerHTML = Object.keys(s.keywords).map(word => `<span>${escapeHTML(word)}</span>`).join('') || '<p class="muted">Пока недостаточно слов для анализа.</p>';
  $('#keywords-note').textContent = `Ключевые слова по TF-IDF · использовано ${s.keywords_sample} текстов`;
  $('#topics').innerHTML = Object.entries(s.topics).sort((a,b) => b[1]-a[1]).slice(0,8).map(([name,n]) => `<span>${escapeHTML(name)} · ${n}</span>`).join('');
  $('#languages').innerHTML = Object.entries(s.languages).map(([lang,n]) => `<div class="language-row"><span>${escapeHTML(languages[lang] || lang)}</span><span>${n} · ${s.processed ? Math.round(n/s.processed*100) : 0}%</span></div>`).join('');
  drawCharts(s);
  loadReviews(true).catch(error => message(error.message));
  $('#monitor-panel').hidden = data.source !== 'youtube';
  if (data.source === 'youtube') {
    const monitors = await api('/monitors');
    $('#monitor').checked = !!monitors.find(m => m.object_id === id && m.enabled);
    $('#monitor-status').textContent = '';
  }
}
async function showModels() {
  const report = await api('/models');
  $('#model-note').textContent = report.note;
  const rows = report.models || [];
  if (!rows.length) { $('#models').textContent = 'Измеренные результаты появятся после подготовки моделей на сервере.'; return; }
  const number = n => n == null ? '—' : Number(n).toFixed(3);
  $('#models').innerHTML = '<div class="table-wrap"><table><thead><tr><th>Модель</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>Macro F1</th><th>Текст/с</th><th>RAM, MiB</th></tr></thead><tbody>' + rows.map(r => `<tr><td>${escapeHTML(r.name)}${r.id === report.selected ? ' · основная' : ''}</td>${['accuracy','precision','recall','macro_f1','texts_per_second','rss_mb'].map(k => `<td>${number(r.test?.[k])}</td>`).join('')}</tr>`).join('') + '</tbody></table></div>' + rows.map(r => `<details class="model-details"><summary>${escapeHTML(r.name)} — ${escapeHTML({trained:'обучена',finetuned:'дообучена',pretrained_sentiment:'готовая модель, проверена'}[r.training] || 'не подготовлена')}</summary><p>${escapeHTML(r.reason || r.training_note || '')}</p>${r.test ? `<p>RAM после оценки; пик всего процесса подготовки: ${number(r.peak_rss_mb)} MiB. Строки матрицы — истинные классы, столбцы — предсказания.</p><pre>${escapeHTML(JSON.stringify({classes:r.test.labels,confusion_matrix:r.test.confusion_matrix,per_language:r.test.per_language},null,2))}</pre>` : ''}</details>`).join('');
}
async function poll() {
  if (state.polling) return;
  state.polling = true;
  try {
    const [objects,jobs] = await Promise.all([api('/objects'),api('/jobs')]);
    $('#saved-count').textContent = objects.length ? `· ${objects.length}` : '';
    $('#history').innerHTML = objects.length ? objects.map(o => `<div class="history-row"><div><button class="history-open" data-open="${o.id}">${escapeHTML(o.title)}</button><div class="muted">${new Date(o.updated * 1000).toLocaleDateString('ru-RU')} · ${o.texts} текстов · ${escapeHTML({completed:'Готово',partial:'Готово с ограничениями',queued:'В очереди',running:'Обработка',failed:'Ошибка',cancelled:'Отменено'}[o.status] || 'Нет анализа')}</div></div><button class="quiet" data-delete="${o.id}" aria-label="Удалить ${escapeHTML(o.title)}">Удалить</button></div>`).join('') : '<p class="muted">Здесь появятся ваши результаты.</p>';
    if (!state.object) {
      const saved = localStorage.getItem('ria-last-object');
      if (objects.some(o => o.id === saved)) state.object = saved;
    }
    const job = jobs.find(j => j.object_id === state.object);
    if (job) {
      state.job = job.id;
      const active = ['queued','running'].includes(job.status);
      $('#progress-panel').hidden = !active;
      $('#stage').textContent = job.stage;
      $('#progress').value = job.progress;
      if (!active && state.updated !== job.id + job.status) {
        if (job.error) message(job.error, state.lastUrl ? retryLast : null);
        await showResult(job.object_id);
        state.updated = job.id + job.status;
      }
    } else if (state.object && objects.some(o => o.id === state.object) && state.updated !== 'stored-' + state.object) {
      await showResult(state.object);
      state.updated = 'stored-' + state.object;
    }
  } catch (error) { message(error.message); }
  finally { state.polling = false; }
}
$('#history').addEventListener('click', async event => {
  const button = event.target.closest('button');
  if (!button) return;
  try {
    if (button.dataset.open) {
      state.object = button.dataset.open; state.updated = null;
      await poll(); $('#result').scrollIntoView({behavior:'smooth'});
    } else if (button.dataset.delete) {
      await api('/objects/' + button.dataset.delete, {method:'DELETE'});
      if (button.dataset.delete === state.object) {
        state.object = null; state.updated = null; $('#result').hidden = true;
        $('#progress-panel').hidden = true; localStorage.removeItem('ria-last-object');
      }
      await poll();
    }
  } catch (error) { message(error.message); }
});
// ---- Recognised platform hint under the link field ----
let detectTimer = null;
$('#url').addEventListener('input', () => {
  clearTimeout(detectTimer);
  const value = $('#url').value.trim();
  if (!value) { $('#detect-hint').textContent = ''; return; }
  detectTimer = setTimeout(async () => {
    try {
      const d = await api('/detect?url=' + encodeURIComponent(value));
      $('#detect-hint').textContent = d.mode === 'api' ? `${d.name}: соберём через API.` : `${d.name}: ${d.reason}`;
    } catch (error) {
      $('#detect-hint').textContent = error.message;
    }
  }, 400);
});
// ---- Clickable platform chips ----
document.querySelectorAll('.chip[data-example]').forEach(chip => chip.addEventListener('click', () => {
  const input = $('#url');
  input.value = chip.dataset.example;
  input.dispatchEvent(new Event('input'));
  input.focus();
}));
document.querySelector('[data-open-import]').addEventListener('click', () => {
  $('#import').open = true;
  $('#import').scrollIntoView({behavior:'smooth', block:'center'});
  $('#import-file').focus();
});
// ---- Empty result ----
function emptyAdvice(source) {
  if (source === 'youtube') return 'Проверьте, что у видео включены комментарии и оно открыто без входа. Можно загрузить файл с комментариями.';
  if (source === 'steam') return 'Сбор Steam берёт отзывы на английском языке. Для другого языка загрузите файл.';
  if (source === 'hackernews') return 'В обсуждении нет комментариев с текстом. Попробуйте другой материал или загрузите файл.';
  return 'В файле не нашлось непустых текстов. Проверьте колонку text в CSV, поле text в JSON или формат строк в TXT.';
}
$('#empty-retry').addEventListener('click', () => retryLast());
// ---- Filterable list of all texts, search, paging and CSV export ----
const sentimentLabel = key => labels[key] || 'Не определено';
function reviewCard(row) {
  const a = row.analysis || {};
  const confidence = a.confidence == null ? 'не определена' : Math.round(a.confidence * 100) + '%';
  return `<article class="evidence"><p>${escapeHTML(row.text)}</p><small class="muted">${escapeHTML(sentimentLabel(a.sentiment))} · уверенность ${confidence} · ${row.likes || 0} отметок</small></article>`;
}
async function loadReviews(reset) {
  if (!state.object) return;
  const r = state.reviews;
  if (reset) { r.offset = 0; r.rows = []; }
  const params = new URLSearchParams({sentiment:$('#filter-sentiment').value, q:$('#filter-text').value.trim(), offset:r.offset, limit:50});
  const data = await api(`/objects/${state.object}/reviews?${params}`);
  r.total = data.total;
  r.rows = r.rows.concat(data.items);
  r.offset = r.rows.length;
  $('#all-reviews').innerHTML = r.rows.length ? r.rows.map(reviewCard).join('') : '<p class="muted">По этому фильтру текстов нет.</p>';
  $('#more-reviews').hidden = r.rows.length >= r.total;
}
$('#filter-sentiment').addEventListener('change', () => loadReviews(true).catch(error => message(error.message)));
let searchTimer = null;
$('#filter-text').addEventListener('input', () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => loadReviews(true).catch(error => message(error.message)), 300);
});
$('#more-reviews').addEventListener('click', () => loadReviews(false).catch(error => message(error.message)));
$('#export-csv').addEventListener('click', async () => {
  const button = $('#export-csv');
  button.disabled = true;
  try {
    const sentiment = $('#filter-sentiment').value, q = $('#filter-text').value.trim();
    const rows = [];
    let offset = 0, total = Infinity;
    while (offset < total) {
      const data = await api(`/objects/${state.object}/reviews?${new URLSearchParams({sentiment, q, offset, limit:100})}`);
      total = data.total;
      if (!data.items.length) break;
      rows.push(...data.items);
      offset += data.items.length;
    }
    const cell = value => `"${String(value ?? '').replace(/"/g, '""')}"`;
    const lines = [['id','тональность','уверенность','отметки','дата','текст'].map(cell).join(',')].concat(rows.map(row => {
      const a = row.analysis || {};
      return [row.id, sentimentLabel(a.sentiment), a.confidence == null ? '' : Math.round(a.confidence * 100) + '%', row.likes, row.published || '', row.text].map(cell).join(',');
    }));
    const url = URL.createObjectURL(new Blob(['﻿' + lines.join('\r\n')], {type:'text/csv;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url; link.download = `reviews-${state.object.slice(0, 8)}.csv`; link.click();
    URL.revokeObjectURL(url);
  } catch (error) { message(error.message); }
  finally { button.disabled = false; }
});

async function initialize() {
  try {
    const config = await api('/config');
    $('#availability').textContent = !config.model_ready ? config.model_error : config.youtube_configured ? `Без регистрации · до ${config.max_texts} текстов за один анализ` : 'YouTube пока не подключён владельцем сервера. Анализ файла уже доступен.';
    await Promise.all([poll(), showModels()]);
  } catch (error) { message(error.message); }
  setInterval(poll, 4000);
}
initialize();
