'use strict';

/* Local GeYolo calibration API client. No robot motion operations exist here. */
(() => {
  const $ = (id) => document.getElementById(id);
  const TOKEN = new URLSearchParams(location.search).get('token') || '';
  // QtWebEngine 5.15 的 Chromium 尚未提供 Element.replaceChildren。
  if (!Element.prototype.replaceChildren) {
    Element.prototype.replaceChildren = function () {
      while (this.firstChild) this.removeChild(this.firstChild);
    };
  }
  const POLL_MS = 1400;
  const SITE_KEYS = ['site_1', 'site_2', 'site_3', 'site_4'];
  const SITE_LABELS = { site_1: 'Site1', site_2: 'Site2', site_3: 'Site3', site_4: 'Site4' };
  const SOURCE_LABELS = { manual: '手动填写', driver: '驱动实时', profile: '标定档案', missing: '无数据' };
  const COMPOSE_LABELS = {
    external_pair: '手外双目组合', wrist_stereo: '腕部双目组合', external_bridge: '手外 ← 腕部桥接'
  };
  const FALLBACK_WORKFLOWS = {
    eye_in_hand: { label: '眼在手上', subtitle: 'Site 相机 → TCP', kind: 'capture', description: '所选 Site 的相机随机械臂运动，求 TCP 到相机的变换。' },
    eye_to_hand: { label: '眼在手外', subtitle: 'Site 相机 → 臂基座', kind: 'capture', description: '所选 Site 的相机固定，标定机械臂基座到相机的变换。' },
    stereo: { label: '双目标定', subtitle: 'Site A ↔ Site B', kind: 'capture', description: '两个 Site 的相机同时观察标定板，求相机间相对位姿。' },
    dual_arm: { label: '双臂组合', subtitle: '组合已有标定结果', kind: 'compose', description: '组合手外、腕部双目或桥接结果；此流程不采集图像。' }
  };
  const WORKFLOW_ICONS = {
    eye_in_hand: '<circle cx="15" cy="12" r="4"/><circle cx="15" cy="12" r="1.3"/><path d="M4 20V5a2 2 0 012-2h4M8 5l3 4M4 20h5M13 20h7"/>',
    eye_to_hand: '<rect x="2" y="5" width="13" height="10" rx="2"/><circle cx="8.5" cy="10" r="2.5"/><path d="M5 20h8M19 3v7M16 7l3-3 3 3M19 15v6"/>',
    stereo: '<circle cx="7" cy="12" r="4"/><circle cx="17" cy="12" r="4"/><path d="M11 12h2M3 20h18"/>',
    dual_arm: '<rect x="2" y="15" width="8" height="5" rx="1.5"/><rect x="14" y="15" width="8" height="5" rx="1.5"/><path d="M6 15V9l3 2M18 15V9l-3 2M9 7h6M11 5l-2 2 2 2M13 5l2 2-2 2"/>'
  };

  const ui = {
    state: null,
    workflow: '',
    siteA: '',
    siteB: '',
    side: 'right',
    pendingKey: '',
    appliedKey: '',
    busy: 0,
    selecting: false,
    connecting: false,
    dirty: false,
    polling: false,
    lastStateAt: 0,
    lastStateOk: false,
    lastErrorAt: 0,
    lastError: '',
    viewerKey: '',
    workflowSignature: '',
    siteSignature: '',
    siteNodes: {},
    cameraSignature: '',
    cameraNodes: {},
    armNodes: {},
    viewers: {},
    resultSignature: '',
    logSignature: '',
    dualSignature: '',
    qualitySignature: '',
    previewPayload: null,
    modalPayload: null,
    composeArmed: null,
    composeTarget: '',
    streamNotices: new Map(),
    streamTimer: null
  };

  function toast(title, message, kind = 'info', ttl = 4500) {
    const node = document.createElement('div');
    node.className = `toast ${kind}`;
    const strong = document.createElement('b');
    strong.textContent = title;
    const span = document.createElement('span');
    span.textContent = message || '';
    node.append(strong, span);
    $('toast-wrap').append(node);
    while ($('toast-wrap').children.length > 4) $('toast-wrap').firstElementChild.remove();
    setTimeout(() => node.remove(), ttl);
  }

  function recordLocalLog(message, level = 'error') {
    if (!ui.state) ui.state = {};
    const logs = Array.isArray(ui.state.logs) ? ui.state.logs.slice() : [];
    logs.push({ t: new Date().toISOString(), level, message });
    ui.state.logs = logs.slice(-300);
    renderLogs(ui.state.logs);
  }

  function reportError(label, error) {
    const message = error && error.message ? error.message : String(error);
    toast(label, message, 'error', 6500);
    recordLocalLog(`${label}：${message}`, 'error');
  }

  async function api(path, { method = 'GET', body = null, form = null } = {}) {
    const headers = { Accept: 'application/json' };
    if (TOKEN) headers['X-GetYolo-Token'] = TOKEN;
    let payload = null;
    if (form !== null) payload = form;
    else if (body !== null) {
      headers['Content-Type'] = 'application/json';
      payload = JSON.stringify(body);
    }
    let response;
    try {
      response = await fetch(path, { method, headers, body: payload, cache: 'no-store' });
    } catch (error) {
      throw new Error(`无法连接本地服务：${error.message || '网络错误'}`);
    }
    const text = await response.text();
    let data = null;
    if (text) {
      try { data = JSON.parse(text); }
      catch (_) { throw new Error(`服务返回了非 JSON 内容（HTTP ${response.status}）`); }
    }
    if (!response.ok) {
      const detail = data && (data.error || data.message || data.detail);
      throw new Error(typeof detail === 'string' ? detail : `请求失败（HTTP ${response.status}）`);
    }
    return data || {};
  }

  async function runAction(label, work) {
    if (ui.busy) return null;
    ui.busy += 1;
    document.body.classList.add('busy');
    updateControls();
    try {
      const result = await work();
      if (result && result.message) toast(label, result.message, 'success');
      await refreshState();
      return result;
    } catch (error) {
      reportError(label, error);
      return null;
    } finally {
      ui.busy -= 1;
      document.body.classList.remove('busy');
      updateControls();
    }
  }

  function cameras() { return (ui.state && ui.state.cameras) || {}; }
  function channels() { return (ui.state && ui.state.channels) || {}; }
  function workflows() { return Object.assign({}, FALLBACK_WORKFLOWS, (ui.state && ui.state.workflows) || {}); }
  function cameraIds() { return Object.keys(cameras()); }
  function visibleCameraIds() {
    const data = ui.state || {};
    const ids = Array.isArray(data.visible_cameras) ? data.visible_cameras : Object.keys(cameras());
    return ids.filter((id) => cameras()[id]);
  }
  function cameraLetter(id) {
    const index = visibleCameraIds().indexOf(id);
    return index >= 0 ? 'ABCD'[index] : '';
  }
  function cameraLabel(id) {
    if (!id) return '未绑定';
    const cfg = cameras()[id] || {};
    const name = cfg.label || cfg.driver || id;
    const letter = cameraLetter(id);
    return letter ? `相机${letter} · ${name}` : `${name}（${id}）`;
  }
  function sites() {
    const raw = (ui.state && ui.state.sites) || {};
    return Object.fromEntries(SITE_KEYS.map((site) => [site, raw[site] || '']));
  }
  function enabledSites() {
    const count = Number((ui.state && ui.state.site_count) || 1);
    return SITE_KEYS.slice(0, Math.max(1, Math.min(4, count)));
  }
  function siteLabel(site) { return SITE_LABELS[site] || site; }
  function boundSites() {
    const map = sites();
    return enabledSites().filter((site) => map[site]);
  }
  function siteForCamera(cameraId) {
    const map = sites();
    return SITE_KEYS.find((site) => map[site] === cameraId) || '';
  }
  function siteSelectionLabel(site) {
    const cameraId = sites()[site] || '';
    return cameraId ? `${siteLabel(site)} · ${cameraLabel(cameraId)}` : siteLabel(site);
  }
  async function setSites(payload) {
    const result = await runAction('相机与 Site', () => api('/api/sites', { method: 'POST', body: payload }));
    if (result) renderSelectionControls();
    return result;
  }
  function isCompose() { return ui.workflow === 'dual_arm'; }
  function activeCameras() { return Array.isArray(ui.state && ui.state.active_cameras) ? ui.state.active_cameras : []; }
  function sessionRecords() {
    const session = (ui.state && ui.state.session) || {};
    return Number(session.records || 0);
  }
  function minimumSamples() { return Number((ui.state && ui.state.min_solve_samples) || 3); }
  function targetSamples() { return Number((ui.state && ui.state.target_samples) || 30); }
  function selection() {
    const map = sites();
    return {
      workflow: ui.workflow,
      camera_a: isCompose() ? '' : (map[ui.siteA] || ''),
      camera_b: ui.workflow === 'stereo' ? (map[ui.siteB] || '') : '',
      side: ui.side
    };
  }
  function captureCameraIds(payload = selection()) {
    if (!payload || isCompose()) return [];
    const ids = [payload.camera_a];
    if (payload.workflow === 'stereo') ids.push(payload.camera_b);
    return ids.filter(Boolean);
  }
  function cameraConnectionState(id) {
    if (!id) return { text: '未选择', className: 'warn' };
    const cfg = cameras()[id] || {};
    const channel = channels()[id] || {};
    if (channel.last_error) return { text: channel.last_error, className: 'bad' };
    if (channel.has_image) {
      return { text: `已出图 · ${formatNumber(channel.fps, 1)} fps`, className: 'ok' };
    }
    if (channel.connected) return { text: '已连接 · 等待画面', className: 'warn' };
    return { text: cfg.last_error || '未连接', className: cfg.last_error ? 'bad' : '' };
  }
  function setStageError(message, kind = '') {
    const node = $('stage-error');
    node.hidden = !message;
    node.textContent = message || '';
    node.classList.toggle('warn', kind === 'warn');
  }
  function siteOptions(exclude = '') {
    return boundSites()
      .filter((site) => site !== exclude)
      .map((site) => [site, siteSelectionLabel(site)]);
  }

  function renderStageCameraControls() {
    const bar = $('stage-camera-bar');
    const compose = isCompose();
    bar.hidden = compose;
    if (compose) return;
    const options = siteOptions();
    const disabled = ui.busy > 0 || ui.selecting || ui.connecting || !options.length;
    $('stage-site-a').disabled = disabled;
    $('stage-site-b').disabled = disabled;
    setOptions($('stage-site-a'), options, ui.siteA);
    $('stage-camera-b-field').hidden = ui.workflow !== 'stereo';
    if (ui.workflow === 'stereo') {
      setOptions($('stage-site-b'), siteOptions(ui.siteA), ui.siteB);
    }

    const selected = captureCameraIds();
    const states = selected.map(cameraConnectionState);
    $('stage-cam-a-state').textContent = states[0] ? states[0].text : '未选择';
    $('stage-cam-a-state').className = `stage-cam-state ${states[0] ? states[0].className : ''}`.trim();
    if (ui.workflow === 'stereo') {
      const stateB = states[1] || { text: '未选择', className: 'warn' };
      $('stage-cam-b-state').textContent = stateB.text;
      $('stage-cam-b-state').className = `stage-cam-state ${stateB.className}`.trim();
    }

    const allConnected = selected.length > 0 && selected.every((id) => {
      const channel = channels()[id] || {};
      return Boolean(channel.connected || channel.has_image);
    });
    const button = $('stage-connect-btn');
    button.disabled = disabled || !selected.length || (ui.workflow === 'stereo' && options.length < 2);
    button.textContent = ui.connecting ? '正在连接…' : allConnected ? '重新连接' : '连接相机';

    if (ui.workflow === 'stereo' && options.length < 2) {
      setStageError(`双目标定需要两个已绑定相机的 Site；当前可用 ${options.length} 个。`, 'warn');
    } else {
      const errors = selected
        .map((id) => {
          const channel = channels()[id] || {};
          const cfg = cameras()[id] || {};
          const error = channel.last_error || cfg.last_error;
          return error ? `${cameraLabel(id)}：${error}` : '';
        })
        .filter(Boolean);
      setStageError(errors.join('；'));
    }
  }
  function formatTime(value) {
    if (!value) return '';
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? String(value).slice(11, 19) : date.toLocaleTimeString('zh-CN', { hour12: false });
  }
  function formatNumber(value, digits = 3) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(digits) : '—';
  }
  function jsonText(value) {
    try { return JSON.stringify(value, null, 2); }
    catch (_) { return String(value); }
  }
  function errorMessage(value) { return typeof value === 'string' ? value : jsonText(value); }

  const selectSignatures = new WeakMap();

  function setOptions(select, options, value) {
    const previous = select.value;
    const signature = JSON.stringify(options);
    if (selectSignatures.get(select) !== signature) {
      selectSignatures.set(select, signature);
      select.replaceChildren();
      options.forEach(([optionValue, optionLabel]) => {
        const option = document.createElement('option');
        option.value = optionValue;
        option.textContent = optionLabel;
        select.append(option);
      });
      if (!options.length) {
        const option = document.createElement('option');
        option.value = '';
        option.textContent = '暂无可选项';
        select.append(option);
      }
    }
    const values = options.map(([optionValue]) => optionValue);
    select.value = values.includes(value) ? value : (values.includes(previous) ? previous : (values[0] || ''));
    return select.value;
  }

  function renderWorkflows() {
    const entries = Object.entries(workflows());
    const signature = JSON.stringify(entries.map(([key, wf]) => [key, wf.label, wf.subtitle, wf.description]));
    const list = $('workflow-list');
    if (signature !== ui.workflowSignature) {
      ui.workflowSignature = signature;
      list.replaceChildren();
      entries.forEach(([key, wf]) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'workflow-card';
        button.dataset.workflow = key;
        const icon = document.createElement('span');
        icon.className = 'wf-icon';
        icon.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${WORKFLOW_ICONS[key] || '<circle cx="12" cy="12" r="7"/>'}</svg>`;
        const text = document.createElement('span');
        text.className = 'wf-text';
        const title = document.createElement('b');
        title.textContent = wf.label || key;
        const sub = document.createElement('span');
        sub.textContent = wf.subtitle || wf.description || '';
        text.append(title, sub);
        button.append(icon, text);
        button.addEventListener('click', () => chooseWorkflow(key));
        list.append(button);
      });
    }
    list.querySelectorAll('.workflow-card').forEach((button) => {
      button.classList.toggle('active', button.dataset.workflow === ui.workflow);
      button.disabled = ui.busy > 0 || ui.selecting;
    });
  }

  function normalizeSiteSelection() {
    const bound = boundSites();
    if (!bound.includes(ui.siteA)) ui.siteA = bound[0] || '';
    if (ui.workflow === 'stereo') {
      if (!bound.includes(ui.siteB) || ui.siteB === ui.siteA) {
        ui.siteB = bound.find((site) => site !== ui.siteA) || '';
      }
    } else {
      ui.siteB = '';
    }
  }

  function createSiteCard(site) {
    const card = document.createElement('div');
    card.className = 'site-card';
    const head = document.createElement('div');
    head.className = 'site-head';
    const tag = document.createElement('span');
    tag.className = 'site-tag';
    tag.textContent = siteLabel(site);
    const state = document.createElement('small');
    state.className = 'site-state';
    head.append(tag, state);
    const picker = document.createElement('select');
    picker.setAttribute('aria-label', `${siteLabel(site)} 绑定相机`);
    picker.addEventListener('change', (event) => setSites({ sites: { [site]: event.target.value } }));
    card.append(head, picker);
    return { card, picker, state };
  }

  function renderSiteBindings() {
    const enabled = enabledSites();
    const visible = visibleCameraIds();
    const signature = JSON.stringify(enabled);
    if (signature !== ui.siteSignature) {
      ui.siteSignature = signature;
      SITE_KEYS.forEach((site) => {
        const node = ui.siteNodes[site];
        if (node) node.card.remove();
        delete ui.siteNodes[site];
      });
      $('site-list').replaceChildren();
      enabled.forEach((site) => {
        const node = createSiteCard(site);
        ui.siteNodes[site] = node;
        $('site-list').append(node.card);
      });
    }
    const map = sites();
    enabled.forEach((site) => {
      const node = ui.siteNodes[site];
      if (!node) return;
      const cameraId = map[site] || '';
      setOptions(node.picker, [['', '未绑定']].concat(visible.map((id) => [id, cameraLabel(id)])), cameraId);
      node.picker.disabled = ui.busy > 0 || ui.selecting || !visible.length;
      const cfg = cameras()[cameraId] || {};
      node.state.textContent = cameraId ? `${cfg.driver || '相机'} · ${cfg.connected ? '已连接' : '未连接'}` : '未绑定相机';
      node.state.className = `site-state ${cameraId ? 'ok' : 'warn'}`;
    });
  }

  function renderSelectionControls() {
    normalizeSiteSelection();
    renderWorkflows();
    renderSiteBindings();
    const options = siteOptions();
    ui.siteA = setOptions($('site-a-select'), options, ui.siteA);
    ui.siteB = ui.workflow === 'stereo'
      ? setOptions($('site-b-select'), siteOptions(ui.siteA), ui.siteB) : '';
    $('field-site-a').hidden = isCompose();
    $('field-site-b').hidden = ui.workflow !== 'stereo';
    $('field-side').hidden = !['eye_in_hand', 'eye_to_hand'].includes(ui.workflow);
    if (ui.side !== 'left' && ui.side !== 'right') ui.side = 'right';
    $('side-select').value = ui.side;
    $('dual-panel').hidden = !isCompose();
    $('dual-panel').classList.toggle('highlight', isCompose());
    $('capture-panel').hidden = isCompose();
    const wf = workflows()[ui.workflow] || {};
    $('workflow-badge').textContent = wf.label || ui.workflow || '未应用';
    const disabled = ui.busy > 0 || ui.selecting || isCompose() || !options.length;
    $('site-a-select').disabled = disabled;
    $('site-b-select').disabled = disabled;
    $('side-select').disabled = ui.busy > 0 || ui.selecting;
    const cameraCount = Number((ui.state && ui.state.camera_count) || 1);
    const siteCount = Number((ui.state && ui.state.site_count) || 1);
    document.querySelectorAll('#camera-count-options button').forEach((button) => {
      button.classList.toggle('active', Number(button.dataset.count) === cameraCount);
      button.disabled = ui.busy > 0 || ui.selecting;
    });
    document.querySelectorAll('#site-count-options button').forEach((button) => {
      button.classList.toggle('active', Number(button.dataset.count) === siteCount);
      button.disabled = ui.busy > 0 || ui.selecting;
    });
    updatePending();
    renderStageCameraControls();
  }

  function chooseWorkflow(key) {
    if (!workflows()[key]) return;
    if (key === 'stereo' && boundSites().length < 2) {
      setStageError(`双目标定需要两个已绑定相机的 Site；当前可用 ${boundSites().length} 个。`, 'warn');
      toast('双目标定', '请先在“相机与 Site”中为两个 Site 绑定不同相机。', 'warn');
      return;
    }
    const changed = key !== ui.workflow;
    ui.workflow = key;
    if (changed) {
      ui.composeArmed = null;
      ui.composeTarget = '';
    }
    normalizeSiteSelection();
    renderSelectionControls();
    if (changed) applySelection();
  }

  function updatePending() {
    const current = selection();
    ui.pendingKey = JSON.stringify(current);
    const applied = (ui.state && (ui.state.applied || ui.state.selection)) || {};
    ui.appliedKey = JSON.stringify({
      workflow: applied.workflow || '',
      camera_a: applied.camera_a || '',
      camera_b: applied.camera_b || '',
      side: applied.side || ''
    });
    ui.dirty = Boolean(ui.workflow) && ui.pendingKey !== ui.appliedKey;
    const siteA = ui.siteA ? siteSelectionLabel(ui.siteA) : '未选择 Site';
    const siteB = ui.siteB ? siteSelectionLabel(ui.siteB) : '未选择第二 Site';
    const note = isCompose() ? '组合已有结果，不需要实时相机。'
      : ui.workflow === 'stereo' ? `${siteA} ↔ ${siteB}`
      : `${siteA} → ${ui.side === 'left' ? '左' : '右'}臂${ui.workflow === 'eye_in_hand' ? ' TCP' : '基座'}`;
    $('selection-note').textContent = ui.selecting ? '正在应用配置…' : ui.dirty ? `${note}（待应用）` : note;
  }

  let selectQueue = Promise.resolve();
  function applySelection() {
    const payload = selection();
    if (!payload.workflow) return Promise.resolve(null);
    if (!isCompose() && !payload.camera_a) {
      toast('应用配置', '请先为采集 Site 绑定相机', 'warn');
      return Promise.resolve(null);
    }
    if (payload.workflow === 'stereo' && (!payload.camera_b || payload.camera_b === payload.camera_a)) {
      toast('应用配置', '双目流程需要两个已绑定相机的不同 Site', 'warn');
      return Promise.resolve(null);
    }
    const request = selectQueue.then(async () => {
      ui.selecting = true;
      updateControls();
      try {
        const result = await api('/api/select', { method: 'POST', body: payload });
        if (result.message) toast('应用配置', result.message, 'success', 2500);
        await refreshState();
        return result;
      } catch (error) {
        reportError('应用配置', error);
        return null;
      } finally {
        ui.selecting = false;
        updateControls();
      }
    });
    selectQueue = request.catch(() => {});
    return request;
  }

  async function connectSelectedCameras(force = false) {
    const ids = captureCameraIds();
    if (!ids.length || ui.connecting) return false;
    const targets = force ? ids : ids.filter((id) => {
      const channel = channels()[id] || {};
      return !(channel.connected || channel.has_image);
    });
    if (!targets.length) return true;
    ui.connecting = true;
    renderStageCameraControls();
    let failureMessage = '';
    try {
      const result = await api('/api/cameras/connect', {
        method: 'POST', body: { camera_ids: targets }
      });
      const results = result.results || {};
      const failures = targets.map((id) => {
        const entry = results[id] || {};
        if (entry.ok) return '';
        return `${cameraLabel(id)}：${entry.error || '连接失败'}`;
      }).filter(Boolean);
      if (!result.ok && !failures.length) failures.push('相机连接失败');
      await refreshState();
      if (failures.length) failureMessage = failures.join('；');
    } catch (error) {
      failureMessage = `连接相机失败：${error.message || error}`;
    } finally {
      ui.connecting = false;
    }
    renderStageCameraControls();
    if (failureMessage) {
      setStageError(failureMessage);
      toast('连接相机', failureMessage, 'error', 7000);
      return false;
    }
    return true;
  }

  function renderSession() {
    const session = (ui.state && ui.state.session) || {};
    $('session-dir').textContent = session.dir || '—';
    $('session-dir').title = session.dir || '';
    $('session-records').textContent = `${session.records || 0} / ${session.next_sample ?? '—'}`;
    $('session-badge').textContent = session.dir ? '已载入' : '未载入';
    $('pose-source-note').textContent = `位姿源：${ui.state.pose_source || '自动'}`;
  }

  function createCameraCard(id) {
    const card = document.createElement('article');
    card.className = 'camera-card';
    const head = document.createElement('div');
    head.className = 'camera-card-head';
    const dot = document.createElement('i');
    dot.className = 'camera-dot';
    const name = document.createElement('b');
    const state = document.createElement('span');
    state.className = 'hint';
    head.append(dot, name, state);

    const info = document.createElement('details');
    info.className = 'camera-info';
    const infoSummary = document.createElement('summary');
    infoSummary.textContent = '相机信息';
    const meta = document.createElement('div');
    meta.className = 'camera-meta';
    const lines = {};
    [['driver', '驱动 / 类型'], ['site', 'Site'], ['intrinsics', '内参'], ['size', '分辨率'], ['error', '最近错误']].forEach(([key, label]) => {
      const line = document.createElement('span');
      line.dataset.meta = key;
      line.title = label;
      meta.append(line);
      lines[key] = line;
    });
    info.append(infoSummary, meta);

    const actions = document.createElement('div');
    actions.className = 'camera-actions';
    const connect = document.createElement('button');
    connect.type = 'button';
    connect.className = 'mini-btn';
    connect.textContent = '连接';
    connect.addEventListener('click', () => runAction('相机连接', () => api('/api/camera/connect', { method: 'POST', body: { camera_id: id } })));
    const disconnect = document.createElement('button');
    disconnect.type = 'button';
    disconnect.className = 'mini-btn';
    disconnect.textContent = '断开';
    disconnect.addEventListener('click', () => runAction('相机断开', () => api('/api/camera/disconnect', { method: 'POST', body: { camera_id: id } })));
    actions.append(connect, disconnect);

    const editor = document.createElement('details');
    editor.className = 'intrinsics-editor';
    const summary = document.createElement('summary');
    summary.textContent = '内参（fx / fy / cx / cy）';
    const grid = document.createElement('div');
    grid.className = 'intrinsics-grid';
    const inputs = {};
    [
      ['fx', 'fx'], ['fy', 'fy'], ['cx', 'cx'], ['cy', 'cy'],
      ['width', '宽度 px'], ['height', '高度 px']
    ].forEach(([key, labelText]) => {
      const field = document.createElement('label');
      const span = document.createElement('span');
      span.textContent = labelText;
      const input = document.createElement('input');
      input.type = 'number';
      input.step = 'any';
      input.min = ['fx', 'fy', 'width', 'height'].includes(key) ? '0.000001' : '0';
      input.dataset.field = key;
      input.addEventListener('input', () => { input.dataset.dirty = '1'; });
      field.append(span, input);
      grid.append(field);
      inputs[key] = input;
    });
    const distortionField = document.createElement('label');
    distortionField.className = 'wide';
    const distortionLabel = document.createElement('span');
    distortionLabel.textContent = '畸变系数（逗号分隔）';
    const distortion = document.createElement('input');
    distortion.type = 'text';
    distortion.dataset.field = 'distortion';
    distortion.addEventListener('input', () => { distortion.dataset.dirty = '1'; });
    distortionField.append(distortionLabel, distortion);
    grid.append(distortionField);
    inputs.distortion = distortion;

    const save = document.createElement('button');
    save.type = 'button';
    save.className = 'mini-btn';
    save.textContent = '保存内参';
    save.addEventListener('click', async () => {
      const values = Object.fromEntries(Object.entries(inputs).map(([key, input]) => [key, input.value.trim()]));
      if (!['fx', 'fy', 'cx', 'cy'].every((key) => values[key] !== '' && Number.isFinite(Number(values[key])))) {
        return toast('相机内参', '请填写有效的 fx、fy、cx、cy', 'warn');
      }
      const payload = { fx: Number(values.fx), fy: Number(values.fy), cx: Number(values.cx), cy: Number(values.cy) };
      if (values.width) payload.width = Number(values.width);
      if (values.height) payload.height = Number(values.height);
      payload.distortion = values.distortion ? values.distortion.split(/[\s,]+/).filter(Boolean).map(Number) : [];
      if (payload.distortion.some((value) => !Number.isFinite(value))) return toast('相机内参', '畸变系数必须是数字', 'warn');
      const result = await runAction('相机内参', () => api('/api/intrinsics', { method: 'POST', body: { camera_id: id, intrinsics: payload } }));
      if (result) {
        Object.values(inputs).forEach((input) => { delete input.dataset.dirty; });
        renderCameras();
      }
    });
    const auto = document.createElement('button');
    auto.type = 'button';
    auto.className = 'mini-btn';
    auto.textContent = '自动读取内参';
    auto.addEventListener('click', async () => {
      const result = await runAction('自动读取内参', () => api('/api/intrinsics/auto', {
        method: 'POST', body: { camera_id: id }
      }));
      if (result) {
        Object.values(inputs).forEach((input) => { delete input.dataset.dirty; });
        renderCameras();
      }
    });
    const hint = document.createElement('small');
    hint.className = 'intrinsics-hint';
    const editorActions = document.createElement('div');
    editorActions.className = 'intrinsics-actions';
    editorActions.append(auto, save);
    editor.append(summary, grid, hint, editorActions);
    card.append(head, info, actions, editor);
    return { card, dot, name, state, lines, connect, disconnect, inputs, save, auto, hint };
  }

  function renderCameras() {
    const all = cameras();
    const ids = visibleCameraIds();
    const busy = ui.busy > 0 || ui.selecting;
    const signature = JSON.stringify(ids);
    if (signature !== ui.cameraSignature) {
      ui.cameraSignature = signature;
      Object.entries(ui.cameraNodes).forEach(([id, node]) => {
        if (!ids.includes(id)) {
          node.card.remove();
          delete ui.cameraNodes[id];
        }
      });
      ids.forEach((id) => {
        if (!ui.cameraNodes[id]) ui.cameraNodes[id] = createCameraCard(id);
        $('camera-list').append(ui.cameraNodes[id].card);
      });
    }
    $('camera-count').textContent = `${ids.length} / ${Object.keys(all).length} 台`;
    if (!ids.length && !$('camera-list').querySelector('.result-empty')) {
      $('camera-list').replaceChildren();
      const empty = document.createElement('p');
      empty.className = 'result-empty';
      empty.textContent = '后端尚未报告相机。';
      $('camera-list').append(empty);
    } else if (ids.length) {
      const empty = $('camera-list').querySelector('.result-empty');
      if (empty) empty.remove();
    }
    ids.forEach((id) => {
      const cfg = all[id];
      const channel = channels()[id] || {};
      const intrinsics = channel.intrinsics || null;
      const source = channel.intrinsics_source || (intrinsics && intrinsics.source) || 'missing';
      const site = siteForCamera(id);
      const node = ui.cameraNodes[id];
      node.dot.className = 'camera-dot ' + (cfg.connected ? 'ok' : 'bad');
      node.name.textContent = cameraLabel(id);
      node.state.textContent = cfg.connected ? '已连接' : '未连接';
      const values = {
        driver: `${cfg.driver || '—'} / ${cfg.kind || '—'}`,
        site: site ? siteLabel(site) : '未绑定',
        intrinsics: intrinsics ? (SOURCE_LABELS[source] || source) : '未配置',
        size: cfg.width && cfg.height ? `${cfg.width}×${cfg.height}` : '—',
        error: cfg.last_error || ''
      };
      Object.entries(values).forEach(([key, value]) => {
        const line = node.lines[key];
        line.hidden = key === 'error' && !value;
        line.classList.toggle('error-text', key === 'error' && Boolean(value));
        line.textContent = `${line.title}：${value || '—'}`;
      });
      node.connect.disabled = cfg.connected || busy;
      node.disconnect.disabled = !cfg.connected || busy;
      node.save.disabled = busy;
      node.auto.disabled = busy;
      node.hint.textContent = intrinsics
        ? `来源：${SOURCE_LABELS[source] || source}`
        : (channel.intrinsics_message || '尚无内参；可自动读取、导入或手填。');
      node.hint.classList.toggle('warn', !intrinsics);
      const fieldValues = {
        fx: intrinsics ? intrinsics.fx : '', fy: intrinsics ? intrinsics.fy : '',
        cx: intrinsics ? intrinsics.cx : '', cy: intrinsics ? intrinsics.cy : '',
        width: intrinsics ? intrinsics.width : '', height: intrinsics ? intrinsics.height : '',
        distortion: Array.isArray(intrinsics && intrinsics.distortion) ? intrinsics.distortion.join(', ') : ''
      };
      Object.entries(fieldValues).forEach(([key, value]) => {
        const input = node.inputs[key];
        if (document.activeElement !== input && input.dataset.dirty !== '1') {
          input.value = value === null || value === undefined ? '' : String(value);
        }
      });
    });
  }

  function boardLabel(status) {
    if (!status || status === 'unknown') return '标定板 —';
    if (['found', 'ok', 'ready', 'detected'].includes(status)) return '7×7 标定板正常';
    if (['lost', 'missing', 'not_found'].includes(status)) return '7×7 标定板丢失';
    if (status === 'checking') return '正在检测 7×7 标定板';
    return `7×7 标定板：${status}`;
  }

  function streamUrl(id) {
    return `/stream/${encodeURIComponent(id)}?t=${Date.now()}${TOKEN ? `&token=${encodeURIComponent(TOKEN)}` : ''}`;
  }

  function viewerError(id, message) {
    const viewer = ui.viewers[id];
    if (!viewer) return;
    viewer.article.classList.add('stream-error');
    viewer.streamState.textContent = message;
  }

  function viewerClearError(id) {
    const viewer = ui.viewers[id];
    if (!viewer) return;
    viewer.article.classList.remove('stream-error');
    viewer.streamState.textContent = '';
  }

  function renderViewers() {
    const active = activeCameras().filter(Boolean);
    const key = JSON.stringify([active, ui.workflow]);
    if (key === ui.viewerKey) return;
    ui.viewerKey = key;
    ui.viewers = {};
    clearTimeout(ui.streamTimer);
    $('viewers').replaceChildren();
    $('viewers').classList.toggle('pair', active.length === 2);
    if (!active.length) {
      const empty = document.createElement('div');
      empty.className = 'viewer-empty';
      empty.textContent = isCompose() ? '双臂组合流程不需要相机画面。' : '当前流程没有生效相机，请选择并应用配置。';
      $('viewers').append(empty);
      return;
    }
    active.forEach((id, index) => {
      const cfg = cameras()[id] || {};
      const channel = channels()[id] || {};
      const article = document.createElement('article');
      article.className = 'viewer';
      article.dataset.camera = id;
      const frame = document.createElement('div');
      frame.className = 'viewer-frame';
      const img = document.createElement('img');
      img.alt = `${cameraLabel(id)} 实时 MJPEG`;
      img.decoding = 'async';
      const head = document.createElement('div');
      head.className = 'viewer-head';
      const name = document.createElement('span');
      name.className = 'viewer-name';
      const dot = document.createElement('i');
      dot.className = 'camera-dot';
      const label = document.createElement('span');
      label.textContent = `${active.length === 2 ? `${index === 0 ? 'A' : 'B'} · ` : ''}${cameraLabel(id)}`;
      name.append(dot, label);
      const pills = document.createElement('div');
      pills.className = 'pill-row';
      const board = document.createElement('span');
      board.className = 'pill';
      const stats = document.createElement('span');
      stats.className = 'pill';
      pills.append(board, stats);
      head.append(name, pills);
      const streamState = document.createElement('div');
      streamState.className = 'viewer-stream-state';
      frame.append(img, head, streamState);
      const foot = document.createElement('div');
      foot.className = 'viewer-foot';
      const source = document.createElement('span');
      source.className = 'camera-source mono';
      const intrinsics = channel.intrinsics || null;
      const intrinsicsLabel = intrinsics
        ? (SOURCE_LABELS[channel.intrinsics_source || intrinsics.source] || '已配置') : '未配置';
      source.textContent = `${cfg.driver || '相机'} · ${cfg.width || channel.width || '?'}×${cfg.height || channel.height || '?'} · 内参 ${intrinsicsLabel}`;
      const retry = document.createElement('button');
      retry.type = 'button';
      retry.textContent = '重连视频流';
      retry.addEventListener('click', () => restartStream(id));
      foot.append(source, retry);
      article.append(frame, foot);
      $('viewers').append(article);
      ui.viewers[id] = { article, img, dot, board, stats, streamState, lastFrameAt: 0, lastLoadAt: 0, startedAt: Date.now() };
      img.addEventListener('load', () => {
        const viewer = ui.viewers[id];
        if (!viewer) return;
        viewer.lastFrameAt = Date.now();
        viewer.lastLoadAt = viewer.lastFrameAt;
        viewerClearError(id);
      });
      img.addEventListener('error', () => {
        const viewer = ui.viewers[id];
        if (!viewer) return;
        viewerError(id, `${cameraLabel(id)}：MJPEG 断流或鉴权失败，请检查相机连接与 token，然后重连。`);
        recordLocalLog(`${id} MJPEG 视频流读取失败`, 'error');
      });
      if (channel.has_image) img.src = streamUrl(id);
      else {
        img.hidden = true;
        viewerError(id, `${cameraLabel(id)}：${channel.last_error || cfg.last_error || '尚无图像，请先连接相机。'}`);
      }
    });
    ui.streamTimer = setTimeout(monitorStreams, 5000);
  }

  function restartStream(id) {
    const viewer = ui.viewers[id];
    if (!viewer) return;
    viewer.img.hidden = false;
    viewer.lastFrameAt = 0;
    viewer.lastLoadAt = 0;
    viewer.startedAt = Date.now();
    viewer.img.src = streamUrl(id);
    viewerClearError(id);
  }

  function monitorStreams() {
    const now = Date.now();
    Object.entries(ui.viewers).forEach(([id, viewer]) => {
      if (!viewer.lastFrameAt && now - viewer.startedAt > 10000) {
        viewerError(id, `${cameraLabel(id)}：10 秒内未收到 MJPEG 帧；请检查相机、网络与 token。`);
      } else if (viewer.lastFrameAt && now - viewer.lastFrameAt > 10000) {
        viewerError(id, `${cameraLabel(id)}：MJPEG 已超过 10 秒无新帧，可点击“重连视频流”。`);
      }
    });
    ui.streamTimer = setTimeout(monitorStreams, 5000);
  }

  function updateViewerStatus(data) {
    const states = data.channels || {};
    activeCameras().forEach((id) => {
      const viewer = ui.viewers[id];
      const channel = states[id] || {};
      const cfg = cameras()[id] || {};
      if (!viewer) return;
      const live = Boolean(channel.has_image) && Number(channel.age_s || 0) <= 5;
      viewer.dot.classList.toggle('ok', live);
      const boardOk = ['found', 'ok', 'ready', 'detected'].includes(channel.board_status);
      viewer.board.textContent = boardLabel(channel.board_status);
      viewer.board.className = 'pill' + (boardOk ? ' ok' : channel.has_image ? ' warn' : '');
      viewer.stats.textContent = live ? `${formatNumber(channel.fps, 1)} fps · ${formatNumber(channel.age_s, 1)}s`
        : channel.has_image ? `帧龄 ${formatNumber(channel.age_s, 1)}s` : '无图像';
      viewer.stats.className = 'pill' + (live ? '' : ' warn');
      if (channel.has_image && viewer.img.hidden) restartStream(id);
      if (!channel.has_image && !viewer.article.classList.contains('stream-error')) {
        viewerError(id, `${cameraLabel(id)}：${channel.last_error || cfg.last_error || '尚无图像。'}`);
      }
      if (channel.last_error) viewerError(id, `${cameraLabel(id)}：${channel.last_error}`);
    });
  }

  function poseValues(pose) {
    if (Array.isArray(pose)) return pose;
    if (!pose || typeof pose !== 'object') return [];
    if (Array.isArray(pose.xyz_rxryrz)) return pose.xyz_rxryrz;
    if (Array.isArray(pose.values)) return pose.values;
    return [pose.x, pose.y, pose.z, pose.rx, pose.ry, pose.rz];
  }

  function createArmCard(side) {
    const name = side === 'left' ? '左臂' : '右臂';
    const card = document.createElement('article');
    card.className = 'arm-card';
    const head = document.createElement('div');
    head.className = 'arm-card-head';
    const title = document.createElement('b');
    title.textContent = name;
    const state = document.createElement('span');
    state.className = 'badge';
    head.append(title, state);
    const connect = document.createElement('div');
    connect.className = 'arm-connect';
    const ip = document.createElement('input');
    ip.type = 'text';
    ip.inputMode = 'decimal';
    ip.placeholder = `${name} IP`;
    ip.setAttribute('aria-label', `${name}反馈连接 IP`);
    ip.addEventListener('input', () => { ip.dataset.dirty = '1'; });
    const connectButton = document.createElement('button');
    connectButton.type = 'button';
    connectButton.className = 'mini-btn';
    connectButton.textContent = '连接反馈';
    connectButton.addEventListener('click', async () => {
      const address = ip.value.trim();
      if (!address) return toast('机械臂反馈', `请输入${name} IP`, 'warn');
      const result = await runAction('机械臂反馈', () => api('/api/robot/connect', { method: 'POST', body: { side, ip: address } }));
      if (result) {
        delete ip.dataset.dirty;
        renderArms();
      }
    });
    const disconnect = document.createElement('button');
    disconnect.type = 'button';
    disconnect.className = 'mini-btn';
    disconnect.textContent = '断开';
    disconnect.addEventListener('click', () => runAction('机械臂反馈', () => api('/api/robot/disconnect', { method: 'POST', body: { side } })));
    connect.append(ip, connectButton, disconnect);
    const feedback = document.createElement('p');
    feedback.className = 'arm-feedback';
    const pose = document.createElement('div');
    pose.className = 'pose-grid';
    const poseCells = [];
    ['X mm', 'Y mm', 'Z mm', 'RX °', 'RY °', 'RZ °'].forEach((labelText) => {
      const cell = document.createElement('span');
      cell.textContent = labelText;
      const value = document.createElement('b');
      value.textContent = '—';
      cell.append(value);
      pose.append(cell);
      poseCells.push(value);
    });
    card.append(head, connect, feedback, pose);
    return { card, state, ip, connectButton, disconnect, feedback, poseCells };
  }

  function renderArms() {
    const arms = (ui.state && ui.state.arms) || {};
    ['left', 'right'].forEach((side) => {
      if (!ui.armNodes[side]) {
        ui.armNodes[side] = createArmCard(side);
        $('arm-cards').append(ui.armNodes[side].card);
      }
      const arm = arms[side] || {};
      const node = ui.armNodes[side];
      const busy = ui.busy > 0 || ui.selecting;
      node.state.className = 'badge ' + (arm.connected ? 'ok' : arm.last_error ? 'bad' : '');
      node.state.textContent = arm.connected ? '反馈已连接' : '未连接';
      if (document.activeElement !== node.ip && node.ip.dataset.dirty !== '1') node.ip.value = arm.ip || '';
      node.connectButton.disabled = busy;
      node.disconnect.disabled = !arm.connected || busy;
      node.feedback.classList.toggle('error-text', Boolean(arm.last_error));
      node.feedback.textContent = arm.last_error || (arm.connected ? '仅位姿反馈 · 无运动控制' : '等待反馈连接');
      const values = poseValues(arm.pose);
      node.poseCells.forEach((cell, index) => {
        cell.textContent = values[index] === undefined || values[index] === null ? '—' : formatNumber(values[index], 2);
      });
      const chip = $(`chip-${side}`);
      chip.classList.toggle('ok', Boolean(arm.connected));
      chip.classList.toggle('bad', !arm.connected && Boolean(arm.last_error));
      chip.lastElementChild.textContent = `${side === 'left' ? '左臂' : '右臂'} ${arm.ip || '未连接'}`;
      chip.title = arm.last_error || (arm.connected ? '仅反馈' : '未连接');
    });
  }

  function qualityItems(data) {
    const items = [];
    if (data.solution_write_block_reason) items.push({ kind: 'bad', text: `写入阻止：${data.solution_write_block_reason}` });
    (data.solution_write_warnings || []).forEach((warning) => items.push({ kind: 'warn', text: warning }));
    if (data.solution_ready && data.solution_stale) items.push({ kind: 'warn', text: '样本或配置已变化，结果已过期。' });
    if (data.solution_ready && !data.solution_stale) items.push({ kind: 'ok', text: '结果与当前样本一致，尚未写入。' });
    if (sessionRecords() < minimumSamples()) items.push({ kind: 'warn', text: `样本不足：至少需要 ${minimumSamples()} 组。` });
    return items;
  }

  function renderQuality(data) {
    const items = qualityItems(data);
    const token = data.solution_write_confirmation_token || '';
    const tokenStatus = !token ? '未签发' : data.solution_stale ? '已过期' : (data.solution_write_warnings || []).length ? '需要确认' : '无需确认';
    const signature = JSON.stringify([items, data.solution_ready, data.solution_stale, tokenStatus]);
    if (signature !== ui.qualitySignature) {
      ui.qualitySignature = signature;
      $('quality-list').replaceChildren();
      items.forEach((item) => {
        const row = document.createElement('div');
        row.className = `quality-item ${item.kind}`;
        const text = document.createElement('span');
        text.textContent = item.text;
        row.append(text);
        $('quality-list').append(row);
      });
      $('solution-badge').textContent = data.solution_ready ? (data.solution_stale ? '结果已过期' : '结果就绪') : '未求解';
      $('solution-badge').className = 'badge ' + (data.solution_ready ? (data.solution_stale ? 'warn' : 'ok') : '');
      $('token-status').textContent = tokenStatus;
      $('token-status').title = tokenStatus;
    }
  }

  function renderStats(data) {
    const records = sessionRecords();
    const target = targetSamples();
    $('stat-samples').textContent = String(records);
    $('stat-target').textContent = `${minimumSamples()} / ${target}`;
    const active = activeCameras();
    const first = channels()[active[0]] || {};
    $('stat-size').textContent = first.width ? `${first.width}×${first.height}` : '—';
    $('stat-fps').textContent = first.has_image ? `${formatNumber(first.fps, 1)} / ${formatNumber(first.age_s, 1)}s` : '—';
    $('progress-fill').style.width = `${Math.min(100, target > 0 ? records / target * 100 : 0)}%`;
    $('progress-label').textContent = `${records} / ${target}`;
  }

  function renderResults(results) {
    const signature = JSON.stringify(results || []);
    if (signature === ui.resultSignature) return;
    ui.resultSignature = signature;
    $('result-list').replaceChildren();
    if (!results || !results.length) {
      const empty = document.createElement('p');
      empty.className = 'result-empty';
      empty.textContent = '暂无结果';
      $('result-list').append(empty);
      return;
    }
    results.forEach((entry) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'result-item';
      const name = document.createElement('b');
      name.textContent = entry.name || entry.path || '未命名结果';
      const sub = document.createElement('small');
      sub.textContent = entry.error || [entry.workflow_label || entry.workflow, entry.side, entry.written_utc ? formatTime(entry.written_utc) : ''].filter(Boolean).join(' · ') || entry.path || '查看 YAML';
      button.append(name, sub);
      button.addEventListener('click', () => openResult(entry));
      $('result-list').append(button);
    });
  }

  function renderDual(dual) {
    const data = ui.state || {};
    const target = data.solution_write_target || '';
    const signature = JSON.stringify([dual || {}, ui.composeArmed, target, data.solution_ready,
      data.solution_stale, data.solution_write_block_reason]);
    if (signature === ui.dualSignature) return;
    ui.dualSignature = signature;
    $('dual-list').replaceChildren();
    const entries = Object.entries(dual || {});
    if (!entries.length) {
      const empty = document.createElement('p');
      empty.className = 'result-empty';
      empty.textContent = '先完成所需手眼或双目标定。';
      $('dual-list').append(empty);
      return;
    }
    entries.forEach(([source, info]) => {
      const card = document.createElement('article');
      card.className = 'dual-card';
      const title = document.createElement('b');
      title.textContent = info.label || COMPOSE_LABELS[source] || source;
      const items = document.createElement('div');
      items.className = 'dual-items';
      (info.items || []).forEach((item) => {
        const row = document.createElement('span');
        row.className = item.ready ? 'ok' : '';
        const dot = document.createElement('i');
        const text = document.createElement('span');
        text.textContent = `${item.label || item.name || item.path}${item.ready ? '' : '（缺）'}`;
        row.append(dot, text);
        items.append(row);
      });
      const button = document.createElement('button');
      button.type = 'button';
      const armed = ui.composeArmed === source && Boolean(ui.composeTarget)
        && target === ui.composeTarget && data.solution_ready;
      button.className = armed ? 'success' : info.ready ? 'primary' : 'ghost';
      button.textContent = armed ? '写入组合结果' : '预览组合结果';
      button.disabled = !info.ready || ui.busy > 0 || (armed && Boolean(ui.state && ui.state.solution_write_block_reason));
      button.addEventListener('click', async () => {
        if (!armed) {
          const result = await runAction('双臂组合', () => api('/api/compose', { method: 'POST', body: { source, confirm_write: false } }));
          if (result) {
            ui.composeArmed = source;
            ui.composeTarget = result.config_path || result.target || (ui.state && ui.state.solution_write_target) || '';
            ui.previewPayload = result;
            renderDual(dual);
            toast('双臂组合', '预览完成；请检查质量与警告，再点击写入。', 'info');
          }
          return;
        }
        const written = await writeCalibration();
        if (written) {
          ui.composeArmed = null;
          ui.composeTarget = '';
          ui.previewPayload = null;
          renderDual(dual);
        }
      });
      card.append(title, items, button);
      $('dual-list').append(card);
    });
  }

  function renderSimulation() {
    const sim = (ui.state && ui.state.auto_calibration_simulation) || {};
    const report = sim.report || {};
    const lines = [`状态：${sim.state || '未运行'}`];
    if (sim.valid !== undefined) lines.push(`样本：${sim.valid} / ${sim.target ?? '—'}`);
    if (sim.message) lines.push(sim.message);
    if (sim.error) lines.push(`错误：${sim.error}`);
    if (report.synthetic_only !== undefined) lines.push(`纯数学模拟：${report.synthetic_only ? '是' : '否（请核实）'}`);
    if (report.holdout) lines.push(`留出验证：${report.holdout.passed ? '通过' : '未通过'}（不代表真机精度）`);
    if (Object.keys(report).length) lines.push(jsonText(report));
    $('auto-sim-status').textContent = lines.join('\n');
  }

  function renderLogs(logs) {
    logs = Array.isArray(logs) ? logs : [];
    const signature = logs.map((entry) => `${entry.t || ''}|${entry.level || ''}|${entry.message || ''}`).join('\n');
    if (signature === ui.logSignature) return;
    ui.logSignature = signature;
    const atBottom = $('log-list').scrollTop + $('log-list').clientHeight >= $('log-list').scrollHeight - 24;
    $('log-list').replaceChildren();
    $('log-count').textContent = `${logs.length} 条`;
    if (!logs.length) {
      const empty = document.createElement('p');
      empty.className = 'log-empty';
      empty.textContent = '暂无运行日志。';
      $('log-list').append(empty);
      return;
    }
    logs.forEach((entry) => {
      const row = document.createElement('div');
      row.className = `log-row ${entry.level || 'info'}`;
      const time = document.createElement('time');
      time.textContent = formatTime(entry.t || entry.time);
      const level = document.createElement('span');
      level.className = 'lv';
      level.textContent = entry.level || 'info';
      const message = document.createElement('span');
      message.textContent = entry.message || jsonText(entry);
      row.append(time, level, message);
      $('log-list').append(row);
    });
    if (atBottom) $('log-list').scrollTop = $('log-list').scrollHeight;
  }

  function updateControls() {
    const busy = ui.busy > 0 || ui.selecting;
    const data = ui.state || {};
    const captureReady = !isCompose() && activeCameras().length > 0 && activeCameras().every((id) => channels()[id] && channels()[id].has_image);
    renderStageCameraControls();
    $('capture-btn').disabled = busy || !captureReady;
    $('capture-btn').textContent = '采集样本';
    $('solve-btn').disabled = busy || isCompose();
    $('write-btn').disabled = busy || !data.solution_ready || Boolean(data.solution_write_block_reason) || Boolean(data.solution_stale);
    $('write-btn').textContent = (data.solution_write_warnings || []).length ? '写入结果（需确认）' : '写入结果';
    $('write-btn').title = data.solution_write_block_reason || (data.solution_stale ? '结果已过期，请重新求解' : '求解不会自动写入');
    $('rotate-btn').disabled = busy || !activeCameras().length;
    $('rotate-btn').textContent = '标记点旋转 90°';
    $('session-new').disabled = busy;
    $('session-open').disabled = busy;
    $('session-refresh').disabled = busy;
    $('import-open').disabled = busy;
    $('open-data-folder').disabled = busy;
    ['auto-preview', 'auto-sim-start', 'auto-sim-cancel'].forEach((id) => { $(id).disabled = busy; });
    document.querySelectorAll('.workflow-card').forEach((button) => { button.disabled = busy; });
    const note = $('write-policy-note');
    note.hidden = !data.solution_write_block_reason && !(data.solution_write_warnings || []).length && !(data.solution_ready && data.solution_stale);
    note.classList.toggle('bad', Boolean(data.solution_write_block_reason));
    if (data.solution_write_block_reason) note.textContent = `暂不可写入：${data.solution_write_block_reason}`;
    else if (data.solution_ready && data.solution_stale) note.textContent = '求解结果已过期；请重新求解后再写入。';
    else if ((data.solution_write_warnings || []).length) note.textContent = `写入前需确认：${data.solution_write_warnings.join('；')}。目标：${data.solution_write_target || '由后端决定'}`;
    else note.textContent = '';
    renderArms();
    renderDual(data.dual_arm || {});
  }

  function applyState(data) {
    if (!data || typeof data !== 'object') throw new Error('/api/state 返回内容无效');
    const previousWorkflow = ui.workflow;
    ui.state = data;
    ui.appliedKey = JSON.stringify({
      workflow: data.workflow || '',
      camera_a: (data.applied && data.applied.camera_a) || '',
      camera_b: (data.applied && data.applied.camera_b) || '',
      side: (data.applied && data.applied.side) || ''
    });
    const workflow = data.workflow || previousWorkflow || 'eye_in_hand';
    if (workflow !== 'dual_arm') {
      ui.composeArmed = null;
      ui.composeTarget = '';
    }
    if (!ui.dirty || previousWorkflow !== workflow) {
      ui.workflow = workflow;
      const applied = data.applied || {};
      const appliedA = applied.camera_a || activeCameras()[0] || '';
      const appliedB = applied.camera_b || activeCameras()[1] || '';
      const appliedSiteA = applied.site_a || siteForCamera(appliedA);
      const appliedSiteB = applied.site_b || siteForCamera(appliedB);
      ui.siteA = enabledSites().includes(appliedSiteA) && sites()[appliedSiteA] === appliedA
        ? appliedSiteA : (siteForCamera(appliedA) || boundSites()[0] || '');
      ui.siteB = workflow === 'stereo'
        ? (enabledSites().includes(appliedSiteB) && sites()[appliedSiteB] === appliedB
          ? appliedSiteB : (siteForCamera(appliedB) || ''))
        : '';
      ui.side = applied.side || (ui.side === 'left' ? 'left' : 'right');
    }
    renderSession();
    renderSelectionControls();
    renderCameras();
    renderViewers();
    updateViewerStatus(data);
    renderStats(data);
    renderQuality(data);
    renderResults(data.results || []);
    renderDual(data.dual_arm || {});
    renderSimulation();
    renderLogs(data.logs || []);
    if (!document.activeElement || document.activeElement !== $('board-pitch')) $('board-pitch').value = data.board_pitch_mm ?? 8;
    updateControls();
  }

  async function refreshState() {
    if (ui.polling) return null;
    ui.polling = true;
    try {
      const data = await api('/api/state');
      applyState(data);
      ui.lastStateAt = Date.now();
      ui.lastStateOk = true;
      $('connection-banner').hidden = true;
      return data;
    } catch (error) {
      ui.lastStateOk = false;
      $('connection-banner').hidden = false;
      $('connection-message').textContent = error.message;
      if (!ui.lastError || ui.lastError !== error.message || Date.now() - ui.lastErrorAt > 15000) {
        reportError('状态读取', error);
        ui.lastError = error.message;
        ui.lastErrorAt = Date.now();
      }
      return null;
    } finally {
      ui.polling = false;
    }
  }

  async function writeCalibration() {
    if (ui.busy) return null;
    const data = await api('/api/state');
    if (!data.solution_ready) {
      toast('写入结果', '请先求解或预览组合', 'warn');
      return null;
    }
    if (data.solution_stale) {
      toast('写入结果', '结果已过期，请重新求解或组合', 'warn');
      return null;
    }
    if (data.solution_write_block_reason) {
      toast('写入结果', data.solution_write_block_reason, 'error', 7000);
      return null;
    }
    const warnings = data.solution_write_warnings || [];
    const token = data.solution_write_confirmation_token || '';
    if (warnings.length) {
      const message = `当前结果存在警告：\n\n${warnings.map((warning) => `• ${warning}`).join('\n')}\n\n写入目标：${data.solution_write_target || '由后端决定'}\n\n确认继续写入吗？`;
      if (!window.confirm(message)) return null;
      if (!token) {
        reportError('写入结果', new Error('后端未签发确认令牌，不能写入；请重新求解。'));
        return null;
      }
    }
    return runAction('写入结果', () => api('/api/write', {
      method: 'POST', body: { confirm_warning: warnings.length > 0, confirmation_token: token }
    }));
  }

  function openModal(title, text, foot = '', payload = null) {
    $('modal-title').textContent = title;
    $('modal-body').textContent = text;
    $('modal-foot').textContent = foot || '';
    ui.modalPayload = payload;
    $('modal-copy').hidden = !payload;
    $('modal').hidden = false;
  }
  function closeModal() { $('modal').hidden = true; ui.modalPayload = null; }

  async function openResult(entry) {
    try {
      const result = await api(`/api/result?path=${encodeURIComponent(entry.path || '')}`);
      openModal(entry.name || entry.path || '标定结果', result.text || result.yaml || jsonText(result), result.path || entry.path || '', result);
    } catch (error) { reportError('读取结果', error); }
  }

  function showPayload(title, payload, transform = null) {
    if (!payload) return;
    const text = transform ? transform(payload) : jsonText(payload);
    openModal(title, text, payload.path || payload.message || '', payload);
  }

  function renderPreview(payload) {
    ui.previewPayload = payload;
    const targets = payload.targets || payload.poses || [];
    const lines = [`不可执行 · ${targets.length} 个历史姿态`];
    if (payload.sha256) lines.push(`SHA256：${payload.sha256}`);
    (payload.blockers || []).forEach((item) => lines.push(`阻塞：${errorMessage(item)}`));
    targets.forEach((target, index) => {
      const pose = poseValues(target.pose || target);
      const joints = target.joints_deg || target.joints || [];
      lines.push(`样本 ${target.sample ?? index + 1}：${joints.length ? joints.map((v) => formatNumber(v, 2)).join(', ') + ' °' : pose.map((v) => formatNumber(v, 3)).join(', ')}`);
    });
    if (!targets.length && payload.message) lines.push(payload.message);
    $('auto-preview-result').textContent = lines.join('\n');
  }

  function normalizeSessions(payload) {
    if (Array.isArray(payload)) return payload;
    return payload.sessions || payload.items || [];
  }

  function renderSessionList(entries) {
    entries = [...entries].sort((a, b) => String(b.updated_utc || b.mtime || '').localeCompare(String(a.updated_utc || a.mtime || '')));
    $('dataset-list').replaceChildren();
    if (!entries.length) {
      const empty = document.createElement('p');
      empty.className = 'dataset-empty';
      empty.textContent = '暂无样本集。';
      $('dataset-list').append(empty);
      return;
    }
    entries.forEach((entry) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'dataset-row' + (entry.current ? ' current' : '');
      const name = document.createElement('b');
      name.textContent = entry.name || entry.path || '未命名';
      const meta = document.createElement('span');
      meta.className = 'dataset-meta';
      meta.textContent = [entry.workflow_label || entry.workflow, entry.side, `${entry.records ?? 0} 组`, entry.has_result ? '已有结果' : ''].filter(Boolean).join(' · ');
      const when = document.createElement('small');
      when.textContent = formatTime(entry.updated_utc || entry.mtime);
      button.append(name, meta, when);
      button.addEventListener('click', async () => {
        const result = await runAction('打开样本集', () => api('/api/session/open', { method: 'POST', body: { path: entry.path } }));
        if (result) $('session-modal').hidden = true;
      });
      $('dataset-list').append(button);
    });
  }

  async function openSessionList() {
    $('session-modal').hidden = false;
    $('dataset-list').replaceChildren();
    const loading = document.createElement('p');
    loading.className = 'dataset-empty';
    loading.textContent = '正在读取样本集…';
    $('dataset-list').append(loading);
    $('dataset-foot').textContent = '';
    try {
      const result = await api('/api/sessions');
      renderSessionList(normalizeSessions(result));
      $('dataset-foot').textContent = result.root || '';
    } catch (error) {
      reportError('样本集列表', error);
      $('dataset-foot').textContent = error.message;
    }
  }

  function updateImportOptions() {
    const workflow = $('import-workflow').value;
    const ids = cameraIds();
    $('import-camera-a').replaceChildren();
    $('import-camera-b').replaceChildren();
    ids.forEach((id) => {
      ['import-camera-a', 'import-camera-b'].forEach((field) => {
        const option = document.createElement('option');
        option.value = id;
        option.textContent = cameraLabel(id);
        $(field).append(option);
      });
    });
    const selected = selection();
    const first = selected.camera_a || ids[0] || '';
    $('import-camera-a').value = ids.includes(first) ? first : (ids[0] || '');
    const second = selected.camera_b && selected.camera_b !== first
      ? selected.camera_b : (ids.find((id) => id !== first) || '');
    $('import-camera-b').value = second;
    $('import-field-b').hidden = workflow !== 'stereo';
    $('import-field-side').hidden = !['eye_in_hand', 'eye_to_hand'].includes(workflow);
    $('import-camera-b').required = workflow === 'stereo';
    $('import-pose').required = workflow !== 'stereo';
  }

  function openImport() {
    $('import-workflow').replaceChildren();
    Object.entries(workflows()).filter(([, wf]) => wf.kind !== 'compose').forEach(([key, wf]) => {
      const option = document.createElement('option');
      option.value = key;
      option.textContent = wf.label || key;
      $('import-workflow').append(option);
    });
    $('import-workflow').value = isCompose() ? 'eye_in_hand' : ui.workflow;
    $('import-form').reset();
    $('import-workflow').value = isCompose() ? 'eye_in_hand' : ui.workflow;
    $('import-pitch').value = (ui.state && ui.state.board_pitch_mm) || 8;
    $('import-euler').value = 'xyz';
    updateImportOptions();
    updateImportSummary();
    $('import-modal').hidden = false;
  }

  function updateImportSummary() {
    const images = $('import-files').files;
    const pose = $('import-pose').files[0];
    const intrinsics = $('import-intrinsics').files[0];
    $('import-files-summary').textContent = `${images.length} 张图片 · 位姿：${pose ? pose.name : '未选择'} · 内参：${intrinsics ? intrinsics.name : '无'}`;
  }

  async function submitImport(event) {
    event.preventDefault();
    if (ui.busy) return;
    const workflow = $('import-workflow').value;
    const cameraA = $('import-camera-a').value;
    const cameraB = $('import-camera-b').value;
    if (!cameraA) return toast('离线导入', '没有可导入的相机 ID', 'warn');
    if (workflow === 'stereo' && (!cameraB || cameraA === cameraB)) return toast('离线导入', '双目导入需要两个不同的相机', 'warn');
    if (workflow !== 'stereo' && !$('import-pose').files.length) return toast('离线导入', '单手眼导入需要位姿文件', 'warn');
    if (!$('import-files').files.length) return toast('离线导入', '请至少选择一张图片', 'warn');
    const form = new FormData();
    form.append('workflow', workflow);
    form.append('camera_a', cameraA);
    form.append('camera_b', workflow === 'stereo' ? cameraB : '');
    form.append('side', ['eye_in_hand', 'eye_to_hand'].includes(workflow) ? $('import-side').value : '');
    form.append('pitch_mm', $('import-pitch').value);
    form.append('euler_seq', $('import-euler').value.trim() || 'xyz');
    Array.from($('import-files').files).forEach((file) => form.append('files', file, file.name));
    if ($('import-pose').files[0]) form.append('pose', $('import-pose').files[0]);
    if ($('import-intrinsics').files[0]) form.append('intrinsics', $('import-intrinsics').files[0]);
    const result = await runAction('离线导入', () => api('/api/import', { method: 'POST', form }));
    if (result) $('import-modal').hidden = true;
  }

  function wireEvents() {
    $('site-a-select').addEventListener('change', (event) => { ui.siteA = event.target.value; renderSelectionControls(); applySelection(); });
    $('site-b-select').addEventListener('change', (event) => { ui.siteB = event.target.value; renderSelectionControls(); applySelection(); });
    $('stage-site-a').addEventListener('change', (event) => { ui.siteA = event.target.value; renderSelectionControls(); applySelection(); });
    $('stage-site-b').addEventListener('change', (event) => { ui.siteB = event.target.value; renderSelectionControls(); applySelection(); });
    $('stage-connect-btn').addEventListener('click', () => connectSelectedCameras(true));
    $('open-data-folder').addEventListener('click', () => runAction('打开标定数据', () =>
      api('/api/open-folder', { method: 'POST', body: {} })));
    $('side-select').addEventListener('change', (event) => { ui.side = event.target.value; renderSelectionControls(); applySelection(); });
    document.querySelectorAll('#camera-count-options button').forEach((button) => {
      button.addEventListener('click', () => setSites({ camera_count: Number(button.dataset.count) }));
    });
    document.querySelectorAll('#site-count-options button').forEach((button) => {
      button.addEventListener('click', () => setSites({ site_count: Number(button.dataset.count) }));
    });
    $('retry-state').addEventListener('click', refreshState);
    $('session-refresh').addEventListener('click', () => runAction('刷新样本集', () => api('/api/state')));
    $('session-new').addEventListener('click', () => runAction('新建样本集', () => api('/api/session/new', { method: 'POST', body: {} })));
    $('session-open').addEventListener('click', openSessionList);
    $('dataset-reload').addEventListener('click', openSessionList);
    $('session-modal-close').addEventListener('click', () => { $('session-modal').hidden = true; });
    $('import-open').addEventListener('click', openImport);
    $('import-close').addEventListener('click', () => { $('import-modal').hidden = true; });
    $('import-cancel').addEventListener('click', () => { $('import-modal').hidden = true; });
    $('import-form').addEventListener('submit', submitImport);
    $('import-workflow').addEventListener('change', updateImportOptions);
    ['import-files', 'import-pose', 'import-intrinsics'].forEach((id) => $(id).addEventListener('change', updateImportSummary));
    $('board-pitch').addEventListener('change', (event) => {
      const pitch = Number(event.target.value);
      if (!Number.isFinite(pitch) || pitch <= 0 || pitch > 500) return toast('标定板', '点距必须在 0–500 mm 之间', 'warn');
      runAction('标定板', () => api('/api/board', { method: 'POST', body: { pitch_mm: pitch } }));
    });
    $('capture-btn').addEventListener('click', () => runAction('采集样本', () => api('/api/capture', { method: 'POST', body: {} })));
    $('solve-btn').addEventListener('click', () => runAction('仅求解', async () => {
      const result = await api('/api/solve', { method: 'POST', body: {} });
      showPayload('求解结果（未写入）', result);
      return result;
    }));
    $('write-btn').addEventListener('click', writeCalibration);
    $('rotate-btn').addEventListener('click', () => {
      const id = activeCameras()[0];
      if (id) runAction('标记点旋转', () => api('/api/rotate', { method: 'POST', body: { camera_id: id } }));
    });
    $('auto-preview').addEventListener('click', () => runAction('历史姿态预览', async () => {
      const result = await api('/api/auto/preview', { method: 'POST', body: {} });
      renderPreview(result);
      showPayload('历史姿态（不可执行）', result);
      return result;
    }));
    $('auto-sim-start').addEventListener('click', () => runAction('纯数学模拟', () => api('/api/auto/simulation/start', { method: 'POST', body: {} })));
    $('auto-sim-cancel').addEventListener('click', () => runAction('纯数学模拟', () => api('/api/auto/simulation/cancel', { method: 'POST', body: {} })));
    $('modal-close').addEventListener('click', closeModal);
    $('modal-copy').addEventListener('click', async () => {
      if (!ui.modalPayload) return;
      try {
        await navigator.clipboard.writeText($('modal-body').textContent);
        toast('已复制', '结果文本已复制到剪贴板', 'success', 2200);
      } catch (_) { toast('复制失败', '请手动选择结果文本', 'warn'); }
    });
    [$('modal'), $('session-modal'), $('import-modal')].forEach((modal) => {
      modal.addEventListener('click', (event) => { if (event.target === modal) modal.hidden = true; });
    });
    document.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape') return;
      closeModal();
      $('session-modal').hidden = true;
      $('import-modal').hidden = true;
    });
  }

  async function init() {
    wireEvents();
    await refreshState();
    setInterval(refreshState, POLL_MS);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
