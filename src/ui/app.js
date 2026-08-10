/* Disruption & Rebooking Copilot - single-page console.
   Vanilla JS, no framework, no build step, no CDN. */

'use strict';

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};

const state = {
  config: null,
  graph: null,
  disruptionId: null,
  impact: null,
  plans: {},        // booking_id -> plan
  selected: null,   // booking_id
  channel: null,
};

/* Stable per-factor colours so the same factor is the same colour everywhere. */
const FACTOR_COLOR = {
  delay:        '#4da3ff',
  tier:         '#a371f7',
  cost:         '#3fb950',
  downline:     '#d29922',
  compensation: '#f0883e',
  care:         '#39c5cf',
};

const LLM_NODES = new Set(['assess_disruption', 'draft_messages', 'repair_messages']);

async function api(path, options) {
  const res = await fetch('/api' + path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  let body;
  try {
    body = await res.json();
  } catch (e) {
    throw new Error('Invalid JSON response from server');
  }
  if (!res.ok) {
    const msg = body && body.error ? body.error.message : `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return body;
}

const fmtTime = (iso) => {
  if (!iso) return '--';
  const d = new Date(iso);
  return d.toISOString().slice(11, 16) + 'Z';
};
const fmtDay = (iso) => (iso ? new Date(iso).toISOString().slice(5, 10) : '--');
const fmtMoney = (n) => '$' + Number(n || 0).toLocaleString('en-US', { maximumFractionDigits: 0 });
const fmtDelay = (m) => {
  const v = Math.max(0, Math.round(m || 0));
  const h = Math.floor(v / 60);
  const r = v % 60;
  return h ? `${h}h${String(r).padStart(2, '0')}m` : `${r}m`;
};

/* ------------------------------------------------------------------ boot */

async function boot() {
  try {
    const [config, health, graph, disruptions] = await Promise.all([
      api('/config'), api('/health'), api('/graph'), api('/disruptions'),
    ]);
    state.config = config;
    state.graph = graph;

    renderProviderBadge(config, health);
    $('#policy-badge').textContent = 'policy ' + config.policy_version;
    $('#foot-meta').textContent =
      `${health.data_counts.flights} flights · ${health.data_counts.passengers} passengers ` +
      `· ${health.data_counts.bookings} bookings`;

    const select = $('#disruption-select');
    disruptions.forEach((d) => {
      const opt = el('option', null,
        `${d.disruption_id} — ${d.flight.number} ${d.flight.origin}-${d.flight.destination} ` +
        `· ${d.type} · ${d.passengers_affected} pax`);
      opt.value = d.disruption_id;
      opt.dataset.payload = JSON.stringify(d);
      select.appendChild(opt);
    });
    select.addEventListener('change', () => selectDisruption(select.value));
    $('#btn-run').addEventListener('click', runCopilot);
    $('#btn-verify').addEventListener('click', verifyChain);
    $('#btn-reset').addEventListener('click', () => resetDemo());

    renderGraph([]);
    if (disruptions && disruptions.length > 0) {
      await selectDisruption(disruptions[0].disruption_id);
    }
  } catch (err) {
    $('#run-status').textContent = 'Failed to load: ' + err.message;
  }
}

function renderProviderBadge(config, health) {
  const badge = $('#provider-badge');
  badge.innerHTML = '';
  badge.appendChild(el('span', 'dot'));
  if (health.provider === 'anthropic') {
    badge.className = 'badge badge-live';
    badge.appendChild(document.createTextNode(`LIVE · ${health.model}`));
  } else {
    badge.className = 'badge badge-off';
    badge.appendChild(document.createTextNode('OFFLINE · deterministic'));
    badge.title = 'No ANTHROPIC_API_KEY set. Scoring, entitlements, governance ' +
                  'and audit are identical; only the prose is template-generated.';
  }
}

/* -------------------------------------------------------------- scenario */

async function selectDisruption(id) {
  state.disruptionId = id;
  state.plans = {};
  state.selected = null;
  $('#plan-detail').classList.add('hidden');
  $('#plan-empty').classList.remove('hidden');
  $('#governance-detail').classList.add('hidden');
  $('#governance-empty').classList.remove('hidden');
  $('#plan-subject').textContent = '';
  $('#run-status').textContent = '';

  const opt = [...$('#disruption-select').options].find((o) => o.value === id);
  $('#disruption-select').value = id;
  if (!opt) return;
  const d = JSON.parse(opt.dataset.payload || '{}');

  const box = $('#disruption-detail');
  box.innerHTML = '';
  const flight = d.flight || {};
  const rows = [
    ['Flight', `${flight.number || 'N/A'} ${flight.origin || ''}–${flight.destination || ''} · ${flight.aircraft_type || ''}`],
    ['Type', `${d.type || ''} · ${(d.cause || '').replace(/_/g, ' ').toLowerCase()}`],
    ['Liability', d.is_carrier_controllable
      ? 'carrier-controllable — cash compensation in scope'
      : 'extraordinary circumstances — duty of care only'],
    ['Declared', `${fmtTime(d.declared_at)} on ${fmtDay(d.declared_at)}`],
  ];
  rows.forEach(([k, v]) => {
    const kv = el('div', 'kv');
    kv.appendChild(el('b', null, k));
    kv.appendChild(el('span', null, v));
    box.appendChild(kv);
  });
  const sev = el('div', 'kv');
  sev.appendChild(el('b', null, 'Severity'));
  const severity = d.severity || 'UNKNOWN';
  const chip = el('span', 'chip ' + (severity === 'SEVERE' || severity === 'HIGH' ? 'chip-crit' : 'chip-need'), severity);
  sev.appendChild(chip);
  box.appendChild(sev);
  box.appendChild(el('div', 'desc', d.description || ''));

  $('#btn-run').disabled = false;
  await loadImpact(id);
}

async function resetDemo() {
  try {
    // Clear current state
    state.plans = {};
    state.selected = null;
    state.impact = null;
    state.disruptionId = null;
    
    // Reset UI
    $('#plan-detail').classList.add('hidden');
    $('#plan-empty').classList.remove('hidden');
    $('#plan-empty').textContent = 'Run the copilot to generate plans.';
    $('#governance-detail').classList.add('hidden');
    $('#governance-empty').classList.remove('hidden');
    $('#run-status').textContent = '';
    $('#plan-subject').textContent = '';
    
    // Reload the page to reset everything
    window.location.reload();
  } catch (err) {
    $('#run-status').textContent = 'Reset failed: ' + err.message;
  }
}

async function loadImpact(id) {
  const impact = await api(`/disruptions/${id}/impact`);
  state.impact = impact;
  renderTotals(impact.totals);
  renderImpactTable(impact.affected);
}

function renderTotals(t) {
  const box = $('#impact-totals');
  box.innerHTML = '';
  if (!t) return;
  const stats = [
    [t.passengers_affected || 0, 'passengers'],
    [t.bookings_affected || 0, 'PNRs'],
    [t.misconnects || 0, 'misconnects'],
    [t.special_handling_pax || 0, 'special handling'],
    [fmtMoney(t.compensation_exposure_usd || 0), 'exposure if unrecovered'],
  ];
  stats.forEach(([n, l]) => {
    const s = el('div', 'stat');
    s.appendChild(el('div', 'n', String(n)));
    s.appendChild(el('div', 'l', l));
    box.appendChild(s);
  });
}

function renderImpactTable(rows) {
  const wrap = $('#impact-table');
  wrap.innerHTML = '';
  if (!rows || !rows.length) return;
  
  const table = el('table');
  const thead = el('thead');
  const hr = el('tr');
  ['Priority', 'PNR', 'Passengers', 'Route', 'Cabin', 'Flags', 'Plan'].forEach((h) =>
    hr.appendChild(el('th', null, h)));
  thead.appendChild(hr);
  table.appendChild(thead);

  const tbody = el('tbody');
  rows.forEach((r) => {
    if (!r) return;
    const tr = el('tr');
    tr.dataset.booking = r.booking_id || '';

    tr.appendChild(el('td', 'mono', (r.priority_score !== undefined ? r.priority_score.toFixed(1) : 'N/A')));
    tr.appendChild(el('td', 'mono', r.record_locator || ''));

    const names = el('td');
    (r.passengers || []).forEach((p) => {
      if (!p) return;
      const line = el('div', null, p.name || 'Unknown');
      names.appendChild(line);
      if ((p.loyalty_tier || 'NONE') !== 'NONE') {
        names.appendChild(el('span', 'chip chip-tier', p.loyalty_tier || ''));
      }
    });
    tr.appendChild(names);

    tr.appendChild(el('td', 'mono', `${r.origin || ''}–${r.final_destination || ''}`));
    tr.appendChild(el('td', null, (r.cabin || '').replace('_', ' ').toLowerCase()));

    const flags = el('td');
    if (r.missed_connection) flags.appendChild(el('span', 'chip chip-crit', 'misconnect'));
    (r.special_handling || []).forEach((n) =>
      flags.appendChild(el('span', 'chip chip-need', n)));
    if ((r.party_size || 0) > 1) flags.appendChild(el('span', 'chip', `party of ${r.party_size || 0}`));
    if ((r.entitlements && r.entitlements.cash_compensation_usd) > 0) {
      flags.appendChild(el('span', 'chip', fmtMoney(r.entitlements.cash_compensation_usd)));
    }
    tr.appendChild(flags);

    const planCell = el('td', 'plan-cell');
    planCell.appendChild(el('span', 'chip', '—'));
    tr.appendChild(planCell);

    tr.addEventListener('click', () => selectBooking(r.booking_id));
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  wrap.appendChild(table);
}

/* -------------------------------------------------------------- copilot */

async function runCopilot() {
  const btn = $('#btn-run');
  btn.disabled = true;
  $('#run-status').textContent = 'Running the recovery graph over every affected PNR…';
  const t0 = performance.now();
  try {
    const out = await api(`/disruptions/${state.disruptionId}/plan/batch`, {
      method: 'POST',
      body: JSON.stringify({ limit: 25 }),
    });
    
    // Ensure out and out.plans are valid
    if (!out || typeof out !== 'object') {
      throw new Error('Invalid response format from server');
    }
    
    (out.plans || []).forEach((p) => { 
      if (p && p.booking_id) state.plans[p.booking_id] = p; 
    });

    const s = out.summary || {};
    const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
    $('#run-status').textContent =
      `${s.planned || 0} plans in ${elapsed}s · ${s.escalated || 0} auto-escalated ` +
      `· ${s.unrecoverable || 0} with no feasible option · ` +
      `${fmtMoney(s.total_cost_usd || 0)} total reaccommodation cost` +
      (s.dropped_by_limit ? ` · ${s.dropped_by_limit} not planned (limit)` : '');

    updatePlanCells();
    await refreshAudit();
    const first = (out.plans || [])[0];
    if (first) selectBooking(first.booking_id);
  } catch (err) {
    console.error('RunCopilot error:', err);
    $('#run-status').textContent = 'Run failed: ' + (err.message || String(err));
  } finally {
    btn.disabled = false;
  }
}

function statusChip(plan) {
  const map = {
    PENDING_APPROVAL: ['chip-need', 'pending approval'],
    AUTO_ESCALATED: ['chip-crit', 'escalated'],
    APPROVED: ['chip-ok', 'approved'],
    REJECTED: ['chip-crit', 'rejected'],
    DRAFT: ['', 'draft'],
  };
  const [cls, label] = map[plan.status] || ['', plan.status];
  return el('span', 'chip ' + cls, label);
}

function updatePlanCells() {
  document.querySelectorAll('#impact-table tbody tr').forEach((tr) => {
    const plan = state.plans[tr.dataset.booking];
    const cell = tr.querySelector('.plan-cell');
    cell.innerHTML = '';
    if (!plan) { cell.appendChild(el('span', 'chip', '—')); return; }
    cell.appendChild(statusChip(plan));
    if (plan.degraded) cell.appendChild(el('span', 'chip chip-crit', 'degraded'));
  });
}

function selectBooking(bookingId) {
  state.selected = bookingId;
  state.channel = null;
  document.querySelectorAll('#impact-table tbody tr').forEach((tr) =>
    tr.classList.toggle('selected', tr.dataset.booking === bookingId));

  const plan = state.plans[bookingId];
  if (!plan) {
    $('#plan-detail').classList.add('hidden');
    $('#plan-empty').classList.remove('hidden');
    $('#plan-empty').textContent = 'No plan for this PNR yet — run the copilot.';
    $('#governance-detail').classList.add('hidden');
    $('#governance-empty').classList.remove('hidden');
    return;
  }
  renderPlan(plan);
  renderGovernance(plan);
  renderGraph((plan.trace || []).map((t) => t.node));
}

/* ------------------------------------------------------------------ plan */

function renderPlan(plan) {
  $('#plan-empty').classList.add('hidden');
  const box = $('#plan-detail');
  box.classList.remove('hidden');
  box.innerHTML = '';

  const a = plan.assessment || {};
  $('#plan-subject').textContent =
    `${plan.booking_id} · confidence ${(plan.confidence || 0).toFixed(2)} · ` +
    `${plan.model_used || 'unknown'}`;

  if (a.situation_summary) box.appendChild(el('div', 'desc', a.situation_summary));

  if (!plan.options || !plan.options.length) {
    const warn = el('div', 'escalations');
    warn.appendChild(el('h4', null, 'No feasible reaccommodation'));
    const ul = el('ul');
    const reasons = (plan.infeasible_options && plan.infeasible_options[0]?.infeasibility_reasons) || ['No candidate routings found.'];
    reasons.forEach((r) => ul.appendChild(el('li', null, r)));
    warn.appendChild(ul);
    box.appendChild(warn);
  }

  (plan.options || []).forEach((o) => box.appendChild(optionCard(o, o.option_id === plan.recommended_option_id)));

  if (plan.infeasible_options && plan.infeasible_options.length) {
    const det = el('details', 'more');
    det.appendChild(el('summary', null,
      `${plan.infeasible_options.length} option(s) rejected by the feasibility gates — show why`));
    plan.infeasible_options.forEach((o) => det.appendChild(optionCard(o, false)));
    box.appendChild(det);
  }
}

function optionCard(o, isTop) {
  const card = el('div', 'option' + (isTop ? ' top' : '') + (o.feasible ? '' : ' rejected'));

  const head = el('div', 'option-head');
  head.appendChild(el('div', 'rank', o.feasible ? String(o.rank ?? '-') : '×'));
  const route = (o.segments || []).map((s) => `${s.origin || ''}–${s.destination || ''}`).join(' / ');
  head.appendChild(el('div', 'route', route || 'N/A'));
  head.appendChild(el('span', 'chip', (o.strategy || '').replace(/_/g, ' ').toLowerCase()));
  if (o.feasible) {
    const score = el('div', 'score', (o.score || 0).toFixed(1));
    head.appendChild(score);
  } else {
    head.appendChild(el('div', 'score', '—'));
  }
  card.appendChild(head);

  const body = el('div', 'option-body');

  const facts = el('div', 'facts');
  const chips = [
    ['dep ' + fmtTime(o.first_departure), ''],
    ['arr ' + fmtTime(o.final_arrival), ''],
    ['+' + fmtDelay(o.delay_vs_original_minutes || 0) + ' late', (o.delay_vs_original_minutes || 0) > 360 ? 'chip-crit' : ''],
    [(o.cabin || '').replace('_', ' ').toLowerCase(), (o.cabin_delta || 0) < 0 ? 'chip-need' : ((o.cabin_delta || 0) > 0 ? 'chip-tier' : '')],
    [o.connections === 0 ? 'nonstop' : `${o.connections || 0} stop`, ''],
    [`${o.seats_confirmed || 0} seat${(o.seats_confirmed || 0) === 1 ? '' : 's'}`, (o.seats_short || 0) > 0 ? 'chip-crit' : 'chip-ok'],
    [fmtMoney(o.estimated_cost_usd || 0) + ' cost', ''],
    [fmtMoney(o.compensation_exposure_usd || 0) + ' exposure', (o.compensation_exposure_usd || 0) > 0 ? 'chip-need' : ''],
  ];
  chips.forEach(([label, cls]) => facts.appendChild(el('span', 'chip ' + cls, label)));
  body.appendChild(facts);

  if (!o.feasible) {
    const ul = el('ul', 'reject-reasons');
    o.infeasibility_reasons.forEach((r) => ul.appendChild(el('li', null, r)));
    body.appendChild(ul);
    card.appendChild(body);
    return card;
  }

  /* Stacked contribution bar. Widths are the raw weight x factor products,
     which sum to score/100 - so the bar literally is the score. */
  const bar = el('div', 'bar');
  const legend = el('div', 'legend');
  Object.entries(o.weighted_contributions || {}).forEach(([key, value]) => {
    const seg = el('span');
    seg.style.width = (value * 100) + '%';
    seg.style.background = FACTOR_COLOR[key] || '#888';
    seg.title = `${key}: ${(value * 100).toFixed(1)} of ${(o.score || 0).toFixed(1)} pts`;
    bar.appendChild(seg);

    const item = el('span', null);
    const swatch = el('i');
    swatch.style.background = FACTOR_COLOR[key] || '#888';
    item.appendChild(swatch);
    item.appendChild(document.createTextNode(`${key} ${(value * 100).toFixed(1)}`));
    legend.appendChild(item);
  });
  const gap = el('span');
  gap.style.width = (100 - (o.score || 0)) + '%';
  gap.style.background = 'transparent';
  bar.appendChild(gap);
  body.appendChild(bar);
  body.appendChild(legend);

  const ul = el('ul', 'rationale');
  (o.rationale || []).forEach((line) => ul.appendChild(el('li', null, line)));
  body.appendChild(ul);

  if (o.risks && o.risks.length) {
    const det = el('details', 'more');
    det.appendChild(el('summary', null, `${(o.risks || []).length} risk note(s)`));
    const rl = el('ul', 'rationale');
    (o.risks || []).forEach((r) => rl.appendChild(el('li', null, r)));
    det.appendChild(rl);
    body.appendChild(det);
  }

  card.appendChild(body);
  return card;
}

/* ------------------------------------------------------------ governance */

function renderGovernance(plan) {
  $('#governance-empty').classList.add('hidden');
  const box = $('#governance-detail');
  box.classList.remove('hidden');
  box.innerHTML = '';

  /* messages */
  if (plan.messages && plan.messages.length) {
    const tabs = el('div', 'tabs');
    const holder = el('div');
    const channels = (plan.messages || []).map((m) => m.channel);
    const active = state.channel && channels.includes(state.channel) ? state.channel : (channels.length > 0 ? channels[0] : null);

    (plan.messages || []).forEach((m) => {
      const tab = el('div', 'tab' + (m.channel === active ? ' active' : ''), m.channel);
      tab.addEventListener('click', () => { state.channel = m.channel; renderGovernance(plan); });
      tabs.appendChild(tab);
    });
    box.appendChild(tabs);

    const msg = (plan.messages || []).find((m) => m.channel === active);
    const card = el('div', 'message');
    if (msg.subject) card.appendChild(el('div', 'subject', msg.subject));
    card.appendChild(el('div', 'body', msg.body));
    card.appendChild(el('div', 'meta',
      `${msg.character_count} characters · tone ${msg.tone} · language ${msg.language} ` +
      `· generated by ${msg.generated_by}`));
    holder.appendChild(card);
    box.appendChild(holder);
  }

  const g = plan.governance;
  if (!g) return;

  const head = el('div', 'facts');
  head.style.marginTop = '12px';
  head.appendChild(el('span', 'chip ' + (
    g.risk_level === 'HIGH' ? 'chip-crit' : g.risk_level === 'MEDIUM' ? 'chip-need' : 'chip-ok'
  ), 'risk ' + g.risk_level));
  head.appendChild(el('span', 'chip', `confidence ${(g.confidence || 0).toFixed(2)}`));
  head.appendChild(el('span', 'chip', `policy ${g.policy_version || 'unknown'}`));
  head.appendChild(statusChip(plan));
  box.appendChild(head);

  const checks = el('div', 'checks');
  const seen = new Set();
  (g.checks || []).forEach((c) => {
    const key = c.name + '|' + c.passed + '|' + c.detail;
    if (seen.has(key)) return;
    seen.add(key);
    const row = el('div', 'check' + (c.passed ? '' : (c.severity === 'BLOCK' ? ' fail-block' : ' fail-warn')));
    row.appendChild(el('span', 'name', (c.passed ? '✓ ' : '✗ ') + c.name));
    row.appendChild(el('span', 'detail', c.detail + ((c.evidence || []).length ? ' — ' + (c.evidence || []).join('; ') : '')));
    checks.appendChild(row);
  });
  box.appendChild(checks);

  if (g && g.escalation_reasons && g.escalation_reasons.length) {
    const esc = el('div', 'escalations');
    esc.appendChild(el('h4', null, 'Auto-escalated to a senior approver'));
    const ul = el('ul');
    g.escalation_reasons.forEach((r) => ul.appendChild(el('li', null, r)));
    esc.appendChild(ul);
    box.appendChild(esc);
  }

  box.appendChild(approvalControls(plan));
}

function approvalControls(plan) {
  const wrap = el('div', 'approval');

  if (plan.decision) {
    const d = plan.decision;
    const done = el('div', 'facts');
    done.appendChild(el('span', 'chip chip-ok',
      `${d.decision} by ${d.approver_id} (${d.approver_role})`));
    if (d.reason) done.appendChild(el('span', 'chip', d.reason));
    done.appendChild(el('span', 'chip mono', 'audit ' + d.audit_event_id));
    wrap.appendChild(done);
    return wrap;
  }

  const row = el('div', 'approval-row');

  const idField = el('label', 'field');
  idField.appendChild(el('span', null, 'Approver'));
  const idInput = el('input');
  idInput.type = 'text';
  idInput.value = 'ops_agent_42';
  idField.appendChild(idInput);
  row.appendChild(idField);

  const roleField = el('label', 'field');
  roleField.appendChild(el('span', null, 'Role'));
  const roleSelect = el('select');
  ['ops_agent', 'duty_manager', 'supervisor'].forEach((r) => {
    const o = el('option', null, r);
    o.value = r;
    roleSelect.appendChild(o);
  });
  if (plan.governance && plan.governance.auto_escalate) roleSelect.value = 'duty_manager';
  roleField.appendChild(roleSelect);
  row.appendChild(roleField);

  const reasonField = el('label', 'field');
  reasonField.appendChild(el('span', null, 'Reason (required to reject)'));
  const reasonInput = el('input');
  reasonInput.type = 'text';
  reasonInput.placeholder = 'e.g. passenger declined the interline routing';
  reasonField.appendChild(reasonInput);
  row.appendChild(reasonField);
  wrap.appendChild(row);

  const buttons = el('div', 'actions');
  const status = el('p', 'status');

  const send = async (decision) => {
    status.textContent = 'Recording decision…';
    try {
      const out = await api(`/plans/${plan.plan_id}/decision`, {
        method: 'POST',
        body: JSON.stringify({
          decision,
          approver_id: idInput.value || 'unknown',
          approver_role: roleSelect.value,
          reason: reasonInput.value || null,
        }),
      });
      state.plans[out.plan.booking_id] = out.plan;
      updatePlanCells();
      renderGovernance(out.plan);
      await refreshAudit();
    } catch (err) {
      status.textContent = err.message;
    }
  };

  const approve = el('button', 'btn btn-ok', 'Approve');
  approve.addEventListener('click', () => send('APPROVE'));
  const reject = el('button', 'btn btn-bad', 'Reject');
  reject.addEventListener('click', () => send('REJECT'));
  const changes = el('button', 'btn btn-ghost', 'Request changes');
  changes.addEventListener('click', () => send('REQUEST_CHANGES'));

  buttons.appendChild(approve);
  buttons.appendChild(reject);
  buttons.appendChild(changes);
  wrap.appendChild(buttons);
  wrap.appendChild(status);
  return wrap;
}

/* ----------------------------------------------------------------- audit */

async function refreshAudit() {
  const events = await api('/audit?limit=40');
  const wrap = $('#audit-table');
  wrap.innerHTML = '';
  const table = el('table');
  const thead = el('thead');
  const hr = el('tr');
  ['#', 'Time', 'Node', 'Actor', 'Provider', 'ms', 'Summary', 'Hash'].forEach((h) =>
    hr.appendChild(el('th', null, h)));
  thead.appendChild(hr);
  table.appendChild(thead);

  const tbody = el('tbody');
  events.slice().reverse().forEach((e) => {
    const tr = el('tr', 'static');
    tr.appendChild(el('td', 'mono', String(e.sequence)));
    tr.appendChild(el('td', 'mono', fmtTime(e.timestamp)));
    tr.appendChild(el('td', 'mono', e.node));
    tr.appendChild(el('td', null, e.actor));
    tr.appendChild(el('td', null, e.provider === 'none' ? '—' : e.provider));
    tr.appendChild(el('td', 'mono', String(e.latency_ms)));
    tr.appendChild(el('td', null, (e.outputs_redacted && e.outputs_redacted.summary) || e.action));
    tr.appendChild(el('td', 'mono', e.hash.slice(0, 10)));
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  wrap.appendChild(table);
}

async function verifyChain() {
  const badge = $('#chain-badge');
  badge.className = 'badge badge-muted';
  badge.textContent = 'verifying…';
  try {
    const v = await api('/audit/verify');
    if (v.valid) {
      badge.className = 'badge badge-live';
      badge.textContent = `chain intact · ${v.events} events`;
    } else {
      badge.className = 'badge badge-bad';
      badge.textContent = `TAMPERED at #${v.broken_at}`;
      badge.title = v.detail;
    }
  } catch (err) {
    badge.className = 'badge badge-bad';
    badge.textContent = err.message;
  }
}

/* ----------------------------------------------------------------- graph */

function renderGraph(visited) {
  const box = $('#graph-view');
  box.innerHTML = '';
  const seen = new Set(visited || []);
  const order = (state.graph && state.graph.nodes) || [];
  order.forEach((name, i) => {
    const node = el('div', 'gnode' + (seen.has(name) ? ' visited' : '') +
      (LLM_NODES.has(name) ? ' llm' : ''), name);
    if (LLM_NODES.has(name)) node.title = 'This node calls the language model';
    box.appendChild(node);
    if (i < order.length - 1) box.appendChild(el('span', 'garrow', '›'));
  });
  const key = el('p', 'hint');
  key.style.width = '100%';
  key.style.margin = '10px 0 0';
  key.textContent = 'Nodes marked ~ call the language model. Everything else is ' +
                    'deterministic arithmetic — no number the model produces reaches a decision.';
  box.appendChild(key);
}

boot();
