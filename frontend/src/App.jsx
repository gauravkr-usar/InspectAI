import React, { useEffect, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Camera,
  CheckCircle2,
  Cpu,
  Download,
  FileText,
  Layers,
  Play,
  ShieldCheck,
  Sliders,
  Upload,
} from 'lucide-react'

const STATIONS = [
  'Line 3 - Station 3B',
  'Line 1 - Bottle Cap QC',
  'Line 2 - Cable Harness',
  'Line 4 - PCB Assembly',
]

const PRODUCT_OPTIONS = [
  { value: 'metal_plate', label: 'Metal Plate' },
  { value: 'bottle', label: 'Bottle Cap & Neck' },
  { value: 'cable', label: 'Cable Harness' },
  { value: 'electronic_part', label: 'Electronic PCB' },
]

export default function App() {
  const [activeTab, setActiveTab] = useState('qc')
  const [station, setStation] = useState(STATIONS[0])
  const [productType, setProductType] = useState('metal_plate')
  const [viewMode, setViewMode] = useState('overlay') // overlay | heatmap | original

  const [inspections, setInspections] = useState([])
  const [selected, setSelected] = useState(null)
  const [summary, setSummary] = useState(null)
  const [modelMetrics, setModelMetrics] = useState(null)
  const [health, setHealth] = useState(null)

  const [busy, setBusy] = useState(false)
  const [statusMsg, setStatusMsg] = useState('')
  const [showCalibrate, setShowCalibrate] = useState(false)
  const [revThr, setRevThr] = useState(0.35)
  const [rejThr, setRejThr] = useState(0.65)
  const [historyFilter, setHistoryFilter] = useState('ALL')

  const fileInputRef = useRef(null)

  const refreshAll = async () => {
    try {
      const [hRes, iRes, sRes, mRes] = await Promise.all([
        fetch('/api/health'),
        fetch('/api/inspections?limit=40'),
        fetch('/api/metrics/summary'),
        fetch('/api/metrics/model'),
      ])
      const [h, ins, sum, mod] = await Promise.all([
        hRes.json(),
        iRes.json(),
        sRes.json(),
        mRes.json(),
      ])
      setHealth(h)
      if (h?.thresholds) {
        setRevThr(h.thresholds.review_threshold)
        setRejThr(h.thresholds.reject_threshold)
      }
      setInspections(ins)
      if (ins.length > 0 && !selected) {
        setSelected(ins[0])
      }
      setSummary(sum)
      setModelMetrics(mod)
    } catch (err) {
      console.error('Failed to refresh dashboard:', err)
    }
  }

  useEffect(() => {
    refreshAll()
  }, [])

  const handleSimulate = async (count = 1, defectType = null) => {
    setBusy(true)
    setStatusMsg(count > 1 ? `Simulating ${count} factory captures...` : 'Running CV + DL inspection...')
    try {
      const res = await fetch('/api/inspect/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          product_type: productType,
          defect_type: defectType,
          line_station: station,
          count,
        }),
      })
      const created = await res.json()
      if (Array.isArray(created) && created.length > 0) {
        setSelected(created[0])
      }
      await refreshAll()
      setStatusMsg('')
    } finally {
      setBusy(false)
    }
  }

  const handleUpload = async (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    setBusy(true)
    setStatusMsg(`Inspecting ${file.name}...`)
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('product_type', productType)
      form.append('line_station', station)
      const res = await fetch('/api/inspect', { method: 'POST', body: form })
      if (res.ok) {
        const item = await res.json()
        setSelected(item)
        await refreshAll()
      }
    } finally {
      setBusy(false)
      setStatusMsg('')
      e.target.value = ''
    }
  }

  const handleTrain = async () => {
    setBusy(true)
    setStatusMsg('Training DefectCNN + AnomalyAutoencoder & logging to MLflow...')
    try {
      const res = await fetch('/api/train', { method: 'POST' })
      if (res.ok) {
        await refreshAll()
      }
    } finally {
      setBusy(false)
      setStatusMsg('')
    }
  }

  const handleSaveCalibration = async () => {
    const res = await fetch('/api/calibrate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ review_threshold: Number(revThr), reject_threshold: Number(rejThr) }),
    })
    if (res.ok) {
      setShowCalibrate(false)
      await refreshAll()
    }
  }

  const activeImageUrl = selected
    ? viewMode === 'overlay'
      ? selected.overlay_url
      : viewMode === 'heatmap'
      ? selected.heatmap_url
      : selected.original_url
    : null

  const recentDefects = inspections.filter((i) => i.decision !== 'PASS').slice(0, 8)
  const filteredHistory =
    historyFilter === 'ALL' ? inspections : inspections.filter((i) => i.decision === historyFilter)

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div>
          <div className="brand">
            <div className="brand-icon">IA</div>
            <div>
              <div style={{ fontWeight: 700, fontSize: '1.02rem' }}>InspectAI</div>
              <div style={{ fontSize: '0.72rem', color: 'var(--muted)' }}>Industrial Vision QC</div>
            </div>
          </div>

          <nav style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <button
              className={`nav-item ${activeTab === 'qc' ? 'active' : ''}`}
              onClick={() => setActiveTab('qc')}
            >
              <Camera size={17} /> Vision QC
            </button>
            <button
              className={`nav-item ${activeTab === 'history' ? 'active' : ''}`}
              onClick={() => setActiveTab('history')}
            >
              <FileText size={17} /> Inspection Reports
            </button>
            <button
              className={`nav-item ${activeTab === 'mlops' ? 'active' : ''}`}
              onClick={() => setActiveTab('mlops')}
            >
              <Cpu size={17} /> Model & MLOps
            </button>
          </nav>
        </div>

        <div className="station-status">
          <div style={{ fontWeight: 600, marginBottom: 4 }}>
            <span className="dot-live" />
            {station}
          </div>
          <div style={{ color: 'var(--muted)', fontSize: '0.75rem' }}>
            Model: {health?.model_trained ? 'Trained (CNN + AE)' : 'Baseline Ready'}
          </div>
          <div style={{ color: 'var(--muted)', fontSize: '0.75rem', marginTop: 2 }}>
            Thresholds: {revThr} / {rejThr}
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <h1 style={{ fontSize: '1.35rem', fontWeight: 700 }}>Vision Quality Inspection</h1>
            <p style={{ color: 'var(--muted)', fontSize: '0.84rem' }}>
              Real-time CNN defect classification, unsupervised anomaly maps & localization.
              {statusMsg && <span style={{ color: 'var(--cyan)', marginLeft: 10 }}>{statusMsg}</span>}
            </p>
          </div>

          <div className="topbar-controls">
            <select className="select" value={station} onChange={(e) => setStation(e.target.value)}>
              {STATIONS.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>

            <select
              className="select"
              value={productType}
              onChange={(e) => setProductType(e.target.value)}
            >
              {PRODUCT_OPTIONS.map((p) => (
                <option key={p.value} value={p.value}>{p.label}</option>
              ))}
            </select>

            <button className="btn" onClick={() => setShowCalibrate(true)}>
              <Sliders size={15} /> Calibrate
            </button>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              style={{ display: 'none' }}
              onChange={handleUpload}
            />
            <button className="btn" disabled={busy} onClick={() => fileInputRef.current?.click()}>
              <Upload size={15} /> Upload Image
            </button>

            <button className="btn btn-cyan" disabled={busy} onClick={() => handleSimulate(1)}>
              <Play size={15} /> Inspect Sample
            </button>

            <button className="btn btn-primary" disabled={busy} onClick={() => handleSimulate(5)}>
              <Layers size={15} /> Batch (5)
            </button>
          </div>
        </header>

        {/* KPI ROW */}
        <section className="kpi-grid">
          <div className="card">
            <div className="kpi-value" style={{ color: 'var(--pass)' }}>
              {summary?.pass_count ?? 0}
            </div>
            <div className="kpi-label">PASS ({summary?.pass_rate ?? 0}%)</div>
          </div>
          <div className="card">
            <div className="kpi-value" style={{ color: 'var(--review)' }}>
              {summary?.review_count ?? 0}
            </div>
            <div className="kpi-label">REVIEW ({summary?.review_rate ?? 0}%)</div>
          </div>
          <div className="card">
            <div className="kpi-value" style={{ color: 'var(--reject)' }}>
              {summary?.reject_count ?? 0}
            </div>
            <div className="kpi-label">REJECT ({summary?.reject_rate ?? 0}%)</div>
          </div>
          <div className="card">
            <div className="kpi-value">{summary?.total_inspected ?? 0}</div>
            <div className="kpi-label">TOTAL INSPECTED</div>
          </div>
          <div className="card">
            <div className="kpi-value" style={{ color: 'var(--cyan)' }}>
              {summary?.avg_confidence ?? 0}%
            </div>
            <div className="kpi-label">MODEL CONFIDENCE</div>
          </div>
        </section>

        {activeTab === 'qc' && (
          <>
            <section className="workspace-grid">
              {/* LIVE INSPECTION VIEWPORT */}
              <div className="card">
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    marginBottom: 12,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <span style={{ fontWeight: 600 }}>Live Inspection</span>
                    {selected && (
                      <span className={`badge badge-${selected.decision}`}>{selected.decision}</span>
                    )}
                    {selected && (
                      <span className="mono" style={{ fontSize: '0.8rem', color: 'var(--muted)' }}>
                        {selected.part_id} · {selected.defect_type.toUpperCase()} ({(selected.confidence * 100).toFixed(1)}%)
                      </span>
                    )}
                  </div>

                  <div style={{ display: 'flex', gap: 6 }}>
                    {['overlay', 'heatmap', 'original'].map((m) => (
                      <button
                        key={m}
                        className={`btn ${viewMode === m ? 'btn-primary' : ''}`}
                        style={{ padding: '5px 10px', fontSize: '0.76rem' }}
                        onClick={() => setViewMode(m)}
                      >
                        {m.charAt(0).toUpperCase() + m.slice(1)}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="viewport-box">
                  {activeImageUrl ? (
                    <img src={activeImageUrl} alt="Inspected part" />
                  ) : (
                    <div style={{ textAlign: 'center', color: 'var(--muted)', padding: 32 }}>
                      <Camera size={38} style={{ marginBottom: 10, opacity: 0.6 }} />
                      <div>No inspections yet. Click <b>Inspect Sample</b> or <b>Upload Image</b>.</div>
                    </div>
                  )}
                </div>

                {selected && (
                  <div
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: 10,
                      marginTop: 12,
                    }}
                  >
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                      {selected.regions?.length > 0 ? (
                        selected.regions.map((r, idx) => (
                          <span
                            key={idx}
                            className="mono"
                            style={{
                              fontSize: '0.75rem',
                              padding: '4px 9px',
                              borderRadius: 6,
                              background: 'var(--card-alt)',
                              border: '1px solid var(--border)',
                            }}
                          >
                            {r.label.toUpperCase()} · {r.zone} · {r.severity} ({r.area_pct}%)
                          </span>
                        ))
                      ) : (
                        <span style={{ fontSize: '0.8rem', color: 'var(--pass)' }}>
                          No surface anomalies localized
                        </span>
                      )}
                    </div>

                    <a
                      className="btn"
                      href={`/api/inspections/${selected.part_id}/report?fmt=markdown`}
                      style={{ textDecoration: 'none', padding: '6px 10px', fontSize: '0.78rem' }}
                    >
                      <Download size={14} /> Report (.md)
                    </a>
                  </div>
                )}

                {inspections.length > 0 && (
                  <div className="thumb-strip">
                    {inspections.slice(0, 12).map((item) => (
                      <div
                        key={item.part_id}
                        className={`thumb-item ${selected?.part_id === item.part_id ? 'active' : ''}`}
                        onClick={() => setSelected(item)}
                      >
                        <img src={item.overlay_url} alt={item.part_id} />
                        <div
                          className={`badge badge-${item.decision}`}
                          style={{ fontSize: '0.62rem', padding: '1px 5px', marginTop: 4 }}
                        >
                          {item.decision}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* RECENT DEFECTS FEED */}
              <div className="card">
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    marginBottom: 12,
                  }}
                >
                  <span style={{ fontWeight: 600 }}>Recent Defects</span>
                  <button
                    className="btn"
                    style={{ padding: '4px 10px', fontSize: '0.76rem' }}
                    onClick={() => setActiveTab('history')}
                  >
                    View All
                  </button>
                </div>

                <div className="defect-list">
                  {recentDefects.length === 0 ? (
                    <div style={{ color: 'var(--muted)', fontSize: '0.86rem', padding: 16 }}>
                      No defects flagged yet.
                    </div>
                  ) : (
                    recentDefects.map((item) => (
                      <div
                        key={item.part_id}
                        className="defect-row"
                        onClick={() => setSelected(item)}
                      >
                        <img src={item.overlay_url} alt={item.part_id} />
                        <div>
                          <div style={{ fontWeight: 600, fontSize: '0.9rem' }}>
                            {item.defect_type.replace('_', ' ').toUpperCase()}{' '}
                            <span style={{ color: 'var(--muted)', fontWeight: 400, fontSize: '0.78rem' }}>
                              {item.regions?.[0]?.zone || 'Surface'}
                            </span>
                          </div>
                          <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--muted)' }}>
                            {item.part_id} · {item.product_type}
                          </div>
                          <div style={{ fontSize: '0.76rem', color: 'var(--review)', marginTop: 2 }}>
                            Confidence: {(item.confidence * 100).toFixed(1)}% · Severity: {item.severity}
                          </div>
                        </div>
                        <span className={`badge badge-${item.decision}`}>{item.decision}</span>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </section>

            {/* BOTTOM ANALYTICS & MODEL PERFORMANCE */}
            <section className="bottom-grid">
              <div className="card">
                <div style={{ fontWeight: 600, marginBottom: 12, display: 'flex', alignItems: 'center', gap: 8 }}>
                  <BarChart3 size={16} /> Defect Breakdown
                </div>
                {summary?.defect_breakdown?.length > 0 ? (
                  summary.defect_breakdown.map((d) => (
                    <div key={d.defect_type} style={{ marginBottom: 10 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem' }}>
                        <span>{d.defect_type.toUpperCase()}</span>
                        <span className="mono">{d.count} ({d.percentage}%)</span>
                      </div>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{ width: `${d.percentage}%`, background: 'var(--reject)' }}
                        />
                      </div>
                    </div>
                  ))
                ) : (
                  <div style={{ color: 'var(--muted)', fontSize: '0.84rem' }}>No defects recorded yet.</div>
                )}
              </div>

              <div className="card">
                <div style={{ fontWeight: 600, marginBottom: 12, display: 'flex', alignItems: 'center', gap: 8 }}>
                  <Activity size={16} /> Quality Analytics & SPC
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, fontSize: '0.84rem' }}>
                  <div style={{ background: 'var(--card-alt)', padding: 10, borderRadius: 8 }}>
                    <div style={{ color: 'var(--muted)', fontSize: '0.74rem' }}>Mean Anomaly</div>
                    <div className="mono" style={{ fontSize: '1.1rem', fontWeight: 700 }}>
                      {summary?.spc_control?.mean_anomaly ?? 0}
                    </div>
                  </div>
                  <div style={{ background: 'var(--card-alt)', padding: 10, borderRadius: 8 }}>
                    <div style={{ color: 'var(--muted)', fontSize: '0.74rem' }}>Upper Control Limit</div>
                    <div className="mono" style={{ fontSize: '1.1rem', fontWeight: 700 }}>
                      {summary?.spc_control?.ucl ?? 0}
                    </div>
                  </div>
                  <div style={{ background: 'var(--card-alt)', padding: 10, borderRadius: 8, gridColumn: '1 / -1' }}>
                    <div style={{ color: 'var(--muted)', fontSize: '0.74rem' }}>
                      IsolationForest Drift Outliers
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 2 }}>
                      <AlertTriangle size={15} color="var(--review)" />
                      <span className="mono" style={{ fontWeight: 700 }}>
                        {summary?.spc_control?.drift_alerts ?? 0} flagged
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              <div className="card">
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    marginBottom: 12,
                  }}
                >
                  <span style={{ fontWeight: 600, display: 'flex', alignItems: 'center', gap: 8 }}>
                    <ShieldCheck size={16} /> Model Performance
                  </span>
                  <button
                    className="btn"
                    style={{ padding: '4px 10px', fontSize: '0.76rem' }}
                    disabled={busy}
                    onClick={handleTrain}
                  >
                    {busy ? 'Training...' : 'Retrain + MLflow'}
                  </button>
                </div>

                {[
                  { label: 'Precision', val: modelMetrics?.precision ?? 0, color: 'var(--pass)' },
                  { label: 'Recall', val: modelMetrics?.recall ?? 0, color: 'var(--pass)' },
                  { label: 'F1 Score', val: modelMetrics?.f1_score ?? 0, color: 'var(--cyan)' },
                  { label: 'AUROC', val: modelMetrics?.auroc ?? 0, color: 'var(--accent)' },
                ].map((m) => (
                  <div key={m.label} style={{ marginBottom: 9 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem' }}>
                      <span>{m.label}</span>
                      <span className="mono">{(m.val * 100).toFixed(1)}%</span>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{ width: `${Math.min(100, m.val * 100)}%`, background: m.color }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </section>
          </>
        )}

        {activeTab === 'history' && (
          <section className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <h2 style={{ fontSize: '1.05rem' }}>Inspection History & Reports</h2>
              <div style={{ display: 'flex', gap: 6 }}>
                {['ALL', 'PASS', 'REVIEW', 'REJECT'].map((f) => (
                  <button
                    key={f}
                    className={`btn ${historyFilter === f ? 'btn-primary' : ''}`}
                    style={{ padding: '5px 10px', fontSize: '0.78rem' }}
                    onClick={() => setHistoryFilter(f)}
                  >
                    {f}
                  </button>
                ))}
              </div>
            </div>

            <table className="table">
              <thead>
                <tr>
                  <th>Part ID</th>
                  <th>Product</th>
                  <th>Station</th>
                  <th>Decision</th>
                  <th>Defect</th>
                  <th>Confidence</th>
                  <th>Report</th>
                </tr>
              </thead>
              <tbody>
                {filteredHistory.map((row) => (
                  <tr key={row.part_id}>
                    <td className="mono">{row.part_id}</td>
                    <td>{row.product_type}</td>
                    <td>{row.line_station}</td>
                    <td><span className={`badge badge-${row.decision}`}>{row.decision}</span></td>
                    <td>{row.defect_type}</td>
                    <td className="mono">{(row.confidence * 100).toFixed(1)}%</td>
                    <td>
                      <a
                        className="btn"
                        style={{ padding: '4px 8px', fontSize: '0.75rem', textDecoration: 'none' }}
                        href={`/api/inspections/${row.part_id}/report?fmt=markdown`}
                      >
                        <Download size={13} /> MD
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}

        {activeTab === 'mlops' && (
          <section className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
              <div>
                <h2 style={{ fontSize: '1.08rem' }}>Model Evaluation & MLflow Tracking</h2>
                <p style={{ color: 'var(--muted)', fontSize: '0.84rem' }}>
                  Run ID: <span className="mono">{modelMetrics?.mlflow_run_id || 'Not trained yet'}</span>
                </p>
              </div>
              <button className="btn btn-primary" disabled={busy} onClick={handleTrain}>
                <CheckCircle2 size={15} /> {busy ? 'Training...' : 'Run Training & Evaluation'}
              </button>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12, marginBottom: 18 }}>
              <div className="card" style={{ background: 'var(--card-alt)' }}>
                <div className="kpi-value">{((modelMetrics?.precision ?? 0) * 100).toFixed(1)}%</div>
                <div className="kpi-label">Test Precision</div>
              </div>
              <div className="card" style={{ background: 'var(--card-alt)' }}>
                <div className="kpi-value">{((modelMetrics?.recall ?? 0) * 100).toFixed(1)}%</div>
                <div className="kpi-label">Test Recall</div>
              </div>
              <div className="card" style={{ background: 'var(--card-alt)' }}>
                <div className="kpi-value">{((modelMetrics?.f1_score ?? 0) * 100).toFixed(1)}%</div>
                <div className="kpi-label">Test F1</div>
              </div>
              <div className="card" style={{ background: 'var(--card-alt)' }}>
                <div className="kpi-value">{((modelMetrics?.auroc ?? 0) * 100).toFixed(1)}%</div>
                <div className="kpi-label">Binary AUROC</div>
              </div>
            </div>

            {modelMetrics?.confusion_matrix?.length > 0 && (
              <div>
                <h3 style={{ fontSize: '0.92rem', marginBottom: 8 }}>Confusion Matrix (Test Split)</h3>
                <table className="table">
                  <thead>
                    <tr>
                      <th>True \ Pred</th>
                      {modelMetrics.classes.map((c) => (
                        <th key={c}>{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {modelMetrics.confusion_matrix.map((row, idx) => (
                      <tr key={idx}>
                        <td style={{ fontWeight: 600 }}>{modelMetrics.classes[idx]}</td>
                        {row.map((val, cIdx) => (
                          <td key={cIdx} className="mono">{val}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}
      </main>

      {showCalibrate && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(0,0,0,0.65)',
            display: 'grid',
            placeItems: 'center',
            zIndex: 50,
          }}
        >
          <div className="card" style={{ width: 380 }}>
            <h3 style={{ marginBottom: 12 }}>Calibrate Decision Thresholds</h3>
            <label style={{ display: 'block', fontSize: '0.84rem', marginBottom: 10 }}>
              Review Threshold: <span className="mono">{revThr}</span>
              <input
                type="range"
                min="0.1"
                max="0.8"
                step="0.05"
                value={revThr}
                onChange={(e) => setRevThr(parseFloat(e.target.value))}
                style={{ width: '100%' }}
              />
            </label>
            <label style={{ display: 'block', fontSize: '0.84rem', marginBottom: 16 }}>
              Reject Threshold: <span className="mono">{rejThr}</span>
              <input
                type="range"
                min="0.2"
                max="0.95"
                step="0.05"
                value={rejThr}
                onChange={(e) => setRejThr(parseFloat(e.target.value))}
                style={{ width: '100%' }}
              />
            </label>
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
              <button className="btn" onClick={() => setShowCalibrate(false)}>Cancel</button>
              <button className="btn btn-primary" onClick={handleSaveCalibration}>Save</button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
