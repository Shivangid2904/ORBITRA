import { AlertTriangle, Cpu, Database, Orbit, Server } from 'lucide-react'
import { Badge } from '../components/common/Badge'

const LIMITATIONS = [
  'Offline software-based research simulation only — no physical spacecraft hardware, RF link, ground station, or orbital control is involved.',
  'Uses processed Sentinel-2 L1C imagery from CloudSEN12+, not raw onboard sensor streams.',
  'The downlink queue is a deterministic byte-budget simulation (greedy skip-if-doesn’t-fit), not a real satellite communication protocol.',
  'Oracle Greedy uses ground-truth Clear-pixel counts and represents a non-deployable theoretical reference; Fractional Knapsack is a mathematical upper bound.',
  's2cloudless is a cloud-detection baseline, not a cloud-shadow detector; shadowed pixels may be scored as clear.',
  'No satellite imagery previews are displayed because raw TACO GeoTIFF rasters are not bundled with the web API.',
  'Historical Brightness comparison operators differ slightly between validation (<= threshold) and held-out test (< threshold); both are preserved for reproducibility.',
]

export function AboutPage() {
  return (
    <div className="stack">
      <div className="page-header">
        <div>
          <div className="eyebrow eyebrow-accent">Project Overview</div>
          <h1 className="page-title">About ORBITRA</h1>
          <p className="page-subtitle">
            ORBITRA (Satellite Image Triage under Limited Downlink) investigates whether semantic
            cloud segmentation can prioritise Earth-observation imagery before downlink to maximise
            useful, cloud-free pixels delivered under constrained bandwidth.
          </p>
        </div>
        <Badge tone="neutral">Stage 4 Demonstration</Badge>
      </div>

      <section className="grid grid-3">
        <div className="card stack" style={{ gap: 10 }}>
          <div className="row" style={{ gap: 8 }}>
            <Orbit size={18} color="var(--accent-primary)" />
            <h2 className="card-title">Problem Statement</h2>
          </div>
          <p className="muted" style={{ margin: 0, fontSize: 13.5 }}>
            Earth-observation satellites acquire far more imagery than limited orbital downlink
            windows can transmit. Downlinking heavily clouded scenes wastes scarce bandwidth and
            delays actionable clear imagery.
          </p>
        </div>

        <div className="card stack" style={{ gap: 10 }}>
          <div className="row" style={{ gap: 8 }}>
            <Server size={18} color="var(--accent-secondary)" />
            <h2 className="card-title">System Architecture</h2>
          </div>
          <p className="muted" style={{ margin: 0, fontSize: 13.5 }}>
            A modular Python research pipeline (<span className="mono">src/</span>) powers a FastAPI
            + Pydantic backend that exposes archived Stage 2/3 evidence, ground-truth-isolated
            observation catalogs, and a live downlink simulator to this React + TypeScript
            interface.
          </p>
        </div>

        <div className="card stack" style={{ gap: 10 }}>
          <div className="row" style={{ gap: 8 }}>
            <Cpu size={18} color="var(--accent-success)" />
            <h2 className="card-title">Technology Stack</h2>
          </div>
          <div className="row" style={{ gap: 6 }}>
            <Badge tone="cyan">FastAPI</Badge>
            <Badge tone="cyan">Pydantic</Badge>
            <Badge tone="indigo">React 19</Badge>
            <Badge tone="indigo">TypeScript</Badge>
            <Badge tone="indigo">Vite</Badge>
            <Badge tone="success">Recharts</Badge>
            <Badge tone="neutral">PyTorch / ONNX FP32</Badge>
          </div>
        </div>
      </section>

      <section className="card stack" style={{ gap: 12 }}>
        <div className="row" style={{ gap: 8 }}>
          <AlertTriangle size={18} color="var(--accent-warning)" />
          <h2 className="card-title">Scope, Assumptions &amp; Limitations</h2>
        </div>
        <ul style={{ margin: 0, paddingLeft: 20, display: 'flex', flexDirection: 'column', gap: 8 }}>
          {LIMITATIONS.map((item) => (
            <li key={item} className="muted" style={{ fontSize: 13.5 }}>
              {item}
            </li>
          ))}
        </ul>
      </section>

      <section className="card stack" style={{ gap: 10 }}>
        <div className="row" style={{ gap: 8 }}>
          <Database size={18} color="var(--accent-primary)" />
          <h2 className="card-title">References &amp; Attribution</h2>
        </div>
        <div className="muted" style={{ fontSize: 13.5, display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div>
            <strong>Dataset:</strong> CloudSEN12+ L1C expert-labelled subset (
            <a
              href="https://huggingface.co/datasets/isp-uv-es/cloudsen12plus-l1c-high-taco"
              target="_blank"
              rel="noreferrer"
            >
              isp-uv-es/cloudsen12plus-l1c-high-taco
            </a>
            , CC0-1.0 licence).
          </div>
          <div>
            <strong>Repository:</strong>{' '}
            <a
              href="https://github.com/Shivangid2904/ORBITRA"
              target="_blank"
              rel="noreferrer"
            >
              github.com/Shivangid2904/ORBITRA
            </a>
          </div>
        </div>
      </section>
    </div>
  )
}
