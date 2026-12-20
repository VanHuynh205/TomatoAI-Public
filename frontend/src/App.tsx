import { useEffect, useState } from 'react';
import { createApiClient, type HealthResponse } from './api/client';
import { Diagnosis } from './features/Diagnosis';
import { modelLabel } from './format';

export function App() {
  const [session, setSession] = useState<{ api: ReturnType<typeof createApiClient>; health: HealthResponse } | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    let started = false;
    const timeout = window.setTimeout(() => {
      if (active) setError('Chưa kết nối được ứng dụng desktop. Hãy đóng cửa sổ và khởi động lại ứng dụng.');
    }, 30_000);
    async function connect() {
      if (started || !window.pywebview?.api) return;
      started = true;
      try {
        const token = await window.pywebview.api.get_session_token();
        const api = createApiClient(token);
        const health = await api.health();
        if (!health.ready) throw new Error('Not ready');
        if (active) { setSession({ api, health }); setError(''); }
      } catch {
        if (active) setError('Dịch vụ nhận diện chưa sẵn sàng. Hãy khởi động lại ứng dụng và kiểm tra gói mô hình, tri thức.');
      } finally { window.clearTimeout(timeout); }
    }
    const ready = () => { void connect(); };
    window.addEventListener('pywebviewready', ready);
    ready();
    return () => { active = false; window.clearTimeout(timeout); window.removeEventListener('pywebviewready', ready); };
  }, []);
  return (
    <div className="app-shell">
      <a className="skip-link" href="#main">Đến nội dung nhận diện</a>
      <header className="app-header">
        <div className="masthead">
          <svg aria-hidden="true" width="36" height="36" viewBox="0 0 36 36" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round">
            <path d="M17 12C6 7 1 18 6 26c3 5 8 6 12 5 4 1 9 0 12-5 5-8 0-19-11-14" stroke="var(--tomato)" />
            <path d="M18 12c-1-4 1-7 5-9m-5 9c-1-4-6-6-10-5 1 4 5 6 10 5Zm0 0-6 5m6-5 6 5m-6-5 9-4" />
          </svg>
          <h1>Sổ tay <span>cà chua</span></h1>
        </div>
        <div className="intro">
          <p>Nhận diện lá và tra cứu cách chăm sóc</p>
          <span className="local-label">Xử lý trên máy</span>
        </div>
      </header>
      <main id="main" tabIndex={-1}>
        {error ? <p role="alert" className="error">{error}</p> : session ? <Diagnosis api={session.api} /> : <p role="status">Đang kết nối ứng dụng desktop…</p>}
      </main>
      <footer>{session ? <><span title={session.health.model_version}>Mô hình: {modelLabel(session.health.model_version)}</span><span>Tri thức: {session.health.knowledge_version}</span></> : <span>Ứng dụng desktop · Tiếng Việt</span>}</footer>
    </div>
  );
}
