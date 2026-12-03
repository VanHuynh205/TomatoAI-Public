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
          <span className="masthead-name">Sổ tay cà chua</span>
          <span className="local-label">Xử lý trên máy</span>
        </div>
        <div className="intro">
          <h1>Nhận diện lá <span>cà chua</span></h1>
          <p>Đối chiếu ảnh lá và đọc hướng dẫn chăm sóc có nguồn.</p>
        </div>
      </header>
      <main id="main" tabIndex={-1}>
        {error ? <p role="alert" className="error">{error}</p> : session ? <Diagnosis api={session.api} /> : <p role="status">Đang kết nối ứng dụng desktop…</p>}
      </main>
      <footer>{session ? <><span title={session.health.model_version}>Mô hình: {modelLabel(session.health.model_version)}</span><span>Tri thức: {session.health.knowledge_version}</span></> : <span>Ứng dụng desktop · Tiếng Việt</span>}</footer>
    </div>
  );
}
