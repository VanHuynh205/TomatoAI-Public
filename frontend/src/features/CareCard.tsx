import { useEffect, useRef, useState, type MouseEvent } from 'react';
import { flushSync } from 'react-dom';
import { gsap } from 'gsap';
import Lenis from 'lenis';
import type { CareResponse } from '../api/client';

type Pesticide = NonNullable<CareResponse['vn_pesticide_reference']>[number];

const date = (iso: string) => new Intl.DateTimeFormat('vi-VN', { day: '2-digit', month: '2-digit', year: 'numeric' }).format(new Date(`${iso}T00:00:00`));

const paths = {
  leaf: 'M5 18C0 6 13 7 21 3c0 12-5 20-16 15Zm-2 3L15 10m-5 5v-4m0 4h5',
  cultural: 'M9 16a3 3 0 1 1-6 0 3 3 0 1 1 6 0Zm12 0a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM8 14 19 3M16 14 5 3',
  nutrition: 'M12 2C9 7 5 11 5 15a7 7 0 0 0 14 0c0-4-4-8-7-13Zm-3 13a3 3 0 0 0 3 3',
  ipm: 'M12 2c3 2 6 3 8 3v6c0 5-3 8-8 11-5-3-8-6-8-11V5c2 0 5-1 8-3Zm-4 10 3 3 5-6',
  warning: 'M10.3 4a2 2 0 0 1 3.4 0l8 14a2 2 0 0 1-1.7 3H4a2 2 0 0 1-1.7-3ZM12 9v5m0 3v.1',
  book: 'M12 6C9 4 5 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-3-1-7-1-10 1Zm0 0v14',
  upload: 'M12 16V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  chevron: 'm6 9 6 6 6-6',
};

export function GuideIcon({ name }: { name: keyof typeof paths }) {
  return (
    <svg className="guide-icon" aria-hidden="true" width="22" height="22" viewBox="0 0 24 24"
      fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round">
      <path d={paths[name]} />
    </svg>
  );
}

const groups = [
  { id: 'cultural', title: 'Cắt tỉa & vệ sinh' },
  { id: 'nutrition', title: 'Dinh dưỡng & tưới' },
  { id: 'ipm', title: 'IPM & sinh học' },
] as const;

function phiLabel(ref: Pesticide) {
  switch (ref.phi_status) {
    case 'verified':
      if (ref.phi_days != null) return `PHI: ${ref.phi_days} ngày (đã đối chiếu nhãn)`;
      return 'Chưa xác minh PHI — kiểm tra nhãn gốc';
    case 'conflicting': return 'PHI mâu thuẫn — đối chiếu nhãn gốc';
    case 'unverified': return 'Chưa xác minh PHI — kiểm tra nhãn gốc';
    case 'not_applicable': return 'Không áp dụng PHI';
  }
}

function SourceLinks({ ids, sources }: { ids: string[]; sources: CareResponse['sources'] }) {
  return (
    <p className="secondary">Căn cứ: {ids.map((id, index) => (
      <span key={id}>{index > 0 && ', '}<a href={`#source-${id}`}>nguồn {sources.findIndex(source => source.source_id === id) + 1}</a></span>
    ))}</p>
  );
}

export function CareCard({ card }: { card: CareResponse }) {
  const [linkError, setLinkError] = useState('');
  const actions = {
    cultural: card.actions.filter(({ category }) => category === 'cultural' || category === 'general' || category == null),
    nutrition: card.actions.filter(({ category }) => category === 'nutrition'),
    ipm: card.actions.filter(({ category }) => category === 'ipm'),
  };
  const [expanded, setExpanded] = useState({
    cultural: true, nutrition: actions.nutrition.length === 1, ipm: actions.ipm.length === 1,
  });
  const allOpen = groups.every(({ id }) => expanded[id]);
  const cancelScroll = useRef<(() => void) | null>(null);
  useEffect(() => () => cancelScroll.current?.(), [card]);

  function followReference(event: MouseEvent<HTMLElement>) {
    if (event.defaultPrevented || event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const anchor = event.target instanceof Element ? event.target.closest<HTMLAnchorElement>('a[href^="#"]') : null;
    const target = anchor && document.getElementById(anchor.hash.slice(1));
    if (!anchor || !target || !event.currentTarget.contains(target)) return;

    event.preventDefault();
    cancelScroll.current?.();
    const group = groups.find(({ id }) => target.id === `care-${id}`);
    if (group && !expanded[group.id]) {
      // Lenis measures the document when constructed, so reveal the content first.
      flushSync(() => setExpanded({ ...expanded, [group.id]: true }));
    }
    if (window.location.hash !== anchor.hash) window.history.pushState(null, '', anchor.hash);
    target.focus({ preventScroll: true });
    if (!window.matchMedia?.('(prefers-reduced-motion: no-preference)').matches) {
      target.scrollIntoView?.({ behavior: 'instant', block: 'start' });
      return;
    }

    const scroll = new Lenis({ smoothWheel: false, autoResize: false });
    const frame = (seconds: number) => scroll.raf(seconds * 1000);
    const finish = () => {
      gsap.ticker.remove(frame);
      scroll.destroy();
      cancelScroll.current = null;
    };
    cancelScroll.current = finish;
    scroll.on('virtual-scroll', finish);
    gsap.ticker.add(frame);
    scroll.scrollTo(target, { duration: 0.32, easing: t => 1 - (1 - t) ** 3, onComplete: finish });
  }

  async function openSource(url: string) {
    try {
      if (!window.pywebview?.api) throw new Error('Desktop bridge unavailable');
      await window.pywebview.api.open_external_url(url);
      setLinkError('');
    } catch {
      setLinkError('Không thể mở nguồn. Hãy mở ứng dụng desktop và kiểm tra trình duyệt mặc định.');
    }
  }
  return (
    <section className="care" aria-labelledby="care-heading" onClick={followReference}>
      <h2 id="care-heading">Thông tin chăm sóc: {card.name_vi}</h2>
      <p className="reference-notice">Thông tin tham khảo đã đối chiếu tài liệu; chưa thẩm định chuyên môn tại địa phương</p>
      <p className="secondary">Đối chiếu: <time dateTime={card.checked_at}>{date(card.checked_at)}</time> · {card.reviewer}</p>
      <div className="care-tools">
        <nav className="care-nav" aria-label="Mục trong thẻ chăm sóc">
          <a href="#care-symptoms">Dấu hiệu</a>
          {groups.map(({ id, title }) => <a key={id} href={`#care-${id}`}>{title}</a>)}
          <a href="#care-pesticides">Thuốc &amp; PHI</a>
          <a href="#care-sources">Nguồn tham khảo</a>
        </nav>
        <button type="button" className="toggle-all" onClick={() => setExpanded({
          cultural: !allOpen, nutrition: !allOpen, ipm: !allOpen,
        })}>{allOpen ? 'Thu gọn' : 'Mở tất cả'}</button>
      </div>

      <h3 id="care-symptoms" tabIndex={-1}><GuideIcon name="leaf" />Dấu hiệu cần đối chiếu</h3>
      {card.disease_overview && <p>{card.disease_overview}</p>}
      <ul>{card.symptoms.map((text, index) => <li key={index}>{text}</li>)}</ul>
      <h4>Dễ nhầm với</h4>
      <ul>{card.confusable_conditions.map((text, index) => <li key={index}>{text}</li>)}</ul>
      <h4>Quan sát thêm</h4>
      <ul>{card.observe_next.map((text, index) => <li key={index}>{text}</li>)}</ul>

      {groups.map(({ id, title }) => (
        <div className="action-group" key={id}>
          <h3>
            <button type="button" id={`care-${id}`} aria-expanded={expanded[id]} aria-controls={`actions-${id}`}
              onClick={() => setExpanded({ ...expanded, [id]: !expanded[id] })}>
              <GuideIcon name={id} />{title}<GuideIcon name="chevron" />
            </button>
          </h3>
          <div id={`actions-${id}`} hidden={!expanded[id]}>
            {actions[id].length ? <ul className="actions">{actions[id].map((action, index) => (
              <li key={index}>
                <p>
                  {(action.category == null || action.category === 'general') && <span className="badge">Hướng dẫn chung</span>}
                  {action.timing_stage && <span className="badge">{action.timing_stage}</span>}
                  {action.text}
                </p>
                <p className="secondary">Điều kiện áp dụng: {action.applicability}</p>
                <SourceLinks ids={action.source_ids} sources={card.sources} />
              </li>
            ))}</ul> : <p className="secondary">Chưa có hướng dẫn cho mục này.</p>}
          </div>
        </div>
      ))}

      <h3 id="care-pesticides" tabIndex={-1}>Thuốc &amp; PHI</h3>
      <p className="warning"><GuideIcon name="warning" />Trước khi dùng thuốc, kiểm tra nhãn gốc về cây trồng, đối tượng phòng trừ và thời gian cách ly (PHI). Thông tin dưới đây chỉ để đối chiếu.</p>
      {card.vn_pesticide_reference?.length ? card.vn_pesticide_reference.map((ref, index) => (
        <div className="pesticide" key={index}>
          <h4>{ref.product_or_active}</h4>
          <p>Hoạt chất: {ref.active_ingredients.join(', ')}</p>
          <div className="reference-badges">
            {ref.frac_irac?.map(({ system, code }) => <span key={`${system}-${code}`} className="badge">{system} {code}</span>)}
            <span className="badge phi" data-status={ref.phi_status}>{phiLabel(ref)}</span>
          </div>
          <p>Cây trồng: {ref.crop} · Đối tượng: {ref.target_issue}</p>
          <p>Điều kiện áp dụng: {ref.applicability}</p>
          <p className="safety">Lưu ý an toàn: {ref.safety_note}</p>
          <p className="secondary">Cơ sở pháp lý: {ref.legal_basis}</p>
          <p className="secondary">Ngày đối chiếu: <time dateTime={ref.checked_at}>{date(ref.checked_at)}</time></p>
          <SourceLinks ids={ref.source_ids} sources={card.sources} />
        </div>
      )) : <p className="empty-reference">Thẻ này chưa có thông tin tham khảo về thuốc bảo vệ thực vật tại Việt Nam.</p>}

      <h3>Giới hạn thông tin</h3>
      <ul>{card.limits.map((text, index) => <li key={index}>{text}</li>)}</ul>
      <div className="source-heading">
        <GuideIcon name="book" />
        <h3 id="care-sources" tabIndex={-1}>Nguồn tham khảo</h3>
      </div>
      <p className="secondary">Liên kết mở trong trình duyệt ngoài và cần kết nối mạng.</p>
      <ol className="sources">{card.sources.map((source, index) => (
        <li key={source.source_id} id={`source-${source.source_id}`} tabIndex={-1}>
          <a href={source.url} onClick={(event) => { event.preventDefault(); void openSource(source.url); }} onAuxClick={(event) => event.preventDefault()}>Nguồn {index + 1}: {new URL(source.url).hostname} — {source.locator}</a>
          <p>{source.origin_scope && <><span className="badge">{source.origin_scope === 'vn' ? 'VN' : 'Quốc tế'}</span>{' '}</>}Phạm vi: {source.geographic_scope}</p>
          <details><summary>Thông tin đối chiếu nguồn</summary>
            <p>Mã nguồn: {source.source_id}. Ngày kiểm tra: {source.checked_at}.</p>
            <p>{source.rights_basis}</p><p>{source.rights_evidence}</p>
          </details>
        </li>
      ))}</ol>
      {linkError && <p role="alert" className="error">{linkError}</p>}
    </section>
  );
}
