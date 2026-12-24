import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { gsap } from 'gsap';
import { ApiError, type CareResponse, type PredictResponse, type createApiClient } from '../api/client';
import { CareCard, GuideIcon } from './CareCard';
import { className, fileSize, percent } from '../format';

const categoryLabel = { disease: 'Bệnh', pest: 'Sâu hại', healthy: 'Lá khỏe' };
const ACCEPTED_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'image/bmp', 'image/x-ms-bmp', 'image/x-bmp'];
const EXT_MIME: Record<string, string> = {
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.bmp': 'image/bmp',
};

function errorMessage(error: unknown): string {
  if (error instanceof DOMException && error.name === 'TimeoutError') return 'Ứng dụng xử lý quá 30 giây nên đã dừng chờ. Hãy đợi một chút rồi thử lại.';
  if (!(error instanceof ApiError)) return 'Không thể kết nối dịch vụ nhận diện trên máy. Hãy khởi động lại ứng dụng.';
  switch (error.code) {
    case 'busy': return 'Ứng dụng đang nhận diện ảnh trước. Chờ một chút rồi bấm Nhận diện để thử lại.';
    case 'payload_too_large': return 'Ảnh vượt giới hạn 10 MB. Hãy chọn ảnh nhỏ hơn.';
    case 'image_too_large': return 'Ảnh vượt 20 triệu điểm ảnh. Hãy giảm kích thước ảnh rồi thử lại.';
    case 'unsupported_image': return 'Tệp không phải ảnh JPEG, PNG, WebP hoặc BMP hợp lệ. Hãy chọn ảnh khác.';
    case 'invalid_input': return 'Không đọc được tệp ảnh. Hãy chọn một ảnh JPEG, PNG, WebP hoặc BMP khác.';
    case 'care_not_found': return 'Không tìm thấy thẻ chăm sóc phù hợp. Hãy kiểm tra gói dữ liệu của ứng dụng.';
    case 'model_unavailable': return 'Mô hình chưa xử lý được ảnh này. Hãy bấm Nhận diện để thử lại hoặc chọn ảnh khác.';
    case 'unauthorized':
    case 'forbidden_host':
    case 'forbidden_origin': return 'Phiên làm việc không hợp lệ. Hãy mở lại ứng dụng desktop.';
    default: return 'Chưa thể hoàn tất nhận diện. Hãy thử lại hoặc khởi động lại ứng dụng.';
  }
}

export function Diagnosis({ api }: { api: ReturnType<typeof createApiClient> }) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [card, setCard] = useState<CareResponse | null>(null);
  const [phase, setPhase] = useState<'idle' | 'predict' | 'care'>('idle');
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);
  const sequence = useRef(0);
  const request = useRef<AbortController | null>(null);
  const previewImage = useRef<HTMLImageElement>(null);
  const resultRegion = useRef<HTMLElement>(null);
  const busy = phase !== 'idle';

  useEffect(() => {
    if (!file) { setPreview(''); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  useEffect(() => () => { sequence.current++; request.current?.abort(); }, []);
  useEffect(() => {
    const preventNavigation = (event: DragEvent) => event.preventDefault();
    window.addEventListener('dragover', preventNavigation);
    window.addEventListener('drop', preventNavigation);
    return () => {
      window.removeEventListener('dragover', preventNavigation);
      window.removeEventListener('drop', preventNavigation);
    };
  }, []);

  useLayoutEffect(() => {
    const image = previewImage.current;
    if (!preview || !image || !window.matchMedia) return;
    const motion = gsap.matchMedia();
    motion.add('(prefers-reduced-motion: no-preference)', () => {
      gsap.from(image, { opacity: 0.55, scale: 0.98, duration: 0.24, ease: 'power3.out', clearProps: 'opacity,transform' });
    });
    return () => motion.revert();
  }, [preview]);

  useLayoutEffect(() => {
    const region = resultRegion.current;
    if (!result || !region || !window.matchMedia) return;
    const motion = gsap.matchMedia(region);
    motion.add('(prefers-reduced-motion: no-preference)', () => {
      gsap.from('[data-result-reveal]', {
        opacity: 0.6, y: 6, duration: 0.28, stagger: 0.04, ease: 'power3.out', clearProps: 'opacity,transform',
      });
    });
    return () => motion.revert();
  }, [result]);

  useEffect(() => {
    // Small windows stack the result below the fold; bring it into view without moving focus.
    if (!result) return;
    const smooth = window.matchMedia?.('(prefers-reduced-motion: no-preference)').matches;
    resultRegion.current?.scrollIntoView?.({ behavior: smooth ? 'smooth' : 'instant', block: 'nearest' });
  }, [result]);

  function select(next: File | undefined) {
    // Cancelling the picker or choosing an invalid file keeps the current image and result.
    if (!next) return;
    let candidate = next;
    if (!candidate.type) {
      const dot = candidate.name.lastIndexOf('.');
      const inferred = dot >= 0 ? EXT_MIME[candidate.name.slice(dot).toLowerCase()] : undefined;
      if (inferred) {
        candidate = new File([candidate], candidate.name, { type: inferred, lastModified: candidate.lastModified });
      }
    }
    const invalid = !ACCEPTED_TYPES.includes(candidate.type) ? `Tệp “${next.name}” không phải ảnh JPEG, PNG, WebP hoặc BMP. Hãy chọn ảnh khác.`
      : candidate.size > 10_000_000 ? `Ảnh “${next.name}” vượt giới hạn 10 MB. Hãy chọn ảnh nhỏ hơn.`
      : candidate.size === 0 ? `Tệp “${next.name}” rỗng. Hãy chọn ảnh khác.` : '';
    if (invalid) { setError(invalid); return; }
    sequence.current++;
    request.current?.abort();
    setResult(null); setCard(null); setError(''); setPhase('idle'); setFile(candidate);
  }

  async function openReferenceCare(classId: string) {
    if (!result || busy) return;
    const current = ++sequence.current;
    const controller = new AbortController();
    request.current?.abort(); request.current = controller;
    setCard(null); setError(''); setPhase('care');
    try {
      const care = await api.care(classId, controller.signal);
      if (current !== sequence.current) return;
      if (care.class_id !== classId || care.knowledge_version !== result.knowledge_version) {
        setError('Thẻ chăm sóc không khớp với nhãn hoặc phiên bản tri thức của kết quả. Hãy kiểm tra gói dữ liệu và thử lại.');
        return;
      }
      setCard(care);
    } catch (failure) {
      if (current === sequence.current && !controller.signal.aborted) setError(errorMessage(failure));
    } finally {
      if (current === sequence.current) setPhase('idle');
    }
  }

  async function recognize() {
    if (!file || busy) return;
    const current = ++sequence.current;
    const controller = new AbortController();
    request.current?.abort(); request.current = controller;
    setResult(null); setCard(null); setError(''); setPhase('predict');
    try {
      const prediction = await api.predict(file, controller.signal);
      if (current !== sequence.current) return;
      setResult(prediction);
      if (prediction.status === 'ok' && prediction.care_card_id) {
        setPhase('care');
        const care = await api.care(prediction.care_card_id, controller.signal);
        if (current !== sequence.current) return;
        if (care.class_id !== prediction.class_id || care.knowledge_version !== prediction.knowledge_version) {
          setError('Thẻ chăm sóc không khớp với nhãn hoặc phiên bản tri thức của kết quả. Hãy kiểm tra gói dữ liệu và thử lại.');
          return;
        }
        setCard(care);
      }
    } catch (failure) {
      if (current === sequence.current && !controller.signal.aborted) setError(errorMessage(failure));
    } finally {
      if (current === sequence.current) setPhase('idle');
    }
  }

  const hasAllEightLeafScores = result?.top_k.length === 8;
  const nonLeafScore = hasAllEightLeafScores && result
    ? Math.max(0, 1 - result.top_k.reduce((sum, item) => sum + item.score, 0))
    : null;
  const suggested = result?.status === 'uncertain' && hasAllEightLeafScores && nonLeafScore !== null
    && result.top_k[0] && result.top_k[0].score > nonLeafScore + 1e-12
    ? result.top_k[0]
    : null;
  const score = result?.status === 'ok'
    ? result.top_k.find((item) => item.class_id === result.class_id)?.score
    : suggested?.score;
  const status = phase === 'predict' ? 'Đang nhận diện ảnh…' : phase === 'care' ? 'Đang tải thông tin chăm sóc…'
    : error ? 'Chưa thể tiếp tục. Xem thông báo lỗi.'
    : suggested ? (card ? `Đang xem thẻ chăm sóc tham khảo: ${card.name_vi}.` : `Đã có gợi ý cần đối chiếu: ${className(suggested.class_id)}.`)
    : result?.status === 'uncertain' ? 'Đã có kết quả: chưa đủ cơ sở xác định.'
    : result ? (card ? `Đã có kết quả: ${card.name_vi}.` : 'Đã có kết quả nhận diện.')
    : file ? 'Ảnh đã sẵn sàng để nhận diện.' : 'Chưa chọn ảnh.';
  return (
    <div className="diagnosis-layout">
      <section className="image-panel" aria-labelledby="image-heading">
        <h2 id="image-heading">Ảnh cần nhận diện</h2>
        <p className="secondary">Chọn ảnh rõ nét của một lá, thấy đủ phiến lá.</p>
        {preview && <div className="preview"><img ref={previewImage} src={preview} alt="Ảnh lá đã chọn" /></div>}
        <label
          className={`file-label${preview ? ' has-preview' : ''}`}
          htmlFor="leaf-image"
          data-dragging={dragging}
          onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
          onDragLeave={(event) => {
            if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false);
          }}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            select(event.dataTransfer.files[0]);
          }}
        >
          <GuideIcon name="upload" />
          <span>Chọn ảnh lá</span>
          <span className="drop-hint" aria-hidden="true">{dragging ? 'Thả ảnh tại đây' : 'hoặc kéo ảnh vào đây'}</span>
          <input id="leaf-image" aria-label="Chọn ảnh lá" type="file" accept="image/jpeg,image/jpg,image/png,image/webp,image/bmp,image/x-ms-bmp,image/x-bmp,.jpg,.jpeg,.png,.webp,.bmp"
            aria-describedby={file ? 'image-limits image-name' : 'image-limits'}
            onChange={(event) => {
              select(event.target.files?.[0]);
              event.target.value = '';
            }} />
        </label>
        <p id="image-limits" className="secondary">JPEG, PNG, WebP hoặc BMP · Tối đa 10 MB, 20 triệu điểm ảnh</p>
        {file && <p id="image-name" className="filename"><strong>{file.name}</strong><span>{fileSize(file.size)}</span></p>}
        <button className="primary" disabled={!file || busy} onClick={() => void recognize()}>Nhận diện<GuideIcon name="arrow" /></button>
        <p role="status" aria-live="polite" className="status" data-phase={phase}>
          <span className="status-mark" data-ready={Boolean(file)} aria-hidden="true" />{status}
        </p>
        <p className="privacy">Ảnh được xử lý trên máy, không lưu sau phiên.</p>
      </section>

      <div className="reading-panel">
        {error && <p role="alert" className="error">{error}</p>}
        <section ref={resultRegion} className={`result ${result?.status === 'uncertain' ? 'uncertain' : card?.category ?? ''}`} aria-labelledby="result-heading" aria-busy={busy}>
          <h2 id="result-heading">Kết quả nhận diện</h2>
          {!result && !error && <div className="result-placeholder">
            <GuideIcon name="leaf" />
            <h3>{busy ? 'Đang xem ảnh của bạn' : 'Nhận diện để bắt đầu đối chiếu'}</h3>
            {!busy && <p>{file ? 'Bấm Nhận diện để đối chiếu ảnh đã chọn.' : 'Chọn ảnh rồi bấm Nhận diện. Kết quả và thông tin chăm sóc có nguồn sẽ xuất hiện tại đây.'}</p>}
          </div>}
          {result && <div className="result-line" data-result-reveal>
            <h3 className="result-title">
              {suggested ? `Gợi ý cần đối chiếu: ${className(suggested.class_id)}`
                : result.status === 'uncertain' ? 'Chưa đủ cơ sở xác định'
                : card?.name_vi ?? (result.class_id ? className(result.class_id) : 'Đã nhận diện ảnh')}
            </h3>
            {suggested ? <span className="badge">Dưới ngưỡng</span>
              : (card || result.status === 'uncertain') && (
                <span className="badge">{card ? categoryLabel[card.category] : 'Chưa rõ'}</span>
              )}
          </div>}
          {suggested && <p data-result-reveal>Mô hình xếp hạng nhãn này cao nhất nhưng chưa đạt ngưỡng chuẩn. Hãy đối chiếu thêm dấu hiệu trên lá trước khi mở thẻ chăm sóc.</p>}
          {result?.status === 'uncertain' && !suggested &&
            <p data-result-reveal>Hãy thử ảnh rõ hơn, đủ ánh sáng và chỉ có một lá. Kết quả này chưa chọn được thẻ chăm sóc.</p>
          }
          {(result?.status === 'ok' || suggested !== null) && score !== undefined && <div className="score" data-result-reveal>
            <div className="score-line">
              <p>{suggested ? 'Điểm mô hình cho nhãn gợi ý: ' : 'Điểm mô hình cho nhãn này: '}<span className="score-value">{percent(score)}</span></p>
              <div className="score-bar" role="presentation"><span style={{ width: `${score * 100}%` }} /></div>
            </div>
            <p className="secondary">{suggested ? 'Điểm chưa đạt ngưỡng chuẩn, không phải xác nhận bệnh học' : 'Điểm xếp hạng mô hình, không phải xác nhận bệnh học'}</p>
          </div>}
          {suggested && <div className="reference-actions" data-result-reveal>
            <button type="button" className="toggle-all" disabled={busy} onClick={() => void openReferenceCare(suggested.class_id)}>
              {card?.class_id === suggested.class_id
                ? `Đang xem thẻ tham khảo: ${className(suggested.class_id)}`
                : `Xem thẻ chăm sóc gợi ý: ${className(suggested.class_id)}`}
            </button>
          </div>}
          {result && <>
            {result.warnings.length > 0 && <div role="note" className="warning">
              <GuideIcon name="warning" />
              <div>{result.warnings.map((warning, index) => <p key={index}>{warning}</p>)}</div>
            </div>}
            <details className="prediction-details">
              <summary>{hasAllEightLeafScores ? 'Xem điểm 8 nhóm lá' : 'Xem điểm các nhãn'}</summary>
              <dl>{result.top_k.map((item) => (
                <div key={item.class_id}>
                  <dt>{suggested ? (
                    <button type="button" className="candidate-link" disabled={busy} onClick={() => void openReferenceCare(item.class_id)}>
                      {className(item.class_id)}
                    </button>
                  ) : className(item.class_id)}</dt>
                  <dd>{percent(item.score)}</dd>
                </div>
              ))}</dl>
              {hasAllEightLeafScores && nonLeafScore !== null && (
                <p className="secondary">Nhóm loại trừ — Không phải lá cà chua: {percent(nonLeafScore)}</p>
              )}
              <p className="secondary">Mô hình: {result.model_version}<br />Tri thức: {result.knowledge_version}</p>
            </details>
          </>}
        </section>
        {card && result && (result.status === 'ok' || suggested !== null) && <CareCard key={`${card.class_id}-${card.knowledge_version}`} card={card} />}
      </div>
    </div>
  );
}
