import { act, createEvent, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { ApiError, type CareResponse, type PredictResponse } from '../api/client';
import fixtures from '../../tests/fixtures/expected.json';
import { Diagnosis } from './Diagnosis';

const prediction = fixtures.prediction as PredictResponse;
const card = fixtures.care as CareResponse;
const uncertain = fixtures.uncertain as PredictResponse;
const newFile = (name = 'leaf.png') => new File(['synthetic'], name, { type: 'image/png' });
function api() {
  return {
    health: vi.fn(),
    predict: vi.fn<(file: File, signal?: AbortSignal) => Promise<PredictResponse>>().mockResolvedValue(prediction),
    care: vi.fn<(id: string, signal?: AbortSignal) => Promise<CareResponse>>().mockResolvedValue(card),
  };
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}
let revoke: ReturnType<typeof vi.fn>;
beforeEach(() => {
  let sequence = 0;
  revoke = vi.fn();
  Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: vi.fn(() => `blob:test-${++sequence}`) });
  Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: revoke });
  window.pywebview = { api: { get_session_token: async () => 'test-session', open_external_url: vi.fn(async () => undefined) } };
});
afterEach(() => { delete window.pywebview; });

it('shows the exact nonzero file size and layout-independent instructions', async () => {
  render(<Diagnosis api={api()} />);
  expect(screen.getByText('Chọn ảnh rồi bấm Nhận diện. Kết quả và thông tin chăm sóc có nguồn sẽ xuất hiện tại đây.')).toBeVisible();
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  expect(screen.getByText('9 B')).toBeVisible();
});

it('requires an image, announces loading, and maps the returned card name', async () => {
  const client = api();
  const pending = deferred<PredictResponse>();
  client.predict.mockReturnValue(pending.promise);
  render(<Diagnosis api={client} />);
  const button = screen.getByRole('button', { name: 'Nhận diện' });
  expect(button).toBeDisabled();
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  expect(screen.getByAltText('Ảnh lá đã chọn')).toHaveAttribute('src', 'blob:test-1');
  await userEvent.click(button);
  expect(button).toBeDisabled();
  expect(screen.getByRole('status')).toHaveTextContent('Đang nhận diện');
  await act(async () => { pending.resolve(prediction); });
  expect(await screen.findByRole('heading', { name: 'Lá khỏe theo nhãn dữ liệu' })).toBeVisible();
  expect(screen.getByRole('region', { name: /^Thông tin chăm sóc/ })).toBeVisible();
  const score = screen.getByText('Điểm mô hình cho nhãn này:');
  expect(score).toBeVisible();
  expect(score).toHaveTextContent(/^Điểm mô hình cho nhãn này: 80%$/);
  expect(screen.getByText('Lá khỏe')).toBeVisible();
  expect(screen.getByText('Điểm xếp hạng mô hình, không phải xác nhận bệnh học')).toBeVisible();
  expect(screen.getByRole('presentation').firstElementChild).toHaveStyle({ width: '80%' });
  expect(screen.getByText('Thông tin tham khảo đã đối chiếu tài liệu; chưa thẩm định chuyên môn tại địa phương')).toBeVisible();
  expect(client.care).toHaveBeenCalledWith('healthy', expect.any(AbortSignal));
});

it('shows uncertain status without requesting or rendering care', async () => {
  const client = api();
  client.predict.mockResolvedValue(uncertain);
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByRole('heading', { name: 'Chưa đủ cơ sở xác định' })).toBeVisible();
  expect(screen.getByText('Chưa rõ')).toBeVisible();
  expect(screen.queryByRole('presentation')).not.toBeInTheDocument();
  expect(client.care).not.toHaveBeenCalled();
  expect(screen.queryByRole('region', { name: /^Thông tin chăm sóc/ })).not.toBeInTheDocument();
});

it.each(['prediction', 'care'] as const)('ignores an old %s after selecting another image', async (stage) => {
  const client = api();
  const oldPrediction = deferred<PredictResponse>();
  const oldCare = deferred<CareResponse>();
  if (stage === 'prediction') client.predict.mockReturnValueOnce(oldPrediction.promise);
  else client.care.mockReturnValueOnce(oldCare.promise);
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile('old.png'));
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  if (stage === 'care') await waitFor(() => expect(client.care).toHaveBeenCalledTimes(1));
  const signal = client.predict.mock.calls[0][1];
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile('new.png'));
  expect(signal?.aborted).toBe(true);
  await act(async () => {
    oldPrediction.resolve({ ...prediction, class_id: 'early_blight', care_card_id: 'early_blight' });
    oldCare.resolve({ ...card, class_id: 'early_blight', name_vi: 'Đốm vòng' });
  });
  expect(screen.queryByText('Đốm vòng')).not.toBeInTheDocument();
  expect(screen.queryByRole('region', { name: /^Thông tin chăm sóc/ })).not.toBeInTheDocument();
  expect(revoke).toHaveBeenCalledWith('blob:test-1');
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByRole('heading', { name: 'Lá khỏe theo nhãn dữ liệu' })).toBeVisible();
});

it('aborts pending work and releases the preview on unmount', async () => {
  const client = api();
  client.predict.mockReturnValue(new Promise(() => {}));
  const { unmount } = render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  const signal = client.predict.mock.calls[0][1];
  unmount();
  expect(signal?.aborted).toBe(true);
  expect(revoke).toHaveBeenCalledWith('blob:test-1');
});

it('shows busy without automatic retries and allows an explicit retry', async () => {
  const client = api();
  client.predict.mockRejectedValueOnce(new ApiError(429, 'busy', 'busy'));
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('đang nhận diện');
  expect(client.predict).toHaveBeenCalledTimes(1);
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByRole('heading', { name: 'Lá khỏe theo nhãn dữ liệu' })).toBeVisible();
});

it('tells a timeout apart from a lost connection and allows a retry', async () => {
  const client = api();
  client.predict.mockRejectedValueOnce(new DOMException('timeout', 'TimeoutError')).mockRejectedValueOnce(new TypeError('Failed to fetch'));
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('quá 30 giây');
  expect(screen.getByRole('alert')).not.toHaveTextContent('khởi động lại');
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByText(/Không thể kết nối dịch vụ/)).toBeVisible();
});

it.each([[413, 'payload_too_large'], [503, 'model_unavailable'], [500, 'internal_error']] as const)('shows API %i as an error without a card', async (status, code) => {
  const client = api();
  client.predict.mockRejectedValue(new ApiError(status, code, 'server failure'));
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByRole('alert')).not.toBeEmptyDOMElement();
  expect(screen.queryByRole('region', { name: /^Thông tin chăm sóc/ })).not.toBeInTheDocument();
});

it('rejects unsupported or oversized input before calling the API', async () => {
  const client = api();
  render(<Diagnosis api={client} />);
  const input = screen.getByLabelText('Chọn ảnh lá');
  fireEvent.change(input, { target: { files: [new File(['x'], 'file.txt', { type: 'text/plain' })] } });
  expect(screen.getByRole('alert')).toHaveTextContent('JPEG, PNG, WebP hoặc BMP');
  const large = new File([new Uint8Array(10_000_001)], 'large.png', { type: 'image/png' });
  fireEvent.change(input, { target: { files: [large] } });
  expect(screen.getByRole('alert')).toHaveTextContent('10 MB');
  expect(client.predict).not.toHaveBeenCalled();
});

it('keeps the current image and result when a rejected file or a cancelled picker follows', async () => {
  render(<Diagnosis api={api()} />);
  const input = screen.getByLabelText('Chọn ảnh lá');
  await userEvent.upload(input, newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByRole('heading', { name: 'Lá khỏe theo nhãn dữ liệu' })).toBeVisible();
  expect(screen.getByRole('status')).toHaveTextContent('Đã có kết quả: Lá khỏe theo nhãn dữ liệu.');
  fireEvent.change(input, { target: { files: [] } });
  fireEvent.change(input, { target: { files: [new File(['x'], 'notes.txt', { type: 'text/plain' })] } });
  expect(screen.getByRole('alert')).toHaveTextContent('Tệp “notes.txt” không phải ảnh JPEG, PNG, WebP hoặc BMP.');
  expect(screen.getByRole('status')).toHaveTextContent('Chưa thể tiếp tục. Xem thông báo lỗi.');
  expect(screen.getByAltText('Ảnh lá đã chọn')).toHaveAttribute('src', 'blob:test-1');
  expect(screen.getByRole('heading', { name: 'Lá khỏe theo nhãn dữ liệu' })).toBeVisible();
  expect(screen.getByRole('region', { name: /^Thông tin chăm sóc/ })).toBeVisible();
  expect(revoke).not.toHaveBeenCalled();
});

it('shows source, geographic limits, review date, and opens the external bridge', async () => {
  render(<Diagnosis api={api()} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  const source = await screen.findByRole('link', { name: /example.com/ });
  await userEvent.click(source);
  expect(window.pywebview?.api.open_external_url).toHaveBeenCalledWith('https://example.com/fixture');
  expect(screen.getAllByText(/Synthetic fixture only/).length).toBeGreaterThan(0);
  expect(screen.getByText(/02\/11\/2026/)).toBeVisible();
  expect(screen.getByText('Synthetic fixture; no clinical or agronomic validity')).toBeVisible();
});

it('moves keyboard focus to the selected care section with an instant scroll when motion is unavailable', async () => {
  const originalUrl = window.location.href;
  vi.stubGlobal('matchMedia', undefined);
  try {
    render(<Diagnosis api={api()} />);
    await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
    await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
    const link = await screen.findByRole('link', { name: 'Nguồn tham khảo' });
    const heading = screen.getByRole('heading', { name: 'Nguồn tham khảo' });
    heading.scrollIntoView = vi.fn();
    link.focus();
    await userEvent.keyboard('{Enter}');
    expect(window.location.hash).toBe('#care-sources');
    expect(heading).toHaveFocus();
    expect(heading.scrollIntoView).toHaveBeenCalledWith({ behavior: 'instant', block: 'start' });
    expect(window.pywebview?.api.open_external_url).not.toHaveBeenCalled();
  } finally {
    window.history.replaceState(null, '', originalUrl);
    vi.unstubAllGlobals();
  }
});

it('reports care lookup failure without stale care content', async () => {
  const client = api();
  client.care.mockRejectedValue(new ApiError(404, 'care_not_found', 'missing'));
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('thẻ chăm sóc');
  expect(screen.queryByRole('region', { name: /^Thông tin chăm sóc/ })).not.toBeInTheDocument();
});

it('accepts a dropped image and keeps it and its result after a rejected drop', async () => {
  const client = api();
  render(<Diagnosis api={client} />);
  const input = screen.getByLabelText('Chọn ảnh lá');
  const zone = input.closest('label')!;
  const image = newFile('garden.png');
  expect(fireEvent.dragOver(zone)).toBe(false);
  expect(zone).toHaveAttribute('data-dragging', 'true');
  expect(fireEvent.drop(zone, { dataTransfer: { files: [image] } })).toBe(false);
  expect(zone).toHaveAttribute('data-dragging', 'false');
  expect(screen.getByText('garden.png')).toBeVisible();
  input.focus();
  await userEvent.tab();
  expect(screen.getByRole('button', { name: 'Nhận diện' })).toHaveFocus();
  await userEvent.keyboard('{Enter}');
  const care = await screen.findByRole('region', { name: /^Thông tin chăm sóc/ });
  expect(client.predict).toHaveBeenCalledWith(image, expect.any(AbortSignal));
  fireEvent.drop(input, { dataTransfer: { files: [new File(['x'], 'bad.txt', { type: 'text/plain' })] } });
  expect(screen.getByRole('alert')).toHaveTextContent('Tệp “bad.txt” không phải ảnh JPEG, PNG, WebP hoặc BMP.');
  expect(screen.getByAltText('Ảnh lá đã chọn')).toHaveAttribute('src', 'blob:test-1');
  expect(care).toBeVisible();
  expect(revoke).not.toHaveBeenCalled();
});

it('blocks WebView drag navigation outside the picker only while mounted', () => {
  const { unmount } = render(<Diagnosis api={api()} />);
  expect(fireEvent.dragOver(document.body)).toBe(false);
  expect(fireEvent.drop(document.body)).toBe(false);
  unmount();
  expect(fireEvent.dragOver(document.body)).toBe(true);
  expect(fireEvent.drop(document.body)).toBe(true);
});

it.each([{ class_id: 'early_blight' }, { knowledge_version: 'other-version' }])(
  'rejects mismatched care metadata %o without using the returned name', async (mismatch) => {
    const client = api();
    client.care.mockResolvedValue({ ...card, ...mismatch, name_vi: 'Tên thẻ sai' });
    render(<Diagnosis api={client} />);
    await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
    await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('Thẻ chăm sóc không khớp với nhãn hoặc phiên bản tri thức');
    expect(screen.queryByRole('region', { name: /^Thông tin chăm sóc/ })).not.toBeInTheDocument();
    expect(document.body).not.toHaveTextContent('Tên thẻ sai');
  },
);

it.each([prediction, uncertain])('displays all model warnings for $status results', async (result) => {
  const client = api();
  const warnings = ['G2 đang thử nghiệm (exploratory_hold).', 'Hãy đối chiếu thêm dấu hiệu.'];
  client.predict.mockResolvedValue({ ...result, warnings });
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  const note = await screen.findByRole('note');
  for (const warning of warnings) expect(note).toHaveTextContent(warning);
  expect(note).toBeVisible();
});

it.each([
  ['early_blight', 'disease', 'Bệnh'],
  ['spider_mites', 'pest', 'Sâu hại'],
] as const)('labels %s with the category of the matching card', async (id, category, label) => {
  const client = api();
  client.predict.mockResolvedValue({ ...prediction, class_id: id, care_card_id: id, top_k: [{ class_id: id, score: 0.8 }] });
  client.care.mockResolvedValue({ ...card, class_id: id, category, name_vi: 'Kết quả thử' });
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByText(label)).toBeVisible();
});

it('does not flash Chưa rõ while loading care, keeps drag active over children, and resets accordions on card change', async () => {
  const client = api();
  const pendingCare = deferred<CareResponse>();
  client.care.mockReturnValueOnce(pendingCare.promise);
  render(<Diagnosis api={client} />);
  const input = screen.getByLabelText('Chọn ảnh lá');
  const zone = input.closest('label')!;
  const hint = zone.querySelector('.drop-hint')!;
  fireEvent.dragOver(zone);
  expect(zone).toHaveAttribute('data-dragging', 'true');
  const leaveToChild = createEvent.dragLeave(zone);
  Object.defineProperty(leaveToChild, 'relatedTarget', { value: hint });
  fireEvent(zone, leaveToChild);
  expect(zone).toHaveAttribute('data-dragging', 'true');
  const leaveOutside = createEvent.dragLeave(zone);
  Object.defineProperty(leaveOutside, 'relatedTarget', { value: document.body });
  fireEvent(zone, leaveOutside);
  expect(zone).toHaveAttribute('data-dragging', 'false');

  await userEvent.upload(input, newFile('first.png'));
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByRole('heading', { name: 'Lá khỏe theo nhãn dữ liệu' })).toBeVisible();
  expect(screen.queryByText('Chưa rõ')).not.toBeInTheDocument();

  const firstCard: CareResponse = {
    ...card,
    actions: [
      ...card.actions,
      { ...card.actions[0], category: 'nutrition', text: 'Tưới mẫu 1' },
      { ...card.actions[0], category: 'nutrition', text: 'Tưới mẫu 2' },
    ],
  };
  await act(async () => { pendingCare.resolve(firstCard); });
  const nutritionBtn = await screen.findByRole('button', { name: 'Dinh dưỡng & tưới' });
  expect(nutritionBtn).toHaveAttribute('aria-expanded', 'false');
  await userEvent.click(nutritionBtn);
  expect(nutritionBtn).toHaveAttribute('aria-expanded', 'true');

  client.predict.mockResolvedValueOnce({ ...prediction, class_id: 'early_blight', care_card_id: 'early_blight' });
  client.care.mockResolvedValueOnce({
    ...firstCard,
    class_id: 'early_blight',
    category: 'disease',
    name_vi: 'Đốm vòng',
  });
  await userEvent.upload(input, newFile('second.png'));
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  expect(await screen.findByRole('heading', { name: 'Đốm vòng' })).toBeVisible();
  expect(screen.getByRole('button', { name: 'Dinh dưỡng & tưới' })).toHaveAttribute('aria-expanded', 'false');
});

it('accepts static WebP, image/jpg, x-ms-bmp, and empty-MIME .bmp files without error', async () => {
  render(<Diagnosis api={api()} />);
  const input = screen.getByLabelText('Chọn ảnh lá');
  for (const file of [
    new File(['webp'], 'leaf.webp', { type: 'image/webp' }),
    new File(['jpg'], 'leaf-alias.jpg', { type: 'image/jpg' }),
    new File(['bmp'], 'leaf-alias.bmp', { type: 'image/x-ms-bmp' }),
    new File(['bmp'], 'leaf-empty.bmp', { type: '' }),
  ]) {
    await userEvent.upload(input, file);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Nhận diện' })).toBeEnabled();
    expect(screen.getByText(file.name)).toBeVisible();
  }
});

it('shows below-threshold 8-class suggestion without auto-opening care until user clicks', async () => {
  const client = api();
  const lowLeaf: PredictResponse = {
    schema_version: '1',
    status: 'uncertain',
    class_id: null,
    care_card_id: null,
    model_version: 'g2-leaf-v4',
    knowledge_version: card.knowledge_version,
    warnings: ['Nhãn lá cao nhất chưa đạt ngưỡng chuẩn của mô hình.'],
    top_k: [
      { class_id: 'late_blight', score: 0.568 },
      { class_id: 'early_blight', score: 0.327 },
      { class_id: 'leaf_mold', score: 0.035 },
      { class_id: 'bacterial_spot', score: 0.024 },
      { class_id: 'septoria_leaf_spot', score: 0.016 },
      { class_id: 'spider_mites', score: 0.008 },
      { class_id: 'yellow_leaf_curl', score: 0.007 },
      { class_id: 'healthy', score: 0.006 },
    ],
  };
  client.predict.mockResolvedValue(lowLeaf);
  client.care.mockResolvedValue({ ...card, class_id: 'late_blight', category: 'disease', name_vi: 'Mốc sương' });
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));

  expect(await screen.findByRole('heading', { name: 'Gợi ý cần đối chiếu: Mốc sương' })).toBeVisible();
  expect(screen.getByText('Dưới ngưỡng')).toBeVisible();
  expect(screen.getByText('Xem điểm 8 nhóm lá')).toBeVisible();
  expect(client.care).not.toHaveBeenCalled();
  expect(screen.queryByRole('region', { name: /^Thông tin chăm sóc/ })).not.toBeInTheDocument();

  await userEvent.click(screen.getByRole('button', { name: 'Xem thẻ chăm sóc gợi ý: Mốc sương' }));
  expect(await screen.findByRole('region', { name: 'Thông tin chăm sóc: Mốc sương' })).toBeVisible();
  expect(client.care).toHaveBeenCalledWith('late_blight', expect.any(AbortSignal));
});

it('keeps non-leaf 8-class uncertain result blocked with non-leaf score shown', async () => {
  const client = api();
  const nonLeaf: PredictResponse = {
    schema_version: '1',
    status: 'uncertain',
    class_id: null,
    care_card_id: null,
    model_version: 'g2-leaf-v4',
    knowledge_version: card.knowledge_version,
    warnings: ['Ảnh nghiêng về nhóm không phải lá cà chua hoặc điểm phân loại đang hòa.'],
    top_k: [
      { class_id: 'spider_mites', score: 0.243 },
      { class_id: 'bacterial_spot', score: 0.113 },
      { class_id: 'healthy', score: 0.108 },
      { class_id: 'yellow_leaf_curl', score: 0.068 },
      { class_id: 'leaf_mold', score: 0.065 },
      { class_id: 'late_blight', score: 0.050 },
      { class_id: 'septoria_leaf_spot', score: 0.032 },
      { class_id: 'early_blight', score: 0.023 },
    ],
  };
  client.predict.mockResolvedValue(nonLeaf);
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));

  expect(await screen.findByRole('heading', { name: 'Chưa đủ cơ sở xác định' })).toBeVisible();
  expect(screen.queryByRole('button', { name: /Xem thẻ chăm sóc gợi ý/ })).not.toBeInTheDocument();
  expect(screen.getByText(/Nhóm loại trừ — Không phải lá cà chua:/)).toBeInTheDocument();
  expect(client.care).not.toHaveBeenCalled();
});

it('clears the previous reference care card when switching to another label fails with 404', async () => {
  const client = api();
  const lowLeaf: PredictResponse = {
    schema_version: '1',
    status: 'uncertain',
    class_id: null,
    care_card_id: null,
    model_version: 'g2-leaf-v4',
    knowledge_version: card.knowledge_version,
    warnings: ['Nhãn lá cao nhất chưa đạt ngưỡng chuẩn của mô hình.'],
    top_k: [
      { class_id: 'late_blight', score: 0.568 },
      { class_id: 'early_blight', score: 0.327 },
      { class_id: 'leaf_mold', score: 0.035 },
      { class_id: 'bacterial_spot', score: 0.024 },
      { class_id: 'septoria_leaf_spot', score: 0.016 },
      { class_id: 'spider_mites', score: 0.008 },
      { class_id: 'yellow_leaf_curl', score: 0.007 },
      { class_id: 'healthy', score: 0.006 },
    ],
  };
  client.predict.mockResolvedValue(lowLeaf);
  client.care
    .mockResolvedValueOnce({ ...card, class_id: 'late_blight', category: 'disease', name_vi: 'Mốc sương' })
    .mockRejectedValueOnce(new ApiError(404, 'care_not_found', 'missing'));
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));
  await userEvent.click(await screen.findByRole('button', { name: 'Xem thẻ chăm sóc gợi ý: Mốc sương' }));
  expect(await screen.findByRole('region', { name: 'Thông tin chăm sóc: Mốc sương' })).toBeVisible();

  await userEvent.click(screen.getByText('Xem điểm 8 nhóm lá'));
  await userEvent.click(screen.getByRole('button', { name: 'Đốm vòng' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('thẻ chăm sóc');
  expect(screen.queryByRole('region', { name: 'Thông tin chăm sóc: Mốc sương' })).not.toBeInTheDocument();
});

it('shows suggestion when top leaf beats non-leaf by 1.85e-7', async () => {
  const client = api();
  const top1 = 0.2500000925;
  const rest = 0.5 / 7;
  const narrowLead: PredictResponse = {
    schema_version: '1',
    status: 'uncertain',
    class_id: null,
    care_card_id: null,
    model_version: 'g2-leaf-v4',
    knowledge_version: card.knowledge_version,
    warnings: ['Nhãn lá cao nhất chưa đạt ngưỡng chuẩn của mô hình.'],
    top_k: [
      { class_id: 'early_blight', score: top1 },
      { class_id: 'late_blight', score: rest },
      { class_id: 'leaf_mold', score: rest },
      { class_id: 'bacterial_spot', score: rest },
      { class_id: 'septoria_leaf_spot', score: rest },
      { class_id: 'spider_mites', score: rest },
      { class_id: 'yellow_leaf_curl', score: rest },
      { class_id: 'healthy', score: rest },
    ],
  };
  client.predict.mockResolvedValue(narrowLead);
  render(<Diagnosis api={client} />);
  await userEvent.upload(screen.getByLabelText('Chọn ảnh lá'), newFile());
  await userEvent.click(screen.getByRole('button', { name: 'Nhận diện' }));

  expect(await screen.findByRole('heading', { name: 'Gợi ý cần đối chiếu: Đốm vòng' })).toBeVisible();
  expect(screen.getByRole('button', { name: 'Xem thẻ chăm sóc gợi ý: Đốm vòng' })).toBeVisible();
  expect(client.care).not.toHaveBeenCalled();
});
