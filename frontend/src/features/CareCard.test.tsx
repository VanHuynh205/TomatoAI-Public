import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, it, vi } from 'vitest';
import type { CareResponse } from '../api/client';
import expected from '../../tests/fixtures/expected.json';
import { CareCard } from './CareCard';

const healthy = expected.care as CareResponse;
const action = healthy.actions[0];
const card: CareResponse = {
  ...healthy,
  disease_overview: 'Tổng quan thử nghiệm',
  actions: [
    { ...action, category: 'cultural', text: 'Việc vệ sinh', timing_stage: 'Đầu vụ' },
    { ...action, category: 'general', text: 'Việc chung' },
    { ...action, category: 'nutrition', text: 'Việc tưới' },
    { ...action, category: 'nutrition', text: 'Việc dinh dưỡng' },
    { ...action, category: 'ipm', text: 'Việc IPM' },
    { ...action, category: 'ipm', text: 'Việc sinh học' },
  ],
};

const originalUrl = window.location.href;
afterEach(() => window.history.replaceState(null, '', originalUrl));

it('groups actions by category and keeps the observations, PHI, limits and sources open', async () => {
  render(<CareCard card={card} />);
  const nav = screen.getByRole('navigation', { name: 'Mục trong thẻ chăm sóc' });
  expect(within(nav).getAllByRole('link').map(link => link.getAttribute('href'))).toEqual([
    '#care-symptoms', '#care-cultural', '#care-nutrition', '#care-ipm', '#care-pesticides', '#care-sources',
  ]);
  expect(within(nav).queryByRole('button')).not.toBeInTheDocument();
  expect(screen.getByText('Việc vệ sinh')).toBeVisible();
  expect(screen.getByText('Đầu vụ')).toBeVisible();
  expect(screen.getByText('Việc chung')).toBeVisible();
  expect(screen.getByText('Hướng dẫn chung')).toBeVisible();
  expect(screen.getByText('Việc tưới')).not.toBeVisible();
  expect(screen.getByText('Việc IPM')).not.toBeVisible();
  await userEvent.click(screen.getByRole('button', { name: 'Mở tất cả' }));
  expect(screen.getByText('Việc tưới')).toBeVisible();
  expect(screen.getByText('Việc IPM')).toBeVisible();
  await userEvent.click(screen.getByRole('button', { name: 'Thu gọn' }));
  for (const item of card.actions) expect(screen.getByText(item.text)).not.toBeVisible();
  for (const text of [card.disease_overview!, ...card.symptoms, ...card.confusable_conditions, ...card.observe_next, ...card.limits]) {
    expect(screen.getByText(text)).toBeVisible();
  }
  expect(screen.getByText(/kiểm tra nhãn gốc.*thời gian cách ly/)).toBeVisible();
  expect(screen.getByRole('link', { name: /^Nguồn 1:/ })).toBeVisible();
});

it.each([
  ['Dinh dưỡng & tưới', 'Việc tưới', '#care-nutrition', 'click'],
  ['IPM & sinh học', 'Việc IPM', '#care-ipm', 'Enter'],
  ['Cắt tỉa & vệ sinh', 'Việc vệ sinh', '#care-cultural', 'Enter'],
])('opens %s before focusing and scrolling to it', async (name, text, hash, method) => {
  render(<CareCard card={card} />);
  const button = screen.getByRole('button', { name });
  if (hash === '#care-cultural') await userEvent.click(button);
  expect(button).toHaveAttribute('aria-expanded', 'false');
  const item = screen.getByText(text);
  const onFocus = vi.fn(() => item.closest('[hidden]') === null);
  button.addEventListener('focus', onFocus);
  button.scrollIntoView = vi.fn(() => {
    expect(button).toHaveFocus();
    expect(item).toBeVisible();
  });
  const link = screen.getByRole('link', { name });
  if (method === 'click') await userEvent.click(link);
  else {
    link.focus();
    await userEvent.keyboard('{Enter}');
  }
  expect(onFocus).toHaveReturnedWith(true);
  expect(button.scrollIntoView).toHaveBeenCalledWith({ behavior: 'instant', block: 'start' });
  expect(window.location.hash).toBe(hash);
  expect(button).toHaveAttribute('aria-expanded', 'true');
});

it('shows healthy empty state and permits direct keyboard access to source 1', async () => {
  render(<CareCard card={healthy} />);
  expect(screen.getByText('Hướng dẫn chung')).toBeVisible();
  expect(screen.getByText('Thẻ này chưa có thông tin tham khảo về thuốc bảo vệ thực vật tại Việt Nam.')).toBeVisible();
  expect(screen.getByRole('button', { name: 'Dinh dưỡng & tưới' })).toHaveAttribute('aria-expanded', 'false');
  await userEvent.click(screen.getByRole('link', { name: 'Nguồn tham khảo' }));
  expect(screen.getByRole('heading', { name: 'Nguồn tham khảo' })).toHaveFocus();
  await userEvent.tab();
  expect(screen.getByRole('link', { name: 'Nguồn 1: example.com — Fixture section 1' })).toHaveFocus();
});

it.each([
  ['verified', 0, 'PHI: 0 ngày (đã đối chiếu nhãn)'],
  ['verified', 7, 'PHI: 7 ngày (đã đối chiếu nhãn)'],
  ['conflicting', null, 'PHI mâu thuẫn — đối chiếu nhãn gốc'],
  ['unverified', null, 'Chưa xác minh PHI — kiểm tra nhãn gốc'],
  ['not_applicable', null, 'Không áp dụng PHI'],
] as const)('renders %s PHI with %s days and the evidence for the entry', async (phi_status, phi_days, label) => {
  const source = healthy.sources[0];
  render(<CareCard card={{
    ...card,
    sources: [{ ...source, origin_scope: 'intl' }, { ...source, source_id: 'local', origin_scope: 'vn' }],
    vn_pesticide_reference: [{
      product_or_active: 'Mẫu đối chiếu', active_ingredients: ['Mẫu A', 'Mẫu B'],
      frac_irac: [{ system: 'FRAC', code: 'X' }, { system: 'IRAC', code: 'Y' }],
      crop: 'Cà chua', target_issue: 'Đối tượng mẫu', legal_basis: 'Văn bản mẫu',
      safety_note: 'Ghi chú mẫu', applicability: 'Điều kiện mẫu', checked_at: '2026-12-01',
      source_ids: ['local'], phi_status, phi_days,
    }],
  }} />);
  expect(screen.getByText(label)).toBeVisible();
  if (phi_days == null) expect(screen.queryByText(/^PHI: .* ngày/)).not.toBeInTheDocument();
  for (const text of ['Mẫu đối chiếu', 'Hoạt chất: Mẫu A, Mẫu B', 'FRAC X', 'IRAC Y', 'VN', 'Quốc tế',
    'Cây trồng: Cà chua · Đối tượng: Đối tượng mẫu', 'Cơ sở pháp lý: Văn bản mẫu', 'Lưu ý an toàn: Ghi chú mẫu',
    'Điều kiện áp dụng: Điều kiện mẫu', '01/12/2026']) {
    expect(screen.getByText(text)).toBeVisible();
  }
  const citation = screen.getByRole('link', { name: 'nguồn 2' });
  expect(citation).toHaveAttribute('href', '#source-local');
  await userEvent.click(citation);
  expect(document.getElementById('source-local')).toHaveFocus();
});
