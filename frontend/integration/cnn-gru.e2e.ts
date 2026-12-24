import { test } from '@e2e-dev/web';
import { expect } from 'e2e';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { CareResponse, ErrorResponse, PredictResponse } from '../src/api/client';
import { modelLabel } from '../src/format';

interface CnnGruReleaseManifest {
  model_version: string;
  threshold: number;
}

const fixtures = fileURLToPath(new URL('../../desktop/tests/fixtures/', import.meta.url));
const catalog = JSON.parse(readFileSync(new URL('../../infra/knowledge/care-v1.json', import.meta.url), 'utf8'));

function loadCnnGruManifest(): CnnGruReleaseManifest {
  const modelDir = process.env.TOMATO_E2E_MODEL_DIR;
  if (!modelDir) {
    throw new Error('Set TOMATO_E2E_MODEL_DIR to the exported CNN-GRU bundle directory.');
  }
  return JSON.parse(
    readFileSync(join(resolve(modelDir), 'cnn-gru-release.json'), 'utf8'),
  ) as CnnGruReleaseManifest;
}

test('CNN-GRU bundle serves calibrated predictions and dynamic threshold in app', async ({ app, browser, screen }) => {
  const manifest = loadCnnGruManifest();
  expect(typeof manifest.model_version).toBe('string');
  expect(typeof manifest.threshold).toBe('number');
  expect(Number.isFinite(manifest.threshold)).toBe(true);
  const leaf = process.env.TOMATO_E2E_LEAF_IMAGE;
  const nonLeaf = process.env.TOMATO_E2E_NON_LEAF_IMAGE;
  const classId = process.env.TOMATO_E2E_LEAF_CLASS_ID;
  if (!leaf || !nonLeaf || !classId) {
    throw new Error('Set TOMATO_E2E_LEAF_IMAGE, TOMATO_E2E_NON_LEAF_IMAGE and TOMATO_E2E_LEAF_CLASS_ID.');
  }

  const health = await fetch(new URL('/api/v1/health', app.baseUrl), {
    headers: { 'X-Session-Token': process.env.TOMATO_E2E_SESSION_TOKEN! },
    signal: AbortSignal.timeout(3000),
  });
  expect(health.status).toBe(200);
  expect(await health.json()).toEqual({
    schema_version: '1',
    ready: true,
    model_version: manifest.model_version,
    knowledge_version: catalog.knowledge_version,
    reason: null,
  });

  await app.open('/');
  await expect(screen.getByText(`Mô hình: ${modelLabel(manifest.model_version)}`, { exact: true })).toBeVisible();

  const upload = screen.getByLabel('Chọn ảnh lá', { exact: true });
  const recognize = screen.getByRole('button', 'Nhận diện', { exact: true });
  const result = screen.getByRole('region', 'Kết quả nhận diện', { exact: true });
  const care = screen.getByRole('region', /^Thông tin chăm sóc: /);

  await upload.setInputFiles(leaf);
  const accepted = browser.waitForResponse('**/api/v1/predict');
  const careResponse = browser.waitForResponse(`**/api/v1/care/${classId}`);
  const careGuard = careResponse.catch(() => undefined);
  await recognize.tap();
  const acceptedResponse = await accepted;
  expect(acceptedResponse.status).toBe(200);
  const acceptedPrediction = (await acceptedResponse.json()) as PredictResponse;
  expect(acceptedPrediction).toMatchObject({
    status: 'ok',
    model_version: manifest.model_version,
    class_id: classId,
    care_card_id: classId,
  });
  expect(acceptedPrediction.top_k).toHaveLength(8);
  expect(acceptedPrediction.top_k[0].class_id).toBe(classId);
  expect(acceptedPrediction.top_k[0].score).toBeGreaterThanOrEqual(manifest.threshold);
  const cardRes = await careGuard;
  expect(cardRes).toBeDefined();
  expect(cardRes!.status).toBe(200);
  const card = (await cardRes!.json()) as CareResponse;
  expect(card.class_id).toBe(classId);
  await expect(result.getByRole('heading', card.name_vi, { exact: true })).toBeVisible();
  await expect(care).toBeVisible();
  await app.screenshot('cnn-gru-accepted-leaf');

  await upload.setInputFiles(nonLeaf);
  const rejected = browser.waitForResponse('**/api/v1/predict');
  await recognize.tap();
  const rejectedResponse = await rejected;
  expect(rejectedResponse.status).toBe(200);
  const rejectedPrediction = (await rejectedResponse.json()) as PredictResponse;
  expect(rejectedPrediction).toMatchObject({
    status: 'uncertain',
    model_version: manifest.model_version,
    class_id: null,
    care_card_id: null,
  });
  await expect(result.getByRole('heading', 'Chưa đủ cơ sở xác định', { exact: true })).toBeVisible();
  await expect(care).toHaveCount(0);
  await app.screenshot('cnn-gru-rejected-non-leaf');
});

test('CNN-GRU runtime preserves malformed-image rejection', async ({ app, screen, browser }) => {
  await app.open('/');
  await screen.getByLabel('Chọn ảnh lá').setInputFiles(`${fixtures}/fake.png`);
  const response = browser.waitForResponse('**/api/v1/predict');
  await screen.getByRole('button', 'Nhận diện', { exact: true }).tap();
  const res = await response;
  expect(res.status).toBe(422);
  const payload = (await res.json()) as ErrorResponse;
  expect(payload.error.code).toBe('invalid_input');
  await expect(screen.getByRole('alert')).toHaveText(
    'Không đọc được tệp ảnh. Hãy chọn một ảnh JPEG, PNG, WebP hoặc BMP khác.',
  );
  await expect(screen.getByRole('region', 'Thông tin chăm sóc')).toHaveCount(0);
});

test('CNN-GRU shows below-threshold tomato leaf suggestion and opens care only on explicit click', async ({ app, browser, screen }) => {
  const manifest = loadCnnGruManifest();
  // The default sample is not redistributed; a fresh clone must point this at its own image.
  const lowLeaf = resolve(process.env.TOMATO_E2E_LOW_LEAF_IMAGE
    ?? fileURLToPath(new URL('../../infra/test/Late_blight/tomato-late-blight-tomato-1556463954.jpg', import.meta.url)));
  await app.open('/');
  await screen.getByLabel('Chọn ảnh lá', { exact: true }).setInputFiles(lowLeaf);
  const predPromise = browser.waitForResponse('**/api/v1/predict');
  await screen.getByRole('button', 'Nhận diện', { exact: true }).tap();
  const predRes = await predPromise;
  expect(predRes.status).toBe(200);
  const prediction = (await predRes.json()) as PredictResponse;
  expect(prediction).toMatchObject({
    status: 'uncertain',
    model_version: manifest.model_version,
    class_id: null,
    care_card_id: null,
  });
  expect(prediction.top_k).toHaveLength(8);
  expect(prediction.top_k[0].class_id).toBe('late_blight');
  expect(prediction.top_k[0].score).toBeLessThan(manifest.threshold);
  expect(prediction.warnings.some((w) => w.includes('chưa đạt ngưỡng chuẩn của mô hình'))).toBe(true);
  await expect(screen.getByRole('heading', 'Gợi ý cần đối chiếu: Mốc sương', { exact: true })).toBeVisible();
  await expect(screen.getByText(/chưa đạt ngưỡng chuẩn của mô hình/)).toBeVisible();
  await expect(screen.getByRole('region', /^Thông tin chăm sóc: /)).toHaveCount(0);

  const carePromise = browser.waitForResponse('**/api/v1/care/late_blight');
  await screen.getByRole('button', 'Xem thẻ chăm sóc gợi ý: Mốc sương', { exact: true }).tap();
  const careRes = await carePromise;
  expect(careRes.status).toBe(200);
  await expect(screen.getByRole('region', 'Thông tin chăm sóc: Mốc sương', { exact: true })).toBeVisible();
});
